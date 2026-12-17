"""The neural network member of the ensemble: one global PyTorch network that forecasts all 16
days at once.

Why I built it
    LightGBM and the hybrid read one feature table for every horizon, so every sales input there
    is lagged at least 16 days (features.py) and day 1 of the forecast ignores the latest 15 days.
    I wanted a member that reads the sales right up to the cutoff. This network forecasts from the
    cutoff itself and has one output per horizon day (the multi-output direct strategy, MIMO), so
    none of its inputs has to be lagged. horizon.py goes after the same 15 days from the LightGBM
    side, with one model per group of horizons. Those two are the members I added to win them back.

    On its own it is the weakest member: CV 0.3823 and holdout 0.4162, against 0.3793 and 0.4042
    for the hybrid. I kept it because of how it is wrong. Different inputs and a different model
    class give errors that are only partly correlated with LightGBM's: its log errors correlate
    about 0.95 with each LightGBM model, while the LightGBM models correlate 0.97 to 0.98 with each
    other. An average gains most from a member that makes different mistakes, and the CV weights
    in notebook 08 gave it 0.30. Where it was meant to help, it does: on day 1 of the holdout it
    beats the hybrid (0.390 against 0.393). From day 4 on it is behind (notebook 07).

What it reads
    For one series and one cutoff c:
        * the last 56 days of log1p(sales) up to and including c, relative to the series level,
        * the last 56 days of promotions,
        * last year's sales around the same 16 days (days c-377 .. c-348), relative to last
          year's level,
        * the known-in-advance inputs of the 16 target days: promotions, holiday flags, calendar,
        * embeddings of store, family, store type, cluster and hierarchy level.
    It outputs 16 numbers: log1p(sales) on days c+1 .. c+16 minus the level.

    The model is a plain multi-layer perceptron over that window, in the spirit of N-BEATS and the
    other "MLP for time series" models. My reasoning was that for a short horizon a well-fed MLP is
    as accurate as a recurrent or attention model and much cheaper to train: all 25 networks of
    notebook 07 took about 10 minutes on the GPU. Notebook 11 later ran the models the brief names
    (LSTM, N-BEATS, N-BEATSx and TFT, see sequence.py), and none of them beat this network in any
    window. They were not tuned, so this supports the choice without proving it.

Hierarchy
    The same network is trained on the 1,782 store x family series and on their aggregates
    (54 store totals, 33 family totals, 1 grand total, so 1,870 series). Every input is relative
    to the series' own level, which is what lets one set of weights serve every scale. I trained
    it on the aggregates so that its store, family and total forecasts could be the base forecasts
    of the upper levels for MinT reconciliation (reconcile.py). MinT did not pass the CV rule in
    notebook 08, so the deployed ensemble is bottom-up and those upper-level forecasts are not used
    there. On the holdout, adding up the ensemble's bottom forecasts also beat this network's
    direct total (WAPE 4.8% against 6.6%). The aggregates are still part of training.

Leakage
    Training samples use cutoffs c <= fit cutoff - 16, so every target is on or before the fit
    cutoff. To be exact, the last training cutoff is fit cutoff - 32, so the training targets stop
    where the validation window starts. That window is the last one (c = cutoff - 16) and only
    early stopping reads it. The price is that the 16 days before the cutoff are never a training
    target; they are inputs at forecast time, which is the whole point of this model. _arrays hides
    every sale after the cutoff before anything else is computed. At forecast time everything that
    depends on sales is frozen at the cutoff; only known-in-advance inputs (promotions, holidays,
    calendar) are read from the forecast rows.

Device
    The network trains on the GPU (CUDA) when one is available, else on the CPU (device="auto").
    On the CPU the training is exactly the numpy batch construction below; on CUDA the training
    batches are built with torch on the GPU. A fitted model is pickled with CPU tensors, so a model
    trained on a GPU loads and predicts on a machine without one. That is how the registered
    ensemble runs it: the notebook trained on a GPU, the registered model predicts on the CPU, and
    the only difference is in the last float32 digit (log1p difference below 1e-5).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config
from .data import series_status, zero_forecast_mask

SERIES_KEYS = ["store_nbr", "family"]
H = config.HORIZON
# The 7 flags of data.HOLIDAY_FLAGS, same order. day_off (features.py) is not given separately:
# it follows from the weekday, the Work Day flag and the holiday flags, all of which it gets.
HOL_COLS = ["hol_national", "hol_regional", "hol_local", "hol_bridge", "hol_additional", "event", "workday"]
# the position of a level in LEVELS is also its embedding code (_cats)
LEVELS = ["bottom", "store", "family", "total"]


def auto_device() -> torch.device:
    """The device used with device="auto": the GPU (CUDA) if available, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------------------------------
# Hierarchy: bottom series and their aggregates
# ------------------------------------------------------------------------------------------------
def hierarchy(series: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """All series of the hierarchy and the summing matrix S (n_all x n_bottom).

    series: the bottom series (store_nbr, family, type, cluster) in table order.
    Order of the returned series: bottom, store totals, family totals, grand total.

    Row i of S marks the bottom series that add up to series i. _aggregate uses it to build the
    histories of the aggregates, and reconcile.py uses the same S for MinT. Where a field does not
    apply to an aggregate it is set to "ALL" or 0 (a family total has no store, type or cluster);
    _cats turns those into an embedding code of their own.
    """
    b = series.reset_index(drop=True)
    stores, fams = np.sort(b["store_nbr"].unique()), np.sort(b["family"].unique())
    rows = [b.assign(level="bottom")]
    st = b.drop_duplicates("store_nbr")[["store_nbr", "type", "cluster"]].sort_values("store_nbr")
    rows.append(st.assign(family="ALL", level="store"))
    rows.append(pd.DataFrame({"family": fams, "store_nbr": 0, "type": "ALL", "cluster": 0, "level": "family"}))
    rows.append(pd.DataFrame({"family": ["ALL"], "store_nbr": [0], "type": ["ALL"], "cluster": [0], "level": ["total"]}))
    allser = pd.concat(rows, ignore_index=True)[["level", "store_nbr", "family", "type", "cluster"]]

    n = len(b)
    S = [np.eye(n, dtype="float32")]
    S.append((b["store_nbr"].to_numpy()[None, :] == stores[:, None]).astype("float32"))
    S.append((b["family"].to_numpy()[None, :] == fams[:, None]).astype("float32"))
    S.append(np.ones((1, n), dtype="float32"))
    return allser, np.vstack(S)


def _bottom_wide(frame: pd.DataFrame, col: str, n_series: int) -> np.ndarray:
    """dates x bottom series matrix of `col`. The frame must be sorted by store, family, date on a
    full calendar, so a reshape is exact (the same trick as features._wide)."""
    return frame[col].to_numpy(dtype="float64").reshape(n_series, -1).T


def _aggregate(Xb: np.ndarray, S: np.ndarray, how: str) -> np.ndarray:
    """Extend a dates x bottom matrix to all hierarchy series. how='sum' or 'mean'.

    Sales and promotions are summed. A sum is NaN only when every member is missing, so a family
    total on a day when a few stores are closed is the sum of the open ones. Holiday flags are
    averaged, which makes a flag of an aggregate the share of its stores that have the holiday.
    """
    n = Xb.shape[1]
    A = S[n:]
    if how == "sum":
        valid = np.isfinite(Xb)
        tot = np.nan_to_num(Xb) @ A.T
        tot[(valid.astype("float32") @ A.T) == 0] = np.nan
    else:
        tot = np.nan_to_num(Xb) @ (A / A.sum(1, keepdims=True)).T
    return np.hstack([Xb, tot])


def _calendar(dates: pd.DatetimeIndex) -> np.ndarray:
    """The 13 calendar inputs per date, all known in advance: weekday one-hot (7), payday, days
    since payday, day of month, year end, and the day of the year as sine and cosine (season).

    payday, days since payday and year end are defined as in features.py (15th and month end; the
    same days_since_payday rule; 20 to 31 December). Here days since payday is divided by 15 and
    the day of month by 31, so every input stays near 0..1.
    """
    d = pd.DatetimeIndex(dates)
    dow = np.eye(7)[d.dayofweek]
    day = d.day.to_numpy()
    payday = ((day == 15) | d.is_month_end).astype(float)
    since = np.where(day >= 15, day - 15, day) / 15.0
    year_end = ((d.month == 12) & (day >= 20)).astype(float)
    doy = 2 * np.pi * d.dayofyear.to_numpy() / 365.25
    return np.column_stack([dow, payday, since, day / 31.0, year_end, np.sin(doy), np.cos(doy)]).astype("float32")


def known_inputs(frame: pd.DataFrame, n_series: int, S: np.ndarray) -> np.ndarray:
    """Known-in-advance inputs per (date, hierarchy series): log1p promo (divided by 5) + 7 holiday
    flags.

    I call it on the full table at fit time and on the forecast rows at predict time, so training
    and forecasting go through exactly the same code. Two versions of the same input, one for
    training and one for serving, are an easy place for a silent mismatch. Aggregates: promotions
    are summed, holiday flags are averaged (= share of stores that have the holiday).
    """
    promo = _aggregate(_bottom_wide(frame, "onpromotion", n_series), S, "sum")
    hol = [_aggregate(_bottom_wide(frame, c, n_series), S, "mean") for c in HOL_COLS]
    return np.stack([np.log1p(np.nan_to_num(promo)) / 5.0] + hol, axis=-1).astype("float32")


def actual_hierarchy(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Actual sales of every hierarchy series for dates in [start, end] (NaN on closed days).

    The truth for the upper levels: notebook 07 joins it to predict_hierarchy to score the store,
    family and total forecasts.
    """
    frame = df.sort_values(SERIES_KEYS + ["date"])
    bottom = frame.drop_duplicates(SERIES_KEYS)[SERIES_KEYS + ["type", "cluster"]]
    series, S = hierarchy(bottom)
    sel = frame[frame["date"].between(start, end)]
    dates = np.sort(sel["date"].unique())
    sales = sel["sales"].where(sel["log_sales"].notna()).to_numpy("float64").reshape(len(bottom), -1).T
    allv = _aggregate(sales, S, "sum")                                       # dates x n_all
    out = series.loc[series.index.repeat(len(dates))].reset_index(drop=True)
    out["date"] = np.tile(dates, len(series))
    out["sales"] = allv.T.ravel()
    return out


# ------------------------------------------------------------------------------------------------
# Network
# ------------------------------------------------------------------------------------------------
class WindowMLP(nn.Module):
    """Embeddings of the five categories next to the numeric inputs, then `depth` blocks of
    Linear, GELU and dropout, and one linear head with an output per horizon day (3 x 512 units
    with the defaults). The order of the days exists only as column positions; nothing in the
    network is built for sequences. I wanted it that simple, and the module docstring says why."""

    def __init__(self, n_in: int, n_cat: list[int], emb_dims: list[int], hidden: int, depth: int,
                 dropout: float):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(n_cat, emb_dims))
        layers, width = [], n_in + sum(emb_dims)
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout)]
            width = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, H)

    def forward(self, x, cats):
        z = torch.cat([x] + [e(cats[:, i]) for i, e in enumerate(self.embs)], dim=1)
        return self.head(self.body(z))


# ------------------------------------------------------------------------------------------------
# Forecaster
# ------------------------------------------------------------------------------------------------
@dataclass
class DeepForecaster:
    """Global MLP forecaster with the same interface as the other models (fit / predict).

    One instance is one network with one seed. The version in the ensemble is SeedEnsemble below,
    five of these averaged. The defaults are the settings of notebook 07: a 56-day look-back (the
    sequence models in sequence.py use the same input window), 3 hidden layers of 512 units,
    dropout 0.1, AdamW with a one-cycle learning rate, and early stopping with patience 3 over at
    most 12 epochs.
    """
    lookback: int = 56
    hidden: int = 512
    depth: int = 3
    dropout: float = 0.1
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 4096
    max_epochs: int = 12
    patience: int = 3
    # stride 1: every day is a training cutoff, about 1.2 million windows per network (notebook 07)
    stride: int = 1                 # days between training cutoffs
    seed: int = config.SEED
    threads: int = 0                # 0 = torch default
    verbose: bool = True
    device: str = "auto"            # "auto" = cuda if available, else cpu
    device_batches: bool = True     # on CUDA, build training batches with torch on the device
    history_: list = field(default_factory=list, repr=False)

    name = "deep_mlp"

    def _device(self) -> torch.device:
        return auto_device() if self.device == "auto" else torch.device(self.device)

    # --- data ----------------------------------------------------------------------------------
    def _arrays(self, df: pd.DataFrame, cutoff: pd.Timestamp):
        """Build dates x series arrays for the whole hierarchy. Sales after the cutoff are hidden.

        There are two versions of the sales. `logs` is what the inputs read; `logs_target` is what
        the loss reads, and it is stricter: it also drops the days before a series' first sale and
        the earthquake window. The quake days stay in the inputs and only the loss skips them, as
        in sequence.py. Unlike data.trainable_mask, a series that is inactive at the cutoff is not
        dropped: its older history stays a target, and the zero-forecast rule takes care of it at
        predict time.
        """
        frame = df.sort_values(SERIES_KEYS + ["date"])
        bottom = frame.drop_duplicates(SERIES_KEYS)[SERIES_KEYS + ["type", "cluster"]]
        self.series_, self.S_ = hierarchy(bottom)
        n = len(bottom)
        self.n_bottom_ = n
        dates = pd.DatetimeIndex(np.sort(frame["date"].unique()))

        sales = frame["sales"].where(frame["log_sales"].notna())            # NaN on closed days
        sales = sales.where(frame["date"] <= cutoff)                        # nothing after cutoff
        sales_all = _aggregate(sales.to_numpy("float64").reshape(n, -1).T, self.S_, "sum")
        logs = np.log1p(sales_all).astype("float32")

        # Before a series' first sale its zeros mean "not listed yet", not "no demand", so they are
        # no target (the same idea as series_start in data.series_status).
        started = np.cumsum(np.nan_to_num(sales_all) > 0, axis=0) > 0
        logs_target = np.where(started, logs, np.nan)
        quake = (dates >= config.QUAKE_START) & (dates <= config.QUAKE_END)
        logs_target[quake] = np.nan

        known = known_inputs(frame, n, self.S_)
        cal = _calendar(dates)
        return dates, logs, logs_target, known, cal

    def _cats(self) -> np.ndarray:
        """Integer codes for the five embeddings (store, family, store type, cluster, level), one
        row per hierarchy series. Store totals keep their real store, type and cluster; a field an
        aggregate spans ("ALL", or cluster 0) gets one extra code. Also sets n_cat_."""
        s = self.series_
        stores = np.sort(s.loc[s["level"] == "bottom", "store_nbr"].unique())
        fams = np.sort(s.loc[s["level"] == "bottom", "family"].unique())
        types = np.sort(s.loc[s["level"] == "bottom", "type"].unique())
        store_c = np.where(s["store_nbr"] > 0, np.searchsorted(stores, s["store_nbr"]), len(stores))
        fam_c = np.where(s["family"] != "ALL", np.searchsorted(fams, s["family"]), len(fams))
        type_c = np.where(s["type"] != "ALL", np.searchsorted(types, s["type"]), len(types))
        clus_c = s["cluster"].to_numpy()                                     # 1..17, 0 = aggregate
        lvl_c = s["level"].map({l: i for i, l in enumerate(LEVELS)}).to_numpy()
        self.n_cat_ = [len(stores) + 1, len(fams) + 1, len(types) + 1, int(clus_c.max()) + 1, len(LEVELS)]
        return np.column_stack([store_c, fam_c, type_c, clus_c, lvl_c]).astype("int64")

    @staticmethod
    def _nanmean(x, axis):
        """Mean of the finite values, NaN where there are none (np.nanmean without its warning)."""
        cnt = np.isfinite(x).sum(axis)
        return np.where(cnt > 0, np.nansum(x, axis) / np.maximum(cnt, 1), np.nan)

    def _history_block(self, logs, known, ci: np.ndarray, si: np.ndarray):
        """Inputs that depend on the past (all on or before the cutoff index ci), and the level.

        The level is the mean of the known days among the last 14, or among all 56 if none of those
        14 is known, else 0. Every sales input and the target are taken relative to it; that is
        what lets one set of weights serve a small family in one store and the national total.
        Missing days become 0, which here means "at the level", so a 0/1 mask next to them tells
        the network which days were really observed.

        Columns, in order: 56 relative sales, their mask, 56 days of promotions, 30 days of last
        year (relative to last year's level), their mask, and level / 5, the share of zero days and
        the standard deviation over the last 28 days.
        """
        L = self.lookback
        past_idx = ci[:, None] - np.arange(L - 1, -1, -1)[None, :]
        past = logs[past_idx, si[:, None]]                                   # B x L
        level = self._nanmean(past[:, -14:], 1)
        level = np.where(np.isfinite(level), level, self._nanmean(past, 1))
        level = np.nan_to_num(level)
        rel = past - level[:, None]
        past_mask = np.isfinite(rel).astype("float32")
        rel = np.nan_to_num(rel)
        promo_past = known[past_idx, si[:, None], 0]
        # Last year: days c-377 .. c-348, the 16 target days shifted back 364 days (same weekday,
        # like lag_364 in features.py) plus the 14 days before them. They are taken relative to
        # last year's own level, the mean of the 28 days up to c-364, so the network sees the
        # shape of last year's season around these dates and not its size. That is the role
        # ly_bump plays for LightGBM. It did not rescue the 2017 school season, which started two
        # weeks earlier than in 2016: the network was the closest member and still 4.3 times too
        # low (notebook 12).
        ly_idx = ci[:, None] - 364 + np.arange(-13, H + 1)[None, :]
        ly = logs[ly_idx, si[:, None]]
        ly_level = self._nanmean(logs[ci[:, None] - 364 - np.arange(28)[None, :], si[:, None]], 1)
        ly_rel = ly - ly_level[:, None]
        ly_mask = np.isfinite(ly_rel).astype("float32")
        ly_rel = np.nan_to_num(ly_rel)
        recent = past[:, -28:]
        zero_share = np.nan_to_num(self._nanmean(np.where(np.isfinite(recent), recent == 0, np.nan), 1))
        with np.errstate(all="ignore"):
            std = np.nan_to_num(np.nanstd(recent, 1)) if np.isfinite(recent).any() else np.zeros(len(recent))
        stat = np.column_stack([level / 5.0, zero_share, std])
        x = np.hstack([rel, past_mask, promo_past, ly_rel, ly_mask, stat]).astype("float32")
        return x, level.astype("float32")

    def _future_block(self, known_f: np.ndarray, cal_f: np.ndarray) -> np.ndarray:
        """Flatten the inputs of the 16 target days: known_f (B x H x F) and cal_f (B x H x C)
        become one B x H*(F+C) block. Every output sees every target day's promotions and
        holidays."""
        return np.concatenate([known_f, cal_f], axis=2).reshape(len(known_f), -1).astype("float32")

    def _batch(self, ci, si):
        """Inputs, level and targets for the windows (cutoff index ci, series index si). y is the
        log1p sales of the 16 days after ci minus the level, NaN where there is no target."""
        x_hist, level = self._history_block(self.logs_, self.known_, ci, si)
        fut_idx = ci[:, None] + np.arange(1, H + 1)[None, :]
        x_fut = self._future_block(self.known_[fut_idx, si[:, None]], self.cal_[fut_idx])
        y = self.target_[fut_idx, si[:, None]] - level[:, None]
        return np.hstack([x_hist, x_fut]), level, y

    # --- the same batch construction in torch, on the device (training only) -------------------
    # With device_batches on CUDA, the training batches are built here, on the GPU, from arrays
    # that are copied there once (_to_device). The point is that the GPU does not have to wait for
    # numpy to gather 4,096 windows on the CPU and copy them over at every step. numpy stays the
    # reference: validation, the frozen forecast inputs and CPU training all use _batch, so
    # _batch_t follows it line by line, nanstd included.
    @staticmethod
    def _nanmean_t(x, dim):
        fin = torch.isfinite(x)
        cnt = fin.sum(dim)
        return torch.where(cnt > 0, torch.where(fin, x, 0.0).sum(dim) / cnt.clamp_min(1), torch.nan)

    def _to_device(self, dev: torch.device):
        """Copy the arrays that _batch reads to the device once."""
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
        self.logs_t_, self.known_t_, self.cal_t_ = t(self.logs_), t(self.known_), t(self.cal_)
        self.target_t_, self.cats_t_ = t(self.target_.astype("float32")), t(self.cats_)

    def _drop_device(self):
        """Free the device copies after training, so they are never pickled with the model."""
        for a in ("logs_t_", "known_t_", "cal_t_", "target_t_", "cats_t_"):
            self.__dict__.pop(a, None)

    def _batch_t(self, ci, si):
        """Torch version of _batch (ci, si: int64 tensors on the device). Returns x, level, y."""
        L, dev, nm = self.lookback, ci.device, self._nanmean_t
        logs, known, s2 = self.logs_t_, self.known_t_, si[:, None]
        past_idx = ci[:, None] - torch.arange(L - 1, -1, -1, device=dev)[None, :]
        past = logs[past_idx, s2]
        level = nm(past[:, -14:], 1)
        level = torch.nan_to_num(torch.where(torch.isfinite(level), level, nm(past, 1)))
        rel = past - level[:, None]
        past_mask = torch.isfinite(rel).float()
        rel = torch.nan_to_num(rel)
        promo_past = known[past_idx, s2, 0]
        ly_idx = ci[:, None] - 364 + torch.arange(-13, H + 1, device=dev)[None, :]
        ly = logs[ly_idx, s2]
        ly_level = nm(logs[ci[:, None] - 364 - torch.arange(28, device=dev)[None, :], s2], 1)
        ly_rel = ly - ly_level[:, None]
        ly_mask = torch.isfinite(ly_rel).float()
        ly_rel = torch.nan_to_num(ly_rel)
        recent = past[:, -28:]
        fin = torch.isfinite(recent)
        zero_share = torch.nan_to_num(nm(torch.where(fin, (recent == 0).float(), torch.nan), 1))
        sq = torch.where(fin, recent - nm(recent, 1)[:, None], 0.0) ** 2   # np.nanstd, ddof=0
        std = torch.nan_to_num(torch.sqrt(sq.sum(1) / fin.sum(1)))
        stat = torch.stack([level / 5.0, zero_share, std], 1)
        fut_idx = ci[:, None] + torch.arange(1, H + 1, device=dev)[None, :]
        x_fut = torch.cat([known[fut_idx, s2], self.cal_t_[fut_idx]], 2).reshape(len(ci), -1)
        x = torch.cat([rel, past_mask, promo_past, ly_rel, ly_mask, stat, x_fut], 1)
        y = self.target_t_[fut_idx, s2] - level[:, None]
        return x, level, y

    # --- training ------------------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp) -> "DeepForecaster":
        """Train one network at `cutoff`. df may run past the cutoff (notebook 07 passes 16 more
        days); the sales there are hidden before anything is computed."""
        t0 = time.time()
        # The seed fixes the two random parts that SeedEnsemble varies: the initial weights (and
        # dropout) through torch, and the order of the training batches through rng.
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        if self.threads:
            torch.set_num_threads(self.threads)
        self.cutoff = cutoff
        self.status_ = series_status(df, cutoff)
        dates, self.logs_, self.target_, self.known_, self.cal_ = self._arrays(df, cutoff)
        self.cats_ = self._cats()
        n_all = len(self.series_)
        cpos = int(np.searchsorted(dates, cutoff))
        # Training cutoffs start at FIT_START, like the other models, unless the data begin too late
        # for the last-year window to fit behind them. The latest is cutoff - 32, so no training
        # target is after cutoff - 16. The one validation cutoff is cutoff - 16, whose targets are
        # the last 16 days up to the cutoff. Every (cutoff, series) pair is a sample, aggregates
        # included.
        first = max(int(np.searchsorted(dates, config.FIT_START)), 364 + 14 + self.lookback)
        train_c = np.arange(first, cpos - 2 * H + 1, self.stride)
        val_c = np.array([cpos - H])

        pairs = np.array(np.meshgrid(train_c, np.arange(n_all), indexing="ij")).reshape(2, -1).T
        vpairs = np.array(np.meshgrid(val_c, np.arange(n_all), indexing="ij")).reshape(2, -1).T
        xv, _, yv = self._batch(vpairs[:, 0], vpairs[:, 1])
        n_in = xv.shape[1]
        dev = self._device()
        on_dev = self.device_batches and dev.type == "cuda"
        # Embedding sizes: store 8, family 8, store type 3, cluster 4, level 2, roughly in line with
        # how many values each has. __setstate__ repeats the list; the two must stay the same.
        self.net_ = WindowMLP(n_in, self.n_cat_, [8, 8, 3, 4, 2], self.hidden, self.depth, self.dropout).to(dev)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        # The one-cycle schedule is sized for all max_epochs, so when early stopping ends the run
        # sooner the learning rate has not come all the way down yet.
        steps = int(np.ceil(len(pairs) / self.batch_size)) * self.max_epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.1)

        # The validation batch is built once, with numpy, and kept on the device. bottom_v marks
        # its bottom series: early stopping is judged on those alone, because they are the
        # forecasts that get scored; val_rmse_all is only logged.
        xv_t, cv_t = torch.from_numpy(xv).to(dev), torch.from_numpy(self.cats_[vpairs[:, 1]]).to(dev)
        yv_t = torch.from_numpy(np.nan_to_num(yv).astype("float32")).to(dev)
        mv_t = torch.from_numpy(np.isfinite(yv).astype("float32")).to(dev)
        bottom_v = torch.from_numpy(vpairs[:, 1] < self.n_bottom_).to(dev)
        if on_dev:
            self._to_device(dev)
            pairs_t = torch.from_numpy(pairs).to(dev)

        best, best_state, bad = np.inf, None, 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            self.net_.train()
            order = rng.permutation(len(pairs))
            order_t = torch.from_numpy(order).to(dev) if on_dev else None
            tot, cnt = 0.0, 0.0
            for b in range(0, len(order), self.batch_size):
                if on_dev:
                    idx_t = pairs_t[order_t[b:b + self.batch_size]]
                    xt, _, y = self._batch_t(idx_t[:, 0], idx_t[:, 1])
                    ct = self.cats_t_[idx_t[:, 1]]
                    mt = torch.isfinite(y).float()
                    yt = torch.nan_to_num(y)
                    msum = float(mt.sum())
                    if msum == 0:
                        continue
                else:
                    idx = pairs[order[b:b + self.batch_size]]
                    x, _, y = self._batch(idx[:, 0], idx[:, 1])
                    m = np.isfinite(y)
                    if not m.any():
                        continue
                    xt, ct = torch.from_numpy(x).to(dev), torch.from_numpy(self.cats_[idx[:, 1]]).to(dev)
                    yt = torch.from_numpy(np.nan_to_num(y).astype("float32")).to(dev)
                    mt = torch.from_numpy(m.astype("float32")).to(dev)
                    msum = float(mt.sum())
                # Squared error over the target days that exist. Output and target are both
                # log1p(sales) minus the same level, so the level cancels in the difference and this
                # is the RMSLE objective, the same one LightGBM and the sequence models train on.
                loss = (((self.net_(xt, ct) - yt) ** 2) * mt).sum() / mt.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * msum
                cnt += msum
            self.net_.eval()
            with torch.no_grad():
                err = ((self.net_(xv_t, cv_t) - yv_t) ** 2) * mv_t
                val_all = float(torch.sqrt(err.sum() / mv_t.sum()))
                val_bottom = float(torch.sqrt(err[bottom_v].sum() / mv_t[bottom_v].sum()))
            self.history_.append({"epoch": epoch + 1, "train_rmse": np.sqrt(tot / cnt),
                                  "val_rmse_bottom": val_bottom, "val_rmse_all": val_all,
                                  "seconds": time.time() - t0})
            if self.verbose:
                print(f"  epoch {epoch + 1:2d}  train {np.sqrt(tot / cnt):.4f}  val(bottom) {val_bottom:.4f}"
                      f"  [{time.time() - t0:.0f}s]")
            # Early stopping on the 16 days before the cutoff, keeping the best weights (as a CPU
            # copy). The other option was a fixed number of epochs chosen on the CV folds. I did not
            # take it because the best epoch moves a lot: from 1 to 11 between seeds and cutoffs in
            # notebook 07, since the validation window is a single 16-day period. Averaging the
            # seeds (SeedEnsemble) then removes much of the noise this leaves in each network.
            if val_bottom < best - 1e-4:
                best, bad = val_bottom, 0
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self._drop_device()
        self.net_.load_state_dict(best_state)
        # Two numbers that look the same and are not. best_epoch_ is the epoch with the lowest
        # validation RMSLE. The restored weights (best_state) are those of the last epoch that
        # improved the best score by more than 1e-4, so they can come from an earlier epoch whose
        # score is within 1e-4 of that minimum. Notebook 07 says the same next to its table.
        self.best_epoch_ = int(np.argmin([h["val_rmse_bottom"] for h in self.history_]) + 1)
        self.n_train_samples_ = len(pairs)

        # Freeze everything that depends on sales at the cutoff, once, and drop the big arrays.
        # After this the model needs nothing but the forecast rows, so the MLflow pyfunc
        # (pyfunc_model.py) calls it like any other member. horizon.py freezes its recent features
        # at the cutoff in the same way.
        ci = np.full(n_all, cpos)
        self.hist_x_, self.hist_level_ = self._history_block(self.logs_, self.known_, ci, np.arange(n_all))
        del self.logs_, self.target_, self.known_, self.cal_
        self.fit_seconds_ = time.time() - t0
        return self

    # --- prediction ----------------------------------------------------------------------------
    def predict_hierarchy(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Forecasts for every hierarchy series and horizon day (original scale, before zero rules).

        rows must cover all 1,782 series for the 16 days after the cutoff (as test.csv does),
        because promotions and holiday shares of the aggregates are computed from them. A missing
        row is filled with no promotion and no holiday, without a warning. Each forecast also reads
        the promotions and holidays of all 16 target days of its series, so a missing row moves the
        forecasts of the days that are there too. This is one more reason behind the README's rule
        to pass the whole 16-day batch.
        """
        dates = pd.date_range(self.cutoff + pd.Timedelta(days=1), periods=H)
        frame = rows
        grid = (self.series_.loc[self.series_["level"] == "bottom", SERIES_KEYS]
                .merge(pd.DataFrame({"date": dates}), how="cross"))
        frame = grid.merge(frame[SERIES_KEYS + ["date", "onpromotion"] + HOL_COLS], on=SERIES_KEYS + ["date"],
                           how="left").fillna({"onpromotion": 0, **{c: 0 for c in HOL_COLS}})
        known = known_inputs(frame, self.n_bottom_, self.S_)                 # H x n_all x F
        cal = _calendar(dates)                                               # H x C
        n_all = len(self.series_)
        x_fut = self._future_block(known.transpose(1, 0, 2), np.broadcast_to(cal, (n_all,) + cal.shape))
        x = np.hstack([self.hist_x_, x_fut])
        self.net_.eval()
        dev = next(self.net_.parameters()).device
        with torch.no_grad():
            out = self.net_(torch.from_numpy(x).to(dev), torch.from_numpy(self.cats_).to(dev)).cpu().numpy()
        logp = out + self.hist_level_[:, None]
        res = self.series_.loc[self.series_.index.repeat(H)].reset_index(drop=True)
        res["date"] = np.tile(dates, n_all)
        res["pred"] = np.clip(np.expm1(logp.ravel()), 0, None)
        return res

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Bottom-level forecasts aligned with rows, zero-forecast rule applied."""
        return _bottom_with_zero_rule(self.predict_hierarchy(rows), rows, self.status_)

    # Pickle the weights as CPU tensors and rebuild the network on load, so a model trained on a
    # GPU loads on a machine without one (the registered ensemble runs it on the CPU).
    def __getstate__(self):
        state = self.__dict__.copy()
        state["net_state_"] = {k: v.cpu() for k, v in self.net_.state_dict().items()} if "net_" in state else None
        state.pop("net_", None)
        return state

    def __setstate__(self, state):
        net_state = state.pop("net_state_", None)
        self.__dict__.update(state)
        if net_state is not None:
            # input width: the frozen history block, plus for each of the 16 target days 1 promotion
            # column, 7 holiday flags (known_inputs) and 13 calendar columns (_calendar)
            n_in = self.hist_x_.shape[1] + H * (len(HOL_COLS) + 1 + 13)
            self.net_ = WindowMLP(n_in, self.n_cat_, [8, 8, 3, 4, 2], self.hidden, self.depth, self.dropout)
            self.net_.load_state_dict(net_state)
            self.net_.eval()


def _bottom_with_zero_rule(h: pd.DataFrame, rows: pd.DataFrame, status: pd.DataFrame) -> np.ndarray:
    """Bottom-level forecasts aligned to rows, with the zero-forecast rule applied (the same rule
    as the other models: data.zero_forecast_mask, including its promotion exception). A row whose
    series the network does not know gets 0, which is also what the rule says for it."""
    b = h[h["level"] == "bottom"][SERIES_KEYS + ["date", "pred"]]
    pred = rows[SERIES_KEYS + ["date"]].merge(b, on=SERIES_KEYS + ["date"], how="left")["pred"]
    pred = pred.fillna(0).to_numpy()
    pred[zero_forecast_mask(rows, status)] = 0.0
    return pred


# ------------------------------------------------------------------------------------------------
# Seed ensemble
# ------------------------------------------------------------------------------------------------
@dataclass
class SeedEnsemble:
    """The same network trained with several random seeds; forecasts averaged on the log1p scale.

    A single network's forecast depends on its random initialisation and on the order of the
    training batches, and with early stopping on one 16-day window that noise is not small.
    Averaging networks that differ only in the seed removes part of that noise (variance) without
    changing the model or tuning anything, so it is a safe, standard gain. In notebook 07 it paid:
    one network scores CV 0.3858, the average of five 0.3823. Over k = 1..5 seeds the curve is
    0.3858, 0.3836, 0.3825, 0.3821, 0.3823, flat after three or four, so five is enough and more
    seeds would only cost training time.

    The average is on the log1p scale, the scale RMSLE is measured on, the same way
    ensemble.combine averages the members of the final ensemble.

    Interface identical to DeepForecaster (fit / predict / predict_hierarchy, S_, series_, ...).
    """
    seeds: tuple = (42, 43, 44, 45, 46)
    params: dict = field(default_factory=dict)      # passed to every DeepForecaster
    verbose: bool = True
    device: str = "auto"                            # passed to every DeepForecaster (params wins)

    name = "deep_mlp_seed_ensemble"

    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp) -> "SeedEnsemble":
        t0 = time.time()
        self.members_ = []
        for s in self.seeds:
            m = DeepForecaster(seed=s, verbose=False, **{"device": self.device, **self.params}).fit(df, cutoff)
            self.members_.append(m)
            if self.verbose:
                print(f"  seed {s}: best epoch {m.best_epoch_}, "
                      f"val(bottom) {min(h['val_rmse_bottom'] for h in m.history_):.4f}, {m.fit_seconds_ / 60:.1f} min")
        # cutoff, hierarchy and series status do not depend on the seed: take them from the first
        m0 = self.members_[0]
        self.cutoff, self.series_, self.S_, self.status_ = m0.cutoff, m0.series_, m0.S_, m0.status_
        self.best_epoch_ = [m.best_epoch_ for m in self.members_]
        self.n_train_samples_ = m0.n_train_samples_
        self.history_ = [dict(h, seed=m.seed) for m in self.members_ for h in m.history_]
        self.fit_seconds_ = time.time() - t0
        return self

    def predict_hierarchy(self, rows: pd.DataFrame) -> pd.DataFrame:
        """The members' forecasts per hierarchy series and day, averaged on the log1p scale."""
        hs = [m.predict_hierarchy(rows) for m in self.members_]
        res = hs[0].copy()
        res["pred"] = np.expm1(np.mean([np.log1p(h["pred"].to_numpy()) for h in hs], axis=0))
        return res

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return _bottom_with_zero_rule(self.predict_hierarchy(rows), rows, self.status_)
