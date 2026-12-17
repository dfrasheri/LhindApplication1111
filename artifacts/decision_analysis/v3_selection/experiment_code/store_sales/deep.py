"""Deep learning model: one global neural network that forecasts all 16 days at once (PyTorch).

What it is
    A multi-layer perceptron over a window of each series' history, in the spirit of N-BEATS /
    "MLP-for-time-series" models. For one series and one cutoff c it reads
        * the last 56 days of log1p(sales) up to and including c, relative to the series level,
        * the last 56 days of promotions,
        * last year's sales around the same 16 days (days c-377 .. c-348), relative to last year's level,
        * the *known-in-advance* inputs of the 16 target days: promotions, holiday flags, calendar,
        * embeddings of store, family, store type, cluster and hierarchy level,
    and outputs 16 numbers: log1p(sales) on days c+1 .. c+16 minus the level (direct multi-output).

Why it complements LightGBM
    LightGBM uses one feature table for every horizon, so its sales inputs must be lagged >= 16 days
    and day 1 of the forecast ignores the latest 15 days. The network forecasts from the cutoff
    itself and has one output per horizon day, so it uses the most recent days (multi-output direct
    strategy, MIMO). Different inputs and a different model class produce errors that are only partly
    correlated, which is what makes an ensemble work.

Hierarchy
    The same network is trained on the 1,782 store x family series *and* on their aggregates
    (54 store totals, 33 family totals, 1 grand total). Inputs are relative to each series' own
    level, so one network serves every scale. The aggregate forecasts are the "base forecasts" of
    the upper levels for MinT reconciliation (reconcile.py).

Leakage
    Training samples use cutoffs c <= fit cutoff - 16, so every target is on or before the fit
    cutoff. The validation window for early stopping is the last one (c = cutoff - 16). At forecast
    time everything that depends on sales is frozen at the cutoff; only known-in-advance inputs
    (promotions, holidays, calendar) are read from the forecast rows.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config
from .data import series_status

SERIES_KEYS = ["store_nbr", "family"]
H = config.HORIZON
HOL_COLS = ["hol_national", "hol_regional", "hol_local", "hol_bridge", "hol_additional", "event", "workday"]
LEVELS = ["bottom", "store", "family", "total"]


# ------------------------------------------------------------------------------------------------
# Hierarchy: bottom series and their aggregates
# ------------------------------------------------------------------------------------------------
def hierarchy(series: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """All series of the hierarchy and the summing matrix S (n_all x n_bottom).

    series: the bottom series (store_nbr, family, type, cluster) in table order.
    Order of the returned series: bottom, store totals, family totals, grand total.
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
    """dates x bottom series matrix of `col` (frame sorted by store, family, date; full calendar)."""
    return frame[col].to_numpy(dtype="float64").reshape(n_series, -1).T


def _aggregate(Xb: np.ndarray, S: np.ndarray, how: str) -> np.ndarray:
    """Extend a dates x bottom matrix to all hierarchy series. how='sum' (NaN if all missing) or 'mean'."""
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
    """Per-date calendar features (known in advance): dow one-hot, payday, day of month, year end, season."""
    d = pd.DatetimeIndex(dates)
    dow = np.eye(7)[d.dayofweek]
    day = d.day.to_numpy()
    payday = ((day == 15) | d.is_month_end).astype(float)
    since = np.where(day >= 15, day - 15, day) / 15.0
    year_end = ((d.month == 12) & (day >= 20)).astype(float)
    doy = 2 * np.pi * d.dayofyear.to_numpy() / 365.25
    return np.column_stack([dow, payday, since, day / 31.0, year_end, np.sin(doy), np.cos(doy)]).astype("float32")


def known_inputs(frame: pd.DataFrame, n_series: int, S: np.ndarray) -> np.ndarray:
    """Known-in-advance inputs per (date, hierarchy series): log1p promo + 7 holiday flags.

    Used on the full table at fit time and on the forecast rows at predict time, so both go through
    exactly the same code. Aggregates: promotions are summed, holiday flags are averaged (= share of
    stores that have the holiday).
    """
    promo = _aggregate(_bottom_wide(frame, "onpromotion", n_series), S, "sum")
    hol = [_aggregate(_bottom_wide(frame, c, n_series), S, "mean") for c in HOL_COLS]
    return np.stack([np.log1p(np.nan_to_num(promo)) / 5.0] + hol, axis=-1).astype("float32")


def actual_hierarchy(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Actual sales of every hierarchy series for dates in [start, end] (NaN on closed days)."""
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
    """Global MLP forecaster with the same interface as the other models (fit / predict)."""
    lookback: int = 56
    hidden: int = 512
    depth: int = 3
    dropout: float = 0.1
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 4096
    max_epochs: int = 12
    patience: int = 3
    stride: int = 1                 # days between training cutoffs
    seed: int = config.SEED
    threads: int = 0                # 0 = torch default
    verbose: bool = True
    history_: list = field(default_factory=list, repr=False)

    name = "deep_mlp"

    # --- data ----------------------------------------------------------------------------------
    def _arrays(self, df: pd.DataFrame, cutoff: pd.Timestamp):
        """Build dates x series arrays for the whole hierarchy. Sales after the cutoff are hidden."""
        frame = df.sort_values(SERIES_KEYS + ["date"])
        bottom = frame.drop_duplicates(SERIES_KEYS)[SERIES_KEYS + ["type", "cluster"]]
        self.series_, self.S_ = hierarchy(bottom)
        n = len(bottom)
        self.n_bottom_ = n
        dates = pd.DatetimeIndex(np.sort(frame["date"].unique()))

        sales = frame["sales"].where(frame["log_sales"].notna())            # NaN on closed days
        sales = sales.where(frame["date"] <= cutoff)                        # never look past the cutoff
        sales_all = _aggregate(sales.to_numpy("float64").reshape(n, -1).T, self.S_, "sum")
        logs = np.log1p(sales_all).astype("float32")

        # first day with a sale: earlier days are "not started yet" (not real zeros)
        started = np.cumsum(np.nan_to_num(sales_all) > 0, axis=0) > 0
        logs_target = np.where(started, logs, np.nan)
        quake = (dates >= config.QUAKE_START) & (dates <= config.QUAKE_END)
        logs_target[quake] = np.nan

        known = known_inputs(frame, n, self.S_)
        cal = _calendar(dates)
        return dates, logs, logs_target, known, cal

    def _cats(self) -> np.ndarray:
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
        cnt = np.isfinite(x).sum(axis)
        return np.where(cnt > 0, np.nansum(x, axis) / np.maximum(cnt, 1), np.nan)

    def _history_block(self, logs, known, ci: np.ndarray, si: np.ndarray):
        """Inputs that depend on the past (all on or before the cutoff index ci)."""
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
        # last year around the 16 target days, relative to last year's level 28 days before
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
        """known_f: B x H x F, cal_f: B x H x C → B x H*(F+C)."""
        return np.concatenate([known_f, cal_f], axis=2).reshape(len(known_f), -1).astype("float32")

    def _batch(self, ci, si):
        x_hist, level = self._history_block(self.logs_, self.known_, ci, si)
        fut_idx = ci[:, None] + np.arange(1, H + 1)[None, :]
        x_fut = self._future_block(self.known_[fut_idx, si[:, None]], self.cal_[fut_idx])
        y = self.target_[fut_idx, si[:, None]] - level[:, None]
        return np.hstack([x_hist, x_fut]), level, y

    # --- training ------------------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp) -> "DeepForecaster":
        t0 = time.time()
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
        first = max(int(np.searchsorted(dates, config.FIT_START)), 364 + 14 + self.lookback)
        train_c = np.arange(first, cpos - 2 * H + 1, self.stride)
        val_c = np.array([cpos - H])

        pairs = np.array(np.meshgrid(train_c, np.arange(n_all), indexing="ij")).reshape(2, -1).T
        vpairs = np.array(np.meshgrid(val_c, np.arange(n_all), indexing="ij")).reshape(2, -1).T
        xv, _, yv = self._batch(vpairs[:, 0], vpairs[:, 1])
        n_in = xv.shape[1]
        self.net_ = WindowMLP(n_in, self.n_cat_, [8, 8, 3, 4, 2], self.hidden, self.depth, self.dropout)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = int(np.ceil(len(pairs) / self.batch_size)) * self.max_epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.1)

        xv_t, cv_t = torch.from_numpy(xv), torch.from_numpy(self.cats_[vpairs[:, 1]])
        yv_t = torch.from_numpy(np.nan_to_num(yv).astype("float32"))
        mv_t = torch.from_numpy(np.isfinite(yv).astype("float32"))
        bottom_v = torch.from_numpy(vpairs[:, 1] < self.n_bottom_)

        best, best_state, bad = np.inf, None, 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            self.net_.train()
            order = rng.permutation(len(pairs))
            tot, cnt = 0.0, 0.0
            for b in range(0, len(order), self.batch_size):
                idx = pairs[order[b:b + self.batch_size]]
                x, _, y = self._batch(idx[:, 0], idx[:, 1])
                m = np.isfinite(y)
                if not m.any():
                    continue
                xt, ct = torch.from_numpy(x), torch.from_numpy(self.cats_[idx[:, 1]])
                yt, mt = torch.from_numpy(np.nan_to_num(y).astype("float32")), torch.from_numpy(m.astype("float32"))
                loss = (((self.net_(xt, ct) - yt) ** 2) * mt).sum() / mt.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * float(mt.sum())
                cnt += float(mt.sum())
            self.net_.eval()
            with torch.no_grad():
                err = ((self.net_(xv_t, cv_t) - yv_t) ** 2) * mv_t
                val_all = float(np.sqrt(err.sum() / mv_t.sum()))
                val_bottom = float(np.sqrt(err[bottom_v].sum() / mv_t[bottom_v].sum()))
            self.history_.append({"epoch": epoch + 1, "train_rmse": np.sqrt(tot / cnt),
                                  "val_rmse_bottom": val_bottom, "val_rmse_all": val_all,
                                  "seconds": time.time() - t0})
            if self.verbose:
                print(f"  epoch {epoch + 1:2d}  train {np.sqrt(tot / cnt):.4f}  val(bottom) {val_bottom:.4f}"
                      f"  [{time.time() - t0:.0f}s]")
            if val_bottom < best - 1e-4:
                best, best_state, bad = val_bottom, copy.deepcopy(self.net_.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin([h["val_rmse_bottom"] for h in self.history_]) + 1)
        self.n_train_samples_ = len(pairs)

        # freeze everything that depends on sales at the cutoff; drop the big arrays
        ci = np.full(n_all, cpos)
        self.hist_x_, self.hist_level_ = self._history_block(self.logs_, self.known_, ci, np.arange(n_all))
        del self.logs_, self.target_, self.known_, self.cal_
        self.fit_seconds_ = time.time() - t0
        return self

    # --- prediction ----------------------------------------------------------------------------
    def predict_hierarchy(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Forecasts for every hierarchy series and horizon day (original scale, before zero rules).

        rows must cover all 1,782 series for the 16 days after the cutoff (as test.csv does),
        because promotions and holiday shares of the aggregates are computed from them.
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
        with torch.no_grad():
            out = self.net_(torch.from_numpy(x), torch.from_numpy(self.cats_)).numpy()
        logp = out + self.hist_level_[:, None]
        res = self.series_.loc[self.series_.index.repeat(H)].reset_index(drop=True)
        res["date"] = np.tile(dates, n_all)
        res["pred"] = np.clip(np.expm1(logp.ravel()), 0, None)
        return res

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return _bottom_with_zero_rule(self.predict_hierarchy(rows), rows, self.status_)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["net_state_"] = {k: v.cpu() for k, v in self.net_.state_dict().items()} if "net_" in state else None
        state.pop("net_", None)
        return state

    def __setstate__(self, state):
        net_state = state.pop("net_state_", None)
        self.__dict__.update(state)
        if net_state is not None:
            n_in = self.hist_x_.shape[1] + H * (len(HOL_COLS) + 1 + 13)
            self.net_ = WindowMLP(n_in, self.n_cat_, [8, 8, 3, 4, 2], self.hidden, self.depth, self.dropout)
            self.net_.load_state_dict(net_state)
            self.net_.eval()


def _bottom_with_zero_rule(h: pd.DataFrame, rows: pd.DataFrame, status: pd.DataFrame) -> np.ndarray:
    """Bottom-level forecasts aligned to rows, with the inactivity rule (forecast 0) applied."""
    b = h[h["level"] == "bottom"][SERIES_KEYS + ["date", "pred"]]
    pred = rows[SERIES_KEYS + ["date"]].merge(b, on=SERIES_KEYS + ["date"], how="left")["pred"]
    pred = pred.fillna(0).to_numpy()
    z = rows[SERIES_KEYS].merge(status[SERIES_KEYS + ["predict_zero"]], on=SERIES_KEYS, how="left")
    pred[z["predict_zero"].fillna(True).to_numpy()] = 0.0
    return pred


# ------------------------------------------------------------------------------------------------
# Seed ensemble
# ------------------------------------------------------------------------------------------------
@dataclass
class SeedEnsemble:
    """The same network trained with several random seeds; forecasts averaged on the log1p scale.

    A single network's forecast depends on its random initialisation and on the order of the
    training batches. Averaging networks that differ only in the seed removes part of that noise
    (variance) without changing the model or tuning anything, so it is a safe, standard gain.
    Interface identical to DeepForecaster (fit / predict / predict_hierarchy, S_, series_, ...).
    """
    seeds: tuple = (42, 43, 44, 45, 46)
    params: dict = field(default_factory=dict)      # passed to every DeepForecaster
    verbose: bool = True

    name = "deep_mlp_seed_ensemble"

    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp) -> "SeedEnsemble":
        t0 = time.time()
        self.members_ = []
        for s in self.seeds:
            m = DeepForecaster(seed=s, verbose=False, **self.params).fit(df, cutoff)
            self.members_.append(m)
            if self.verbose:
                print(f"  seed {s}: best epoch {m.best_epoch_}, "
                      f"val(bottom) {min(h['val_rmse_bottom'] for h in m.history_):.4f}, {m.fit_seconds_ / 60:.1f} min")
        m0 = self.members_[0]
        self.cutoff, self.series_, self.S_, self.status_ = m0.cutoff, m0.series_, m0.S_, m0.status_
        self.best_epoch_ = [m.best_epoch_ for m in self.members_]
        self.n_train_samples_ = m0.n_train_samples_
        self.history_ = [dict(h, seed=m.seed) for m in self.members_ for h in m.history_]
        self.fit_seconds_ = time.time() - t0
        return self

    def predict_hierarchy(self, rows: pd.DataFrame) -> pd.DataFrame:
        hs = [m.predict_hierarchy(rows) for m in self.members_]
        res = hs[0].copy()
        res["pred"] = np.expm1(np.mean([np.log1p(h["pred"].to_numpy()) for h in hs], axis=0))
        return res

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return _bottom_with_zero_rule(self.predict_hierarchy(rows), rows, self.status_)
