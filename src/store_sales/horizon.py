"""Horizon-specific LightGBM: separate models for groups of forecast days, each one using the
freshest sales data that is still known at forecast time.

Why
    The main LightGBM models use one feature table for all 16 days, so every sales-based input is
    lagged at least 16 days and day 1 of the forecast ignores the last 15 days. That is the price
    of the lag-16 rule in features.py, and this module is where I win part of it back. A lag of L
    days is known at forecast time for every horizon h <= L, because day c+h reads day c+h-L,
    which is on or before the cutoff c. So a model whose recent features use lag L can serve
    horizons 1 to L. I train one model per group of horizons:

        horizon 1       lag 1           horizons 5-8     lag 8
        horizon 2       lag 2           horizons 9-12    lag 12
        horizons 3-4    lag 4           horizons 13-16   the existing lag-16 regression model

    This is the direct multi-step strategy in its full form: one model per group of horizons
    instead of one model for all of them. I did not go as far as one model per day, which would
    mean 16 fits per cutoff. The groups get wider further out because a fresher lag should matter
    most on the first days, and the CV results agree: the gain is largest on days 1 and 2. What
    the grouping costs is that inside a group the earlier days use a lag that is a bit older than
    they could (horizon 5 reads lag 8).

    Each group model keeps every lag >= 16 feature and adds recent ones: the last 6 days from lag
    L, the same weekday in the four most recent weeks that are still known (1-4 weeks back for
    L <= 7, 2-5 weeks back for lags 8 and 12), rolling means, std, zero share and trend ending at
    lag L, and transactions and oil at lag L.

How it did
    On CV it beat the lag-16 model it extends, 0.3776 against 0.3807, and on days 1 and 2 it
    scored 0.357 against 0.368 and 0.370. It did not keep that lead on the holdout (0.4090,
    behind the hybrid and regression only). Over the five backtest windows it was the best member
    in four and third on the holdout. That kind of instability is what the ensemble (ensemble.py)
    is there to hedge.

Leakage
    Training rows are on or before the cutoff and read only earlier days. At forecast time the
    recent features are computed at the cutoff and frozen, the same way deep.py freezes the
    network's inputs, so a group model never sees a day after the cutoff, and the deployed pyfunc
    needs nothing beyond the forecast rows.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .data import series_status, trainable_mask
from .features import CATEGORICAL, FEATURES
from .models import DEFAULT_LGB_PARAMS, LGBMForecaster, _apply_zero_rule

H = config.HORIZON
SERIES_KEYS = ["store_nbr", "family"]
# (first horizon, last horizon). A group's lag L is its last horizon: the freshest lag that is
# still known on every day of the group.
GROUPS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 12))
ROLLS = [7, 14, 28, 56]


def recent_feature_names() -> list[str]:
    """Names of the recent features. They are the same in every group; only the lag L behind them
    changes. Two more, r_fam_lift and r_city_lift, were in this list during the v3 selection and
    were dropped by its ablation rule (artifacts/decision_analysis/v3_selection)."""
    return ([f"r_lag_{k}" for k in range(6)] + [f"r_dow_{k}" for k in range(4)] + ["r_dow_mean"]
            + [f"r_roll_mean_{w}" for w in ROLLS] + ["r_roll_std_28", "r_zero_share_28", "r_trend_28",
                                                     "r_trans_lag", "r_trans_roll28", "r_oil_lag"])


R_FEATURES = recent_feature_names()


def _recent_wide(df: pd.DataFrame, L: int, last_date: pd.Timestamp) -> dict[str, np.ndarray]:
    """Recent features with minimum lag L, as (dates x series) arrays.

    The calendar is extended to last_date (always cutoff + 16 here), so that _frozen can read
    the 16 forecast days, even if the table ends at the cutoff. The added days are NaN, and no
    valid group row ever reads them. Returns the arrays and the extended calendar."""
    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    n_series = len(df) // len(dates)
    ext = pd.date_range(dates[0], max(dates[-1], last_date))
    ls = pd.DataFrame(df["log_sales"].to_numpy("float32").reshape(n_series, -1).T, index=dates).reindex(ext)
    store_of = df["store_nbr"].to_numpy()[:: len(dates)]
    tr = (df.drop_duplicates(["store_nbr", "date"]).pivot(index="date", columns="store_nbr", values="transactions")
            .reindex(ext))
    tr = np.log1p(tr)[store_of]                                          # store value per series
    oil = df.drop_duplicates("date").set_index("date")["oil"].reindex(ext)

    out = {}
    for k in range(6):
        out[f"r_lag_{k}"] = ls.shift(L + k)
    d0 = int(np.ceil(L / 7) * 7)                                         # least multiple of 7 >= L
    dows = [ls.shift(d0 + 7 * k) for k in range(4)]
    for k in range(4):
        out[f"r_dow_{k}"] = dows[k]
    out["r_dow_mean"] = sum(dows) / 4
    base = ls.shift(L)
    for w in ROLLS:
        out[f"r_roll_mean_{w}"] = base.rolling(w, min_periods=1).mean()
    out["r_roll_std_28"] = base.rolling(28, min_periods=7).std()
    out["r_zero_share_28"] = (base == 0).astype("float32").where(base.notna()).rolling(28, min_periods=1).mean()
    out["r_trend_28"] = base.rolling(28, min_periods=7).mean() - ls.shift(L + 28).rolling(28, min_periods=7).mean()
    out["r_trans_lag"] = tr.shift(L)
    out["r_trans_roll28"] = tr.shift(L).rolling(28, min_periods=7).mean()
    oil_l = oil.shift(L).to_numpy("float32")
    out["r_oil_lag"] = pd.DataFrame(np.repeat(oil_l[:, None], n_series, axis=1), index=ext)
    return {k: v.to_numpy("float32") for k, v in out.items()}, ext


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by series and date and check the calendar is complete; the reshapes rely on both."""
    df = df.sort_values(SERIES_KEYS + ["date"]).reset_index(drop=True)
    n_dates = df["date"].nunique()
    assert len(df) == n_dates * df.groupby(SERIES_KEYS).ngroups, "calendar must be complete"
    return df


class HorizonLGBMForecaster:
    """Group models for horizons 1-12, plus the lag-16 regression model for horizons 13-16.

    Notebook 08 passes the lag-16 model in as `base`, and it is the same fitted object as the
    regression-only member of the ensemble. So on days 13-16 those two members forecast exactly
    the same, and since this model is also better on days 1-12, the CV weights leave regression
    only with 0.05 (ensemble.py)."""
    name = "regression_by_horizon"

    def __init__(self, params: dict | None = None, rounds: dict | None = None, base_rounds: int = 120,
                 groups=GROUPS, verbose: bool = True):
        self.params = {**DEFAULT_LGB_PARAMS, **(params or {})}
        self.rounds = rounds or {}
        self.base_rounds = int(base_rounds)
        self.groups = tuple(groups)
        self.verbose = verbose

    # --- data ----------------------------------------------------------------------------------
    def _train_matrix(self, df, L, mask, last_date):
        """FEATURES plus the recent features with lag L, on the training rows. Also returns the wide
        arrays and their calendar, which _frozen reads."""
        rw, ext = _recent_wide(df, L, last_date)
        n_dates = df["date"].nunique()
        X = df[FEATURES].copy()
        for name in R_FEATURES:
            X[name] = rw[name][:n_dates].T.ravel()                       # long order (series, date)
        return X.loc[mask], rw, ext

    def _frozen(self, rw, ext, cutoff):
        """Recent features for the 16 days after the cutoff: (H x series x features).

        Kept in the fitted model, so predicting needs only the forecast rows."""
        pos = ext.get_indexer(pd.date_range(cutoff + pd.Timedelta(days=1), periods=H))
        return np.stack([rw[name][pos] for name in R_FEATURES], axis=2)

    # --- training ------------------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp, base: LGBMForecaster | None = None) -> "HorizonLGBMForecaster":
        """base: an already fitted lag-16 regression model (same df and cutoff) to reuse for
        horizons 13-16. Without it, one is fitted here with base_rounds rounds."""
        t0 = time.time()
        df = _sorted(df)
        self.cutoff = cutoff
        self.status_ = series_status(df, cutoff)
        self.series_ = df[SERIES_KEYS].drop_duplicates().reset_index(drop=True)
        mask = trainable_mask(df, self.status_, cutoff)
        y = df.loc[mask, "log_sales"].to_numpy("float64")
        self.boosters_, self.frozen_ = {}, {}
        # all groups train on the same rows and targets; only the lag of the recent features moves
        for h0, h1 in self.groups:
            X, rw, ext = self._train_matrix(df, h1, mask, cutoff + pd.Timedelta(days=H))
            ds = lgb.Dataset(X, y, categorical_feature=CATEGORICAL, free_raw_data=True)
            self.boosters_[h1] = lgb.train(self.params, ds, num_boost_round=int(self.rounds.get(h1, self.base_rounds)))
            self.frozen_[h1] = self._frozen(rw, ext, cutoff)
            if self.verbose:
                print(f"    horizons {h0}-{h1}: {self.boosters_[h1].current_iteration()} rounds [{time.time() - t0:.0f}s]")
        if base is not None:
            assert base.cutoff == cutoff and not base.use_ts
            self.base_ = base
        else:
            self.base_ = LGBMForecaster(self.params, self.base_rounds, use_ts=False).fit(df, cutoff)
        self.fit_seconds_ = time.time() - t0
        return self

    # --- prediction ----------------------------------------------------------------------------
    def predict_log(self, rows: pd.DataFrame) -> np.ndarray:
        """log1p forecast per row: days 13-16 from the lag-16 model, the earlier days from their
        group's model with the frozen recent features."""
        h = (pd.to_datetime(rows["date"]) - self.cutoff).dt.days.to_numpy()
        sidx = pd.MultiIndex.from_frame(self.series_).get_indexer(pd.MultiIndex.from_frame(rows[SERIES_KEYS]))
        out = np.zeros(len(rows))
        late = h > self.groups[-1][1]
        if late.any():
            out[late] = self.base_.booster_.predict(rows.loc[late, FEATURES])
        for h0, h1 in self.groups:
            sel = (h >= h0) & (h <= h1) & (sidx >= 0)
            if not sel.any():
                continue
            X = rows.loc[sel, FEATURES].copy()
            r = self.frozen_[h1][h[sel] - 1, sidx[sel]]
            for j, name in enumerate(R_FEATURES):
                X[name] = r[:, j]
            out[sel] = self.boosters_[h1].predict(X)
        return out

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        rows = rows.reset_index(drop=True)
        pred = np.clip(np.expm1(self.predict_log(rows)), 0, None)
        return _apply_zero_rule(rows, pred, self.status_)


def rounds_by_cv(df: pd.DataFrame, params: dict, groups=GROUPS, cutoffs=None, max_rounds: int = 2000) -> dict:
    """Boosting rounds per group: the mean early-stopping iteration (patience 100) over the CV
    folds, validated on that group's horizons only.

    The validation rows get their recent features from _frozen, exactly as at forecast time, so
    each group stops on the days it will really forecast. In notebook 08 this gave between 166
    and 413 rounds. The result is keyed by the group's last horizon, as `rounds` expects."""
    df = _sorted(df)
    p = {**DEFAULT_LGB_PARAMS, **(params or {})}
    iters = {h1: [] for _, h1 in groups}
    for c in cutoffs or config.CV_CUTOFFS:
        status = series_status(df, c)
        mask = trainable_mask(df, status, c)
        y = df.loc[mask, "log_sales"].to_numpy("float64")
        m = HorizonLGBMForecaster(params, groups=groups)
        for h0, h1 in groups:
            X, rw, ext = m._train_matrix(df, h1, mask, c + pd.Timedelta(days=H))
            vmask = df["date"].between(c + pd.Timedelta(days=h0), c + pd.Timedelta(days=h1)) & df["log_sales"].notna()
            v = df.loc[vmask]
            Xv = v[FEATURES].copy()
            frozen = m._frozen(rw, ext, c)
            hv = (v["date"] - c).dt.days.to_numpy()
            sv = pd.MultiIndex.from_frame(df[SERIES_KEYS].drop_duplicates()).get_indexer(pd.MultiIndex.from_frame(v[SERIES_KEYS]))
            r = frozen[hv - 1, sv]
            for j, name in enumerate(R_FEATURES):
                Xv[name] = r[:, j]
            dtr = lgb.Dataset(X, y, categorical_feature=CATEGORICAL)
            b = lgb.train(p, dtr, max_rounds, valid_sets=[lgb.Dataset(Xv, v["log_sales"].to_numpy(float), reference=dtr)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            iters[h1].append(b.best_iteration)
    return {h1: int(np.mean(v)) for h1, v in iters.items()}
