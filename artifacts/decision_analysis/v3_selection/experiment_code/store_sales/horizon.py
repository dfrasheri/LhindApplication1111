"""Horizon-specific LightGBM: separate models for groups of forecast days, each with the freshest
sales data that is still known at forecast time.

Why
    The main LightGBM models use one feature table for all 16 days, so every sales-based input is
    lagged >= 16 days and day 1 of the forecast ignores the last 15 days. A lag of L days is known
    at forecast time for every horizon h <= L (day c+h reads day c+h-L <= c). So a model whose
    recent features use lag L can serve horizons 1..L. We train one model per horizon group:

        horizons 1      → lag 1        horizons 5-8   → lag 8
        horizons 2      → lag 2        horizons 9-12  → lag 12
        horizons 3-4    → lag 4        horizons 13-16 → the existing lag-16 regression model

    This is the "direct" multi-step strategy in its full form (one model per horizon group instead
    of one model for all horizons). Each group model keeps every lag->=16 feature and adds recent
    ones: the last 6 days from lag L, the same weekday 1-4 weeks back, rolling means/std/zero share
    and trend ending at lag L, and transactions and oil at lag L.

Leakage
    Training rows are on or before the cutoff and read only earlier days. At forecast time the
    recent features are computed **at the cutoff** and frozen (like the network), so a group model
    only ever sees days <= cutoff, and the deployed pyfunc needs nothing beyond the forecast rows.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .data import series_status, trainable_mask
from .features import CATEGORICAL, FEATURES
from . import models as _models
from .models import DEFAULT_LGB_PARAMS, LGBMForecaster

H = config.HORIZON
SERIES_KEYS = ["store_nbr", "family"]
# (first horizon, last horizon); the lag L of the group's recent features = last horizon
GROUPS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 12))
ROLLS = [7, 14, 28, 56]


def recent_feature_names() -> list[str]:
    return ([f"r_lag_{k}" for k in range(6)] + [f"r_dow_{k}" for k in range(4)] + ["r_dow_mean"]
            + [f"r_roll_mean_{w}" for w in ROLLS] + ["r_roll_std_28", "r_zero_share_28", "r_trend_28",
                                                     "r_trans_lag", "r_trans_roll28", "r_oil_lag"])


R_FEATURES = recent_feature_names()
R_NEW = ["r_fam_lift", "r_city_lift"]
R_FEATURES_V3 = R_FEATURES + R_NEW


def _recent_wide(df: pd.DataFrame, L: int, last_date: pd.Timestamp) -> dict[str, np.ndarray]:
    """Recent features with minimum lag L as (dates x series) arrays on a calendar extended to
    last_date (days after the data are NaN and are never read by a valid group row)."""
    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    n_series = len(df) // len(dates)
    ext = pd.date_range(dates[0], max(dates[-1], last_date))
    ls = pd.DataFrame(df["log_sales"].to_numpy("float32").reshape(n_series, -1).T, index=dates).reindex(ext)
    store_of = df["store_nbr"].to_numpy()[:: len(dates)]
    tr = (df.drop_duplicates(["store_nbr", "date"]).pivot(index="date", columns="store_nbr", values="transactions")
            .reindex(ext))
    tr = np.log1p(tr)[store_of]                                          # broadcast store → series
    oil = df.drop_duplicates("date").set_index("date")["oil"].reindex(ext)

    out = {}
    for k in range(6):
        out[f"r_lag_{k}"] = ls.shift(L + k)
    d0 = int(np.ceil(L / 7) * 7)                                         # first same-weekday lag >= L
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
    # fresh cross-store signal: is this family taking off elsewhere (chain / same city)?
    sales = pd.DataFrame(df["sales"].to_numpy("float64").reshape(n_series, -1).T, index=dates).reindex(ext)
    for name, key in (("r_fam_lift", df["family"].to_numpy()[:: len(dates)]),
                      ("r_city_lift", (df["family"].astype(str) + "|" + df["city"].astype(str)).to_numpy()[:: len(dates)])):
        codes, _ = pd.factorize(key)
        tot = np.log1p(sales.T.groupby(codes).sum(min_count=1).T).shift(L)
        lift = tot.rolling(3, min_periods=1).mean() - tot.rolling(28, min_periods=7).mean()
        out[name] = lift.iloc[:, codes]
    return {k: v.to_numpy("float32") for k, v in out.items()}, ext


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(SERIES_KEYS + ["date"]).reset_index(drop=True)
    n_dates = df["date"].nunique()
    assert len(df) == n_dates * df.groupby(SERIES_KEYS).ngroups, "calendar must be complete"
    return df


class HorizonLGBMForecaster:
    """Group models for horizons 1-12 plus the lag-16 regression model for horizons 13-16."""
    name = "regression_by_horizon"

    def __init__(self, params: dict | None = None, rounds: dict | None = None, base_rounds: int = 120,
                 groups=GROUPS, verbose: bool = True, features=FEATURES, r_features=R_FEATURES):
        self.features, self.r_features = list(features), list(r_features)
        self.params = {**DEFAULT_LGB_PARAMS, **(params or {})}
        self.rounds = rounds or {}
        self.base_rounds = int(base_rounds)
        self.groups = tuple(groups)
        self.verbose = verbose

    # --- data ----------------------------------------------------------------------------------
    def _train_matrix(self, df, L, mask, last_date):
        rw, ext = _recent_wide(df, L, last_date)
        n_dates = df["date"].nunique()
        X = df[self.features].copy()
        for name in self.r_features:
            X[name] = rw[name][:n_dates].T.ravel()                       # long order (series, date)
        return X.loc[mask], rw, ext

    def _frozen(self, rw, ext, cutoff):
        """Recent features for the 16 days after the cutoff: (H x series x features)."""
        pos = ext.get_indexer(pd.date_range(cutoff + pd.Timedelta(days=1), periods=H))
        return np.stack([rw[name][pos] for name in self.r_features], axis=2)

    # --- training ------------------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp, base: LGBMForecaster | None = None) -> "HorizonLGBMForecaster":
        """base: an already fitted lag-16 regression model (same df and cutoff) to reuse for horizons 13-16."""
        t0 = time.time()
        df = _sorted(df)
        self.cutoff = cutoff
        self.status_ = series_status(df, cutoff)
        self.series_ = df[SERIES_KEYS].drop_duplicates().reset_index(drop=True)
        mask = trainable_mask(df, self.status_, cutoff)
        y = df.loc[mask, "log_sales"].to_numpy("float64")
        self.boosters_, self.frozen_ = {}, {}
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
            self.base_ = LGBMForecaster(self.params, self.base_rounds, use_ts=False, features=self.features).fit(df, cutoff)
        self.fit_seconds_ = time.time() - t0
        return self

    # --- prediction ----------------------------------------------------------------------------
    def predict_log(self, rows: pd.DataFrame) -> np.ndarray:
        h = (pd.to_datetime(rows["date"]) - self.cutoff).dt.days.to_numpy()
        sidx = pd.MultiIndex.from_frame(self.series_).get_indexer(pd.MultiIndex.from_frame(rows[SERIES_KEYS]))
        out = np.zeros(len(rows))
        late = h > self.groups[-1][1]
        if late.any():
            out[late] = self.base_.booster_.predict(rows.loc[late, self.features])
        for h0, h1 in self.groups:
            sel = (h >= h0) & (h <= h1) & (sidx >= 0)
            if not sel.any():
                continue
            X = rows.loc[sel, self.features].copy()
            r = self.frozen_[h1][h[sel] - 1, sidx[sel]]
            for j, name in enumerate(self.r_features):
                X[name] = r[:, j]
            out[sel] = self.boosters_[h1].predict(X)
        return out

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        rows = rows.reset_index(drop=True)
        pred = np.clip(np.expm1(self.predict_log(rows)), 0, None)
        return _models._apply_zero_rule(rows, pred, self.status_)


def rounds_by_cv(df: pd.DataFrame, params: dict, groups=GROUPS, cutoffs=None, max_rounds: int = 2000) -> dict:
    """Boosting rounds per group: mean early-stopping iteration (patience 100) over the CV folds,
    validated on that group's horizons only."""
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

# Recent features of the final horizon model. Ablation on the 8 training-period windows (2026-12-16,
# FEATURES_FINAL, rule: keep only if removing them worsens the 3 CV folds by >= 0.0003 or the 4
# season starts by >= 0.0005): removing r_fam_lift / r_city_lift worsened CV3 by 0.0002 and the
# season-start mean by 0.0002 -> dropped. R_NEW and _recent_wide's lift code stay for reference.
R_FEATURES_FINAL = R_FEATURES
