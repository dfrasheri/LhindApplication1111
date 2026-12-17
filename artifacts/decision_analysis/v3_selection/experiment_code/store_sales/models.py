"""Forecasting models: seasonal-naive baseline, time series model, regression model and the hybrid.

All models share one interface:
    model.fit(table, cutoff)     # uses only rows with date <= cutoff
    model.predict(rows)          # rows: slice of the feature table for dates in (cutoff, cutoff + 16]
and return sales on the original scale (clipped at 0).

Hybrid = FourierTrendModel (trend + seasonality, one small linear model per series)
       + LightGBM trained on its residuals (everything the linear model cannot explain:
         promotions, holidays, paydays, store effects, interactions).
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .data import series_status, trainable_mask
from .features import CATEGORICAL, FEATURES, _wide

SERIES_KEYS = ["store_nbr", "family"]
PROMO_WAKES = False


def _apply_zero_rule(rows: pd.DataFrame, pred: np.ndarray, status: pd.DataFrame) -> np.ndarray:
    """Force 0 for series that never sold, or sold nothing in the last INACTIVE_DAYS before cutoff."""
    z = rows[SERIES_KEYS].merge(status[SERIES_KEYS + ["predict_zero"]], on=SERIES_KEYS, how="left")
    zero = z["predict_zero"].fillna(True).to_numpy()   # unseen series → 0
    if PROMO_WAKES:
        # a scheduled promotion (known in advance) lifts the rule from its first day onwards
        promo = (rows["onpromotion"].fillna(0) > 0).astype(int)
        order = rows[["store_nbr", "family", "date"]].assign(p=promo.to_numpy(), i=np.arange(len(rows)))
        order = order.sort_values(["store_nbr", "family", "date"])
        started = order.groupby(["store_nbr", "family"])["p"].cummax().to_numpy() > 0
        woke = np.zeros(len(rows), bool); woke[order["i"].to_numpy()] = started
        never = rows[SERIES_KEYS].merge(status[SERIES_KEYS + ["never_sold"]], on=SERIES_KEYS, how="left")["never_sold"].fillna(True).to_numpy()
        zero = zero & ~(woke & ~never)
    pred = pred.copy()
    pred[zero] = 0.0
    return pred


# ------------------------------------------------------------------------------------------------
# Baseline
# ------------------------------------------------------------------------------------------------
class SeasonalNaive:
    """Repeat the last observed week: each forecast day gets the sales of the same weekday in the
    7 days up to the cutoff."""
    name = "seasonal_naive"

    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp) -> "SeasonalNaive":
        week = df[(df["date"] > cutoff - pd.Timedelta(days=7)) & (df["date"] <= cutoff)]
        self.cutoff = cutoff
        self.last_week_ = (week.assign(dow=week["date"].dt.dayofweek)
                           [SERIES_KEYS + ["dow", "sales"]].rename(columns={"sales": "naive"}))
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        r = rows.assign(dow=rows["date"].dt.dayofweek)[SERIES_KEYS + ["dow"]]
        out = r.merge(self.last_week_, on=SERIES_KEYS + ["dow"], how="left")["naive"]
        return out.fillna(0).clip(lower=0).to_numpy()


# ------------------------------------------------------------------------------------------------
# Time series model: linear trend + Fourier seasonality, one per series (local)
# ------------------------------------------------------------------------------------------------
@dataclass
class FourierTrendModel:
    """log1p(sales) = level + trend * t + weekly Fourier terms (+ optional yearly terms), per series.

    Fitted on the last `window_days` days before the cutoff (a rolling window).

    Why this model for ~1,800 series: it is a linear regression with a shared design matrix, so
    fitting all 1,782 series takes about a second, whereas 1,782 SARIMA or Prophet fits take
    minutes to hours. It models the trend and the weekly seasonality explicitly and extrapolates
    smoothly for 16 days.

    Why a short window and no yearly terms by default: CV (notebook 03) showed that a local trend
    over the last ~3 months beats a 2-year fit with yearly Fourier terms. Sales levels shift (new
    stores, earthquake, ramp-ups) and a long linear trend extrapolates those shifts badly. Over a
    16-day horizon the yearly cycle is almost flat; the regression model covers it with lag_364,
    dayofyear and the holiday flags.

    Short histories: with fewer than `min_days_trend` valid days (new store or new family) a series
    gets level + weekly only, because a trend fitted on a few weeks of ramp-up extrapolates badly.
    """
    window_days: int = 91
    weekly_order: int = 3          # 3 sin/cos pairs = full weekly shape (6 free parameters)
    yearly_order: int = 0
    use_trend: bool = True
    ridge: float = 1.0             # small L2 penalty on the non-intercept terms, for stability
    min_days_trend: int = 60
    min_days_weekly: int = 14

    def _design(self, dates) -> np.ndarray:
        dates = pd.DatetimeIndex(dates)
        t = ((dates - self.origin_).days.to_numpy() / 365.25)[:, None]
        cols = [np.ones_like(t), t]
        dow = dates.dayofweek.to_numpy()[:, None]
        doy = dates.dayofyear.to_numpy()[:, None]
        for k in range(1, self.weekly_order + 1):
            cols += [np.sin(2 * np.pi * k * dow / 7), np.cos(2 * np.pi * k * dow / 7)]
        for k in range(1, self.yearly_order + 1):
            cols += [np.sin(2 * np.pi * k * doy / 365.25), np.cos(2 * np.pi * k * doy / 365.25)]
        return np.hstack(cols)

    def _column_sets(self):
        k_week, k_year = 2 * self.weekly_order, 2 * self.yearly_order
        k = 2 + k_week + k_year
        seasonal = np.r_[2:k]
        full = np.r_[0, 1, seasonal] if self.use_trend else np.r_[0, seasonal]
        return k, {"full": full, "weekly": np.r_[0, 2:2 + k_week], "level": np.array([0])}

    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp,
            status: pd.DataFrame | None = None) -> "FourierTrendModel":
        start = cutoff - pd.Timedelta(days=self.window_days - 1)
        self.origin_, self.cutoff_ = start, cutoff
        status = series_status(df, cutoff) if status is None else status
        mask = trainable_mask(df, status, cutoff, start=start)

        in_window = df["date"].between(start, cutoff)
        sub = df.loc[in_window, SERIES_KEYS + ["date", "log_sales"]]
        Y = _wide(sub, "log_sales").to_numpy()
        M = _wide(sub.assign(m=mask[in_window].to_numpy().astype("float32")), "m").to_numpy() > 0
        X = self._design(np.sort(sub["date"].unique()))

        self.series_index_ = pd.MultiIndex.from_frame(sub[SERIES_KEYS].drop_duplicates())
        k, sets = self._column_sets()
        coef = np.zeros((Y.shape[1], k))
        kinds = []
        for j in range(Y.shape[1]):
            rows = M[:, j]
            n = int(rows.sum())
            kind = ("none" if n == 0 else "full" if n >= self.min_days_trend
                    else "weekly" if n >= self.min_days_weekly else "level")
            kinds.append(kind)
            if n == 0:
                continue
            cols = sets[kind]
            Xj, yj = X[rows][:, cols], Y[rows, j]
            penalty = self.ridge * np.eye(len(cols))
            penalty[0, 0] = 0.0                                  # don't shrink the level
            coef[j, cols] = np.linalg.solve(Xj.T @ Xj + penalty, Xj.T @ yj)
        self.coef_, self.kind_ = coef, np.array(kinds)
        return self

    def predict_log(self, rows: pd.DataFrame) -> np.ndarray:
        """Prediction on the log1p scale for each row."""
        idx = self.series_index_.get_indexer(pd.MultiIndex.from_frame(rows[SERIES_KEYS]))
        X = self._design(rows["date"])
        out = np.einsum("ij,ij->i", X, self.coef_[np.clip(idx, 0, None)])
        out[idx < 0] = 0.0
        return out


def oos_ts_predictions(df: pd.DataFrame, last_cutoff: pd.Timestamp, ts_params: dict | None = None,
                       first_date: pd.Timestamp = config.FIT_START) -> np.ndarray:
    """Out-of-sample time series forecasts for every row from `first_date` to last_cutoff + 16.

    The time series model is refitted every 16 days (cutoffs last_cutoff, last_cutoff - 16, ...)
    and each fit only predicts the 16 days after its own cutoff. So every value is a genuine
    1-16-day-ahead forecast, made with data up to its block's cutoff, exactly like at forecast time.

    Why: if the regression model learns from *in-sample* residuals, it sees errors that are much
    smaller and better behaved than the errors the time series model makes when it extrapolates,
    and the hybrid gets worse (notebook 03 shows this). This is the same idea as out-of-fold
    predictions in stacking.

    Leakage: a row in (c, c + 16] only uses data <= c. Any CV cutoff on the same 16-day grid
    (TRAIN_END - 16k) sees no information from after its cutoff.
    """
    ts_params = ts_params or {}
    out = np.full(len(df), np.nan)
    dates = df["date"]
    c = last_cutoff
    while c >= first_date - pd.Timedelta(days=config.HORIZON):
        ts = FourierTrendModel(**ts_params).fit(df, c)
        rows = dates.between(c + pd.Timedelta(days=1), c + pd.Timedelta(days=config.HORIZON)).to_numpy()
        out[rows] = ts.predict_log(df.loc[rows])
        c -= pd.Timedelta(days=config.HORIZON)
    return out


class TimeSeriesForecaster:
    """The time series model on its own (for the comparison table)."""
    name = "ts_fourier"

    def __init__(self, ts_params: dict | None = None):
        self.ts_params = ts_params or {}

    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp) -> "TimeSeriesForecaster":
        self.cutoff = cutoff
        self.status_ = series_status(df, cutoff)
        self.ts_ = FourierTrendModel(**self.ts_params).fit(df, cutoff, self.status_)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        pred = np.clip(np.expm1(self.ts_.predict_log(rows)), 0, None)
        return _apply_zero_rule(rows, pred, self.status_)


# ------------------------------------------------------------------------------------------------
# Regression model and hybrid (LightGBM, one global model)
# ------------------------------------------------------------------------------------------------
DEFAULT_LGB_PARAMS = {
    "objective": "regression",        # L2 on log1p(sales) = optimising RMSLE directly
    "learning_rate": 0.05,
    "num_leaves": 255,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": config.SEED,
}


class LGBMForecaster:
    """One global LightGBM model across all series.

    use_ts=False → "regression only": target is log1p(sales).
    use_ts=True  → "hybrid": LightGBM learns the residual log1p(sales) - ts_pred of the time
                   series model and also sees ts_pred as a feature. Forecast =
                   expm1(ts_pred + residual_pred), clipped at 0. On the training rows ts_pred
                   is the out-of-sample forecast from oos_ts_predictions; for the forecast rows
                   it comes from the time series model fitted at the cutoff.

    Why global: 1,782 series, many short or sparse. A global model shares what it learns about
    promotions, holidays and paydays across all of them, needs ~1 minute to train instead of 1,782
    fits, and still learns series-specific behaviour through store/family features and the lags.
    """

    def __init__(self, params: dict | None = None, num_boost_round: int = 600,
                 use_ts: bool = True, ts_params: dict | None = None, features=FEATURES):
        self.params = {**DEFAULT_LGB_PARAMS, **(params or {})}
        self.num_boost_round = int(num_boost_round)
        self.use_ts = use_ts
        self.ts_params = ts_params or {}
        self.features = list(features)
        self.name = "hybrid" if use_ts else "regression_lgbm"

    @property
    def model_features(self) -> list[str]:
        return self.features + (["ts_pred"] if self.use_ts else [])

    # --- the pieces are separate so tuning can build the training matrix once per fold ----------
    def prepare(self, df: pd.DataFrame, cutoff: pd.Timestamp, ts_oos: np.ndarray | None = None):
        """Fit the series status and (for the hybrid) the time series model; return X, y.

        ts_oos: optional precomputed oos_ts_predictions for a cutoff grid that contains `cutoff`
        (tuning reuses one computation for all folds). Computed here if not given.
        """
        self.cutoff = cutoff
        self.status_ = series_status(df, cutoff)
        mask = trainable_mask(df, self.status_, cutoff)
        if self.use_ts:
            if ts_oos is None:
                ts_oos = oos_ts_predictions(df, cutoff, self.ts_params)
            mask &= ~np.isnan(ts_oos)
            self.ts_ = FourierTrendModel(**self.ts_params).fit(df, cutoff, self.status_)
        train = df.loc[mask]
        X = train[self.features].copy()
        y = train["log_sales"].to_numpy(dtype="float64")
        if self.use_ts:
            ts = ts_oos[mask.to_numpy()]
            X["ts_pred"] = ts
            y = y - ts
        return X, y

    def design(self, rows: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Feature matrix for prediction rows, plus the time series part (0 for regression only)."""
        X = rows[self.features].copy()
        ts = self.ts_.predict_log(rows) if self.use_ts else np.zeros(len(rows))
        if self.use_ts:
            X["ts_pred"] = ts
        return X, ts

    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp,
            ts_oos: np.ndarray | None = None) -> "LGBMForecaster":
        X, y = self.prepare(df, cutoff, ts_oos)
        dtrain = lgb.Dataset(X, y, categorical_feature=CATEGORICAL, free_raw_data=True)
        self.booster_ = lgb.train(self.params, dtrain, num_boost_round=self.num_boost_round)
        return self

    def predict_components(self, rows: pd.DataFrame) -> pd.DataFrame:
        """ts part, regression part and final forecast, all on the log1p scale except `pred`."""
        X, ts = self.design(rows)
        reg = self.booster_.predict(X)
        pred = _apply_zero_rule(rows, np.clip(np.expm1(ts + reg), 0, None), self.status_)
        return pd.DataFrame({"ts_log": ts, "reg_log": reg, "pred": pred}, index=rows.index)

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.predict_components(rows)["pred"].to_numpy()


def rounds_by_cv(df: pd.DataFrame, use_ts: bool, params: dict, cutoffs=None,
                 ts_oos: np.ndarray | None = None, max_rounds: int = 3000) -> int:
    """Number of boosting rounds: mean early-stopping iteration (patience 100) over the CV folds."""
    iters = []
    for c in cutoffs or config.CV_CUTOFFS:
        m = LGBMForecaster(params, use_ts=use_ts)
        X, y = m.prepare(df, c, ts_oos)
        v = df[df["date"].between(c + pd.Timedelta(days=1), c + pd.Timedelta(days=config.HORIZON))]
        Xv, ts_v = m.design(v)
        yv = v["log_sales"].to_numpy(float) - ts_v
        ok = np.isfinite(yv)
        dtr = lgb.Dataset(X, y, categorical_feature=CATEGORICAL)
        b = lgb.train(m.params, dtr, max_rounds, valid_sets=[lgb.Dataset(Xv[ok], yv[ok], reference=dtr)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        iters.append(b.best_iteration)
    return int(np.mean(iters))
