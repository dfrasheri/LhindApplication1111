"""Forecasting models: the seasonal-naive baseline, the time series model, the regression model
and the hybrid that puts the last two together.

All of them have the same interface, so the notebooks can loop over them:
    model.fit(table, cutoff)     # uses only rows with date <= cutoff
    model.predict(rows)          # rows: feature table rows for dates in (cutoff, cutoff + 16]
and predict returns sales on the original scale, clipped at 0.

How the hybrid is built: FourierTrendModel (one small linear model per series, trend plus weekly
seasonality) gives every series its level and shape, and LightGBM is trained on its residuals,
that is, on everything the linear model cannot explain: promotions, holidays, paydays, store effects
and the interactions between them. I split the work like this because each part is weak where
the other is strong. The linear model follows one series closely but knows nothing about
promotions. LightGBM learns promotions across all 1,782 series at once, but its sales inputs are
lagged at least 16 days (features.py). The time series model is fitted on data up to the cutoff,
so its forecast also brings a summary of the most recent days into the hybrid.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .data import series_status, trainable_mask, zero_forecast_mask
from .features import CATEGORICAL, FEATURES, _wide

SERIES_KEYS = ["store_nbr", "family"]


def _apply_zero_rule(rows: pd.DataFrame, pred: np.ndarray, status: pd.DataFrame) -> np.ndarray:
    """Set the forecast to 0 where the zero-forecast rule says so (data.zero_forecast_mask).

    That covers series that never sold or are unknown, and inactive series (no sale in the last
    INACTIVE_DAYS days before the cutoff) up to their first forecast day with a scheduled
    promotion. Every model here except the baseline goes through this, horizon.py imports it, and
    deep.py calls the same mask through its own helper, so all members apply one rule."""
    pred = pred.copy()
    pred[zero_forecast_mask(rows, status)] = 0.0
    return pred


# ------------------------------------------------------------------------------------------------
# Baseline
# ------------------------------------------------------------------------------------------------
class SeasonalNaive:
    """Baseline: repeat the last observed week. Each forecast day gets the sales of the same
    weekday in the 7 days up to the cutoff, so days 8-16 repeat that week a second time. It is
    kept this simple on purpose, as the bar every other model has to clear."""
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
    """Per series: log1p(sales) = level + trend * t + weekly Fourier terms (+ optional yearly
    terms), fitted on the last `window_days` days before the cutoff (a rolling window).

    Why this model for 1,782 series. The textbook choice is one SARIMA, ETS or Prophet per series,
    which means 1,782 iterative fits that take minutes to hours and are fragile on short, sparse
    series. Here each series is a linear regression on one shared design matrix, so all 1,782
    fits take about a second, and the trend and the weekly shape are explicit and extrapolate
    smoothly over 16 days. As the fit is on log1p(sales), both are multiplicative in units. I also
    thought about one model per family, but that forces one weekly shape on very different stores,
    and about forecasting totals and splitting them by historical shares, which loses each series'
    own trend.

    Why a short window and no yearly terms by default. I compared windows on the three CV folds in
    notebook 03: 91 days with a trend scored 0.4116, 56 days 0.4142, 182 and 365 days 0.4255 and
    0.4259, and two years with yearly Fourier terms 0.4525. Sales levels shift (new stores, the
    earthquake, ramp-ups), and a linear trend over a long window extrapolates those shifts with the
    wrong slope. The trend itself only pays off on the short window: at 91 days the version without
    it scored 0.4287 against 0.4116 with it, while at 182 days the version without it was the
    better one (0.4202 against 0.4255). Over 16 days the yearly cycle is almost flat, so I left it
    to the regression model, which has lag_364, dayofyear, the holiday flags and ly_bump
    (features.py), the feature meant for the yearly one-off peaks this model cannot see.

    Short histories (a new store or a new family): a trend fitted on a few weeks of ramp-up
    extrapolates badly, so with fewer than `min_days_trend` valid days a series gets level +
    weekly terms only, and with fewer than `min_days_weekly` just a level.
    """
    window_days: int = 91
    weekly_order: int = 3          # 3 sin/cos pairs = full weekly shape (6 free parameters)
    yearly_order: int = 0
    use_trend: bool = True
    ridge: float = 1.0             # small L2 penalty, level excluded; keeps short fits stable
    min_days_trend: int = 60
    min_days_weekly: int = 14

    def _design(self, dates) -> np.ndarray:
        """Intercept, time in years since the window start, then the Fourier columns."""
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
        """Design columns used by each kind of fit: full, weekly (level + weekly) and level."""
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
        # One small ridge regression per series. The design matrix is shared; only the rows differ,
        # because trainable_mask drops closed days, days before the first sale and zero-rule
        # series. spark_pipeline.fit_ts_spark copies the kind choice and the solve below, so a
        # change here has to be made there too (notebook 09 checks that the two agree).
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
            penalty[0, 0] = 0.0                                  # level is not shrunk
            coef[j, cols] = np.linalg.solve(Xj.T @ Xj + penalty, Xj.T @ yj)
        self.coef_, self.kind_ = coef, np.array(kinds)
        return self

    def predict_log(self, rows: pd.DataFrame) -> np.ndarray:
        """Prediction on the log1p scale for each row; 0 (so 0 units) for a series it never saw."""
        idx = self.series_index_.get_indexer(pd.MultiIndex.from_frame(rows[SERIES_KEYS]))
        X = self._design(rows["date"])
        out = np.einsum("ij,ij->i", X, self.coef_[np.clip(idx, 0, None)])
        out[idx < 0] = 0.0
        return out


def oos_ts_predictions(df: pd.DataFrame, last_cutoff: pd.Timestamp, ts_params: dict | None = None,
                       first_date: pd.Timestamp = config.FIT_START) -> np.ndarray:
    """Out-of-sample time series forecasts for every row from `first_date` to last_cutoff + 16.

    I refit the time series model every 16 days (cutoffs last_cutoff, last_cutoff - 16, ...) and
    keep only what each fit predicts for the 16 days after its own cutoff. So every value is a real
    1- to 16-day-ahead forecast, made from data up to its block's cutoff, just like at forecast
    time. The hybrid uses these values as ts_pred on its training rows.

    I am explaining this at length because it is the detail that decides whether the hybrid helps
    or hurts. The obvious way is to fit the time series model once on the training window and give
    LightGBM its in-sample residuals. In-sample, though, the linear model's errors are much smaller
    and better behaved than the errors it makes when it extrapolates 16 days ahead, so LightGBM
    learns to correct errors it will never meet at forecast time. In notebook 03 that version was
    worse than LightGBM alone on every CV fold (mean 0.3881 against 0.3806), and the out-of-sample
    version reached 0.3792. One caveat about that test: to get in-sample residuals the model had to
    be fitted on the whole window, so that variant also had a long trend. Both things work against
    it, and the test does not separate them. The idea is the same as out-of-fold predictions in
    stacking.

    Leakage: a row in (c, c + 16] only uses data <= c. Any CV cutoff on the same 16-day grid
    (TRAIN_END - 16k, see config.CV_CUTOFFS) therefore sees nothing from after its cutoff, which
    is why tuning can compute this once at TRAIN_END and reuse it for all three folds.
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
    """The time series model on its own, as a row of the comparison tables."""
    name = "ts_fourier"

    def __init__(self, ts_params: dict | None = None):
        self.ts_params = ts_params or {}

    def fit(self, df: pd.DataFrame, cutoff: pd.Timestamp) -> "TimeSeriesForecaster":
        self.cutoff = cutoff
        self.status_ = series_status(df, cutoff)
        self.ts_ = FourierTrendModel(**self.ts_params).fit(df, cutoff, self.status_)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        # An inactive series is not a training target, so it has no fitted time series model: its
        # log forecast is 0 and expm1(0) = 0, also on the days where a promotion lifts the zero
        # rule. I accepted that for this comparison model, because without a promotion input it
        # could not forecast the promotion's effect anyway. In the hybrid the same series gets
        # ts_log = 0 too, and there LightGBM, which does see the promotion, carries the forecast.
        pred = np.clip(np.expm1(self.ts_.predict_log(rows)), 0, None)
        return _apply_zero_rule(rows, pred, self.status_)


# ------------------------------------------------------------------------------------------------
# Regression model and hybrid (LightGBM, one global model)
# ------------------------------------------------------------------------------------------------
# Starting values. Notebook 04 tuned three of them (num_leaves, min_data_in_leaf, feature_fraction)
# and the later notebooks pass the result in through `params` (artifacts/best_params.json: 511,
# 300, 0.8); the rest stay as they are here. Notebook 04 also showed that the model is not
# sensitive to these settings: all 54 trials of Grid Search and HyperOpt landed between 0.3792 and
# 0.3824. feature_fraction samples columns by position, which is why the order of
# features.FEATURES must not change.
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
    """One global LightGBM model across all series, on its own or as the second half of the hybrid.

    use_ts=False is "regression only": the target is log1p(sales).
    use_ts=True is the hybrid: LightGBM learns the residual log1p(sales) - ts_pred of the time
    series model and also gets ts_pred as a feature. The forecast is
    expm1(ts_pred + residual_pred), clipped at 0. On the training rows ts_pred is the
    out-of-sample forecast from oos_ts_predictions; on the forecast rows it comes from the time
    series model fitted at the cutoff.

    Why ts_pred is a feature as well as the base of the residual. In notebook 03 the hybrid
    without it trailed regression only (CV 0.3844 against 0.3806). As a feature, LightGBM can
    decide how much to trust the time series forecast, and with it the hybrid reached 0.3792.
    ts_pred as a feature alone, with log1p(sales) as the target, scored about the same (0.3793).
    The residual form stayed for reasons that have nothing to do with the score: it splits the
    work cleanly, and it is the hybrid design the brief describes.

    How much the hybrid adds is small, and I do not want to oversell it: its lead over regression
    only is 0.0014 on CV and 0.0012 on the holdout, while fold scores vary with a standard
    deviation of about 0.008. I read it as at least as good as regression alone.

    Why one global model: 1,782 series, many of them short or sparse, so a model per series would
    have a few hundred noisy rows. A global model shares what it learns about promotions,
    holidays and paydays across all of them, needs about a minute to train instead of 1,782 fits,
    and still learns series-specific behaviour through the store and family features and the
    series' own lags. The time series part of the hybrid is local, so the hybrid gets both.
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

    # --- split into pieces so tuning builds the training matrix once per fold, not per trial -----
    def prepare(self, df: pd.DataFrame, cutoff: pd.Timestamp, ts_oos: np.ndarray | None = None):
        """Fit the series status and, for the hybrid, the time series model; return X and y.

        ts_oos: optional precomputed oos_ts_predictions for a cutoff grid that contains `cutoff`
        (tuning computes it once for all folds). If it is not given, it is computed here. Rows
        without an out-of-sample forecast are left out of training.
        """
        self.cutoff = cutoff
        self.status_ = series_status(df, cutoff)
        mask = trainable_mask(df, self.status_, cutoff)
        if self.use_ts:
            if ts_oos is None:
                ts_oos = oos_ts_predictions(df, cutoff, self.ts_params)
            mask &= ~np.isnan(ts_oos)
            # For the forecast rows. This is the same fit that oos_ts_predictions makes for the
            # block after this cutoff, so training rows and forecast rows get ts_pred the same way.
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
        """ts part, regression part and final forecast, all on the log1p scale except `pred`.

        Notebook 05 uses this split to see which half of the hybrid an error comes from; that is
        how the hybrid's volume bias on the holdout was traced to the residual layer."""
        X, ts = self.design(rows)
        reg = self.booster_.predict(X)
        pred = _apply_zero_rule(rows, np.clip(np.expm1(ts + reg), 0, None), self.status_)
        return pd.DataFrame({"ts_log": ts, "reg_log": reg, "pred": pred}, index=rows.index)

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.predict_components(rows)["pred"].to_numpy()


def rounds_by_cv(df: pd.DataFrame, use_ts: bool, params: dict, cutoffs=None,
                 ts_oos: np.ndarray | None = None, max_rounds: int = config.MAX_BOOST_ROUNDS) -> int:
    """Number of boosting rounds: the mean early-stopping iteration over the CV folds (patience
    config.EARLY_STOPPING_ROUNDS).

    A final model is fitted right up to its cutoff, so there is no later window left to stop on.
    It gets a fixed number of rounds instead, the average of what the folds needed, the same way
    tuning (notebook 04) counts rounds for the hybrid."""
    iters = []
    for c in cutoffs or config.CV_CUTOFFS:
        m = LGBMForecaster(params, use_ts=use_ts)
        X, y = m.prepare(df, c, ts_oos)
        v = df[df["date"].between(c + pd.Timedelta(days=1), c + pd.Timedelta(days=config.HORIZON))]
        # Every series of the next 16 days, without the zero rule: this loss is only for counting
        # rounds and is not the fold's CV RMSLE.
        Xv, ts_v = m.design(v)
        yv = v["log_sales"].to_numpy(float) - ts_v
        ok = np.isfinite(yv)
        dtr = lgb.Dataset(X, y, categorical_feature=CATEGORICAL)
        b = lgb.train(m.params, dtr, max_rounds, valid_sets=[lgb.Dataset(Xv[ok], yv[ok], reference=dtr)],
                      callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
        iters.append(b.best_iteration)
    return int(np.mean(iters))
