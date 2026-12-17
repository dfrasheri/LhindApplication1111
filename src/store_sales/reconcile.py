"""Hierarchical forecast reconciliation with MinT (Wickramasuriya, Athanasopoulos & Hyndman, 2019).
I tested it in notebook 08 and the final model does not use it; why is at the end.

The hierarchy is a grouped structure: the total (1), then the store totals (54) and the family
totals (33), then store x family (1,782), so 1,870 series in all. Forecasts made separately at
each level do not add up: the sum of the 1,782 bottom forecasts is not the total forecast.
Reconciliation finds the coherent forecasts that are closest to all the base forecasts:

    y_tilde = S G y_hat,     G = (S' W^-1 S)^-1 S' W^-1

S is the summing matrix (all series x bottom series), y_hat the base forecasts of every series and
W the covariance of the base forecast errors. The methods differ only in W:
    * ols          W = I                         every series is trusted equally
    * wls_var      W = diag(error variances)     a noisy series is adjusted more
    * mint_shrink  W = lambda diag + (1 - lambda) full covariance, lambda chosen from the data
                   (Schafer & Strimmer shrinkage, as in the R `hts`/`fable` packages). It uses
                   the correlations between errors, e.g. a store that is over-forecast in every
                   family.

Base forecasts: the bottom level is the ensemble, the upper levels come from the neural network,
which was trained on the aggregates as well (deep.py). The errors for W come from the earlier
16-day backtest windows (config.BACKTEST_CUTOFFS), so W never uses data after the cutoff.

Reconciliation is linear and the sums only hold in units, so it works on the original scale and
not on log1p like the models; negative values are clipped to 0 afterwards. Forecasts forced to
zero by the zero-forecast rule (data.zero_forecast_mask) stay at zero: series that are zero on all
16 days are taken out of the bottom level before reconciling (structural zeros), and the remaining
forced-zero days (an inactive series before its first promotion day) are set back to 0 after.

Why it is not in the final model. Notebook 08 picked the method by CV RMSLE at the bottom level,
and plain bottom-up (the ensemble's bottom forecasts, summed) won with 0.3744. OLS scored 0.98: it
spreads each discrepancy evenly and adds units to series that sell 2 a day. WLS was almost the
same as bottom-up at 0.3756, MinT with the shrunk covariance 0.390. The covariance comes from only
16 to 64 days of errors for 1,870 series, and a shrinkage intensity of about 0.64 to 0.72 shows how
weak that estimate is. On the holdout, the summed bottom forecasts also beat the network's own
store and total forecasts (total WAPE 4.8% against 6.6%), so for store or category planning the
bottom forecasts can simply be added up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import zero_forecast_mask
from .deep import SERIES_KEYS


def zero_days(series: pd.DataFrame, rows: pd.DataFrame, status: pd.DataFrame) -> np.ndarray:
    """n_bottom x 16 boolean, in hierarchy order: the days the zero-forecast rule forces to 0.

    rows: the forecast rows of all bottom series for the 16 days after the cutoff; status: the
    series_status at that cutoff. A series whose row is all True is a structural zero, so the
    Reconciler's `active` mask is the negation of `.all(axis=1)`. The mask comes from the same
    function every model uses, so the reconciled forecast keeps exactly the members' zeros."""
    bottom = series.loc[series["level"] == "bottom", SERIES_KEYS]
    dates = np.sort(rows["date"].unique())
    grid = (bottom.merge(pd.DataFrame({"date": dates}), how="cross")
                  .merge(rows[SERIES_KEYS + ["date", "onpromotion"]], on=SERIES_KEYS + ["date"], how="left"))
    return zero_forecast_mask(grid, status).reshape(len(bottom), len(dates))


def shrink_covariance(resid: np.ndarray) -> tuple[np.ndarray, float]:
    """Schafer-Strimmer shrinkage of the (uncentred) error covariance towards its diagonal.

    resid: n_obs x n_series. Returns (W, lambda). A port of `hts:::shrink.estim`, the estimator
    the R hts package uses for MinT. Shrinkage is not optional here: with a few weeks of errors
    (16 to 64 days in notebook 08) for up to 1,870 series, the sample covariance is singular and
    cannot be inverted on its own. Missing errors count as 0.
    """
    x = np.nan_to_num(resid.astype("float64"))
    n = x.shape[0]
    cov = x.T @ x / n
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    xs = x / sd
    corr = cov / np.outer(sd, sd)
    v = (1.0 / (n * (n - 1))) * ((xs ** 2).T @ (xs ** 2) - (xs.T @ xs) ** 2 / n)
    np.fill_diagonal(v, 0.0)
    d = corr ** 2
    np.fill_diagonal(d, 0.0)
    lam = float(np.clip(v.sum() / d.sum(), 0.0, 1.0))
    W = lam * np.diag(np.diag(cov)) + (1 - lam) * cov
    return W, lam


def g_matrix(S: np.ndarray, W: np.ndarray) -> np.ndarray:
    """G = (S' W^-1 S)^-1 S' W^-1  (bottom x all).

    Two linear solves instead of inverting W. The second one uses (W^-1 S)' as S' W^-1, which
    holds because W is symmetric."""
    Winv_S = np.linalg.solve(W, S)                      # W^-1 S
    return np.linalg.solve(S.T @ Winv_S, Winv_S.T)


class Reconciler:
    """Holds G for one cutoff and applies it to new base forecasts.

    method: 'ols', 'wls_var' or 'mint_shrink'. active: boolean mask of bottom series that are not
    structural zeros. resid: n_obs x n_all base forecast errors (all hierarchy series).

    The structural zeros are removed from S before G is computed. Their forecast is 0 on every
    day, so leaving them out changes no total, while keeping them would let the reconciliation
    hand them units (OLS in particular spreads discrepancies over every bottom series).
    """

    def __init__(self, S: np.ndarray, series: pd.DataFrame, method: str, resid: np.ndarray | None,
                 active: np.ndarray):
        n_b = S.shape[1]
        keep_rows = np.r_[active, np.ones(S.shape[0] - n_b, bool)]
        self.series, self.method, self.active = series, method, active
        self.S_full = S
        self.S = S[keep_rows][:, active]
        self.keep_rows = keep_rows
        self.lambda_ = None
        if method == "ols":
            W = np.eye(self.S.shape[0])
        else:
            r = resid[:, keep_rows]
            if method == "wls_var":
                W = np.diag(np.clip(np.nanmean(r ** 2, 0), 1e-6, None))
            elif method == "mint_shrink":
                W, self.lambda_ = shrink_covariance(r)
                # small jitter, so the solves in g_matrix never meet a singular W
                W += 1e-6 * np.eye(len(W))
            else:
                raise ValueError(method)
        self.G = g_matrix(self.S.astype("float64"), W)

    def reconcile_matrix(self, base: np.ndarray, zero: np.ndarray | None = None) -> np.ndarray:
        """Turn n_all x H base forecasts into n_all x H coherent ones (structural zeros stay at 0).

        zero: optional n_bottom x H mask of forced-zero days (zero_days), set back to 0 at the
        bottom. The upper levels are summed from the bottom at the end, so the result stays
        coherent after the clipping and the zeroing, even though it is then no longer the exact
        MinT solution."""
        bottom = np.zeros((self.S_full.shape[1], base.shape[1]))
        bottom[self.active] = np.clip(self.G @ base[self.keep_rows], 0, None)
        if zero is not None:
            bottom[zero] = 0.0
        return self.S_full @ bottom

    def apply(self, rows: pd.DataFrame, bottom_pred: np.ndarray, deep_model) -> np.ndarray:
        """Reconcile bottom forecasts aligned with rows; the upper levels come from the network.

        The network's own bottom forecasts are replaced by bottom_pred (the ensemble); only its
        store, family and total forecasts are used. predict_hierarchy needs the full batch of
        1,782 series x 16 days, like the rest of the ensemble."""
        hier = deep_model.predict_hierarchy(rows)
        dates = np.sort(hier["date"].unique())
        base = hier["pred"].to_numpy().reshape(len(self.series), len(dates))
        b = rows[SERIES_KEYS + ["date"]].assign(p=bottom_pred)
        bw = (self.series.loc[self.series["level"] == "bottom", SERIES_KEYS]
              .merge(pd.DataFrame({"date": dates}), how="cross")
              .merge(b, on=SERIES_KEYS + ["date"], how="left")["p"].fillna(0).to_numpy())
        n_b = self.S_full.shape[1]
        base[:n_b] = bw.reshape(n_b, len(dates))
        rec = self.reconcile_matrix(base)[:n_b].ravel()
        out = (self.series.loc[self.series["level"] == "bottom", SERIES_KEYS]
               .merge(pd.DataFrame({"date": dates}), how="cross").assign(p=rec))
        pred = rows[SERIES_KEYS + ["date"]].merge(out, on=SERIES_KEYS + ["date"], how="left")["p"].fillna(0).to_numpy()
        pred[zero_forecast_mask(rows, deep_model.status_)] = 0.0        # forced-zero days stay 0
        return pred
