"""Hierarchical forecast reconciliation with MinT (Wickramasuriya, Athanasopoulos & Hyndman, 2019).

Hierarchy (a grouped structure): total (1) -> store totals (54) and family totals (33) -> store x
family (1,782). Forecasts made independently at each level do not add up: the sum of the 1,782
bottom forecasts is not the total forecast. Reconciliation finds the coherent forecasts closest to
all the base forecasts:

    y_tilde = S G y_hat,     G = (S' W^-1 S)^-1 S' W^-1

S is the summing matrix (all series x bottom series), y_hat the base forecasts of every series and
W the covariance of the base forecast errors. Choices of W:
    * ols          W = I              (every series trusted equally)
    * wls_var      W = diag(error variances)   (a noisy series is adjusted more)
    * mint_shrink  W = lambda diag + (1 - lambda) full covariance, lambda chosen from the data
                   (Schafer & Strimmer shrinkage, as in the R `hts`/`fable` packages). Uses the
                   correlations between errors, e.g. a store that is over-forecast in every family.

Base forecasts used here: bottom level = the ensemble; upper levels = the deep learning model, which
was trained on the aggregates as well. Errors for W come from the previous 16-day backtest windows,
so W never uses data after the cutoff.

Reconciliation is linear, so it is done on the original scale (units), and negative values are
clipped to 0 afterwards. Series forced to zero by the inactivity rule stay at zero: they are removed
from the bottom level before reconciling (structural zeros).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .deep import SERIES_KEYS


def shrink_covariance(resid: np.ndarray) -> tuple[np.ndarray, float]:
    """Schafer-Strimmer shrinkage of the (uncentred) error covariance towards its diagonal.

    resid: n_obs x n_series. Returns (W, lambda). Port of `hts:::shrink.estim`.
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
    """G = (S' W^-1 S)^-1 S' W^-1  (bottom x all)."""
    Winv_S = np.linalg.solve(W, S)                      # W^-1 S
    return np.linalg.solve(S.T @ Winv_S, Winv_S.T)


class Reconciler:
    """Stores G for one cutoff and applies it to new base forecasts.

    method: 'ols', 'wls_var' or 'mint_shrink'. active: boolean mask of bottom series that are not
    structural zeros. resid: n_obs x n_all base forecast errors (all hierarchy series).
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
                W += 1e-6 * np.eye(len(W))
            else:
                raise ValueError(method)
        self.G = g_matrix(self.S.astype("float64"), W)

    def reconcile_matrix(self, base: np.ndarray) -> np.ndarray:
        """base: n_all x H base forecasts → n_all x H coherent forecasts (structural zeros kept at 0)."""
        bottom = np.zeros((self.S_full.shape[1], base.shape[1]))
        bottom[self.active] = np.clip(self.G @ base[self.keep_rows], 0, None)
        return self.S_full @ bottom

    def apply(self, rows: pd.DataFrame, bottom_pred: np.ndarray, deep_model) -> np.ndarray:
        """Reconcile bottom forecasts (aligned with rows) using the deep model's upper-level forecasts."""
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
        return rows[SERIES_KEYS + ["date"]].merge(out, on=SERIES_KEYS + ["date"], how="left")["p"].fillna(0).to_numpy()
