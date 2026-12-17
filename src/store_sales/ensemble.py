"""Ensemble of the forecasting models: a weighted average on the log1p scale.

    log1p(forecast) = sum_m w_m * log1p(forecast_m),   w_m >= 0, sum w_m = 1.

The members are the hybrid, regression-only LightGBM, the horizon-specific LightGBM (horizon.py)
and the neural network (deep.py).

Why the log scale: RMSLE is an RMSE on log1p, so that is where averaging reduces the metric. In
units it comes out as a geometric mean of the forecasts (strictly, of 1 + forecast), which is also
pulled less by one member's big overshoot. The weights are kept at zero or above and sum to 1, so
the result always lies between the lowest and the highest member forecast.

The weights are chosen on the time series CV folds, from each model's out-of-sample forecasts,
never on the holdout. With 4 members there are only 3 free weights, so 3 folds x 16 days x 1,782
series of validation data is plenty, and the risk of over-fitting the weights is small. In
notebook 08 the 8 best weight vectors score the same to four decimals, and equal weights are
only 0.0002 behind, so I do not read much into the exact values.

The result (notebook 08): horizon-specific 0.35, hybrid 0.30, network 0.30, regression 0.05,
CV 0.3744, better than every member on every fold. Two of these weights need a word. The network
is the weakest member on its own (CV 0.3823) and still gets 0.30, because its log errors
correlate about 0.95 with each LightGBM model, against 0.97-0.98 among the LightGBM models, and
an average gains most from a member that is wrong in different places. Regression only gets 0.05
because the horizon-specific model contains it (days 13-16) and is better on days 1-12.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import metrics


def combine(preds: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Weighted average of the member forecasts on the log1p scale, back in units, clipped at 0.

    The zero-forecast rule is not applied again here. Every member already applies
    data.zero_forecast_mask at the same cutoff, so a forced zero is log1p(0) = 0 in all of them and
    stays 0 after the average."""
    log = sum(w * np.log1p(np.clip(preds[m], 0, None)) for m, w in weights.items() if w > 0)
    return np.clip(np.expm1(log), 0, None)


def simplex_grid(names: list[str], step: float = 0.05):
    """All weight vectors on the grid that sum to 1; the last name gets what is left."""
    k = int(round(1 / step))
    for combo in itertools.product(range(k + 1), repeat=len(names) - 1):
        if sum(combo) <= k:
            yield dict(zip(names, [c / k for c in combo] + [(k - sum(combo)) / k]))


def fit_weights(cv: pd.DataFrame, names: list[str], step: float = 0.05,
                fold_col: str = "cutoff", true_col: str = "sales") -> tuple[dict, pd.DataFrame]:
    """Grid search of the weights that minimise the mean RMSLE over the CV folds.

    cv: one row per (fold, series, day) with the actual sales and one column per model.
    Returns the best weights and the full table of evaluated weight vectors, best first.

    A plain grid instead of an optimiser: with so few weights it is cheap, and the full table
    shows how flat the top is (notebook 08 prints the 8 best rows), which tells me more than one
    optimal point would. The score is the mean of the per-fold RMSLEs, the same way the single
    models' CV scores are reported, so the numbers compare directly.
    """
    folds = [g for _, g in cv.groupby(fold_col)]
    logs = [{m: np.log1p(np.clip(g[m].to_numpy(float), 0, None)) for m in names} for g in folds]
    ys = [np.log1p(g[true_col].to_numpy(float)) for g in folds]
    rows = []
    for w in simplex_grid(names, step):
        scores = [float(np.sqrt(np.mean((sum(w[m] * l[m] for m in names) - y) ** 2)))
                  for l, y in zip(logs, ys)]
        rows.append({**w, "cv_rmsle": float(np.mean(scores)), **{f"fold_{i + 1}": s for i, s in enumerate(scores)}})
    res = pd.DataFrame(rows).sort_values("cv_rmsle").reset_index(drop=True)
    best = {m: float(res.loc[0, m]) for m in names}
    return best, res


class EnsembleForecaster:
    """Fitted members + weights, with the same interface as the single models, so the MLflow
    pyfunc (pyfunc_model.HybridForecaster) wraps it like any other model.

    All members must be fitted at the same cutoff, and the constructor checks it: they have to
    forecast the same 16 days, and combine() relies on their zero rules matching. The optional
    reconciler (reconcile.Reconciler) takes its upper-level forecasts from the member named
    "deep". Notebook 08 compared reconciliation with plain bottom-up on CV and kept bottom-up, so
    the registered ensemble has no reconciler."""
    name = "ensemble"

    def __init__(self, members: dict, weights: dict[str, float], reconciler=None):
        self.members, self.weights, self.reconciler = members, weights, reconciler
        cutoffs = {pd.Timestamp(m.cutoff) for m in members.values()}
        assert len(cutoffs) == 1, f"members fitted at different cutoffs: {cutoffs}"
        self.cutoff = cutoffs.pop()

    def predict_members(self, rows: pd.DataFrame) -> dict[str, np.ndarray]:
        """Forecasts of the members with a weight above 0; a member at 0 is not even run."""
        return {name: m.predict(rows) for name, m in self.members.items() if self.weights.get(name, 0) > 0}

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        pred = combine(self.predict_members(rows), self.weights)
        if self.reconciler is not None:
            pred = self.reconciler.apply(rows, pred, self.members["deep"])
        return pred


def score_table(df: pd.DataFrame, models: list[str], true_col: str = "sales") -> pd.DataFrame:
    """RMSLE, MAE and WAPE of each model column against the actual sales, one row per model."""
    return pd.DataFrame({m: metrics.evaluate(df[true_col], df[m]) for m in models}).T
