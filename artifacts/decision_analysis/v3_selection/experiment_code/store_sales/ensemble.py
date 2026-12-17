"""Ensemble of the hybrid, the regression-only LightGBM and the deep learning model.

Combination: a weighted average on the log1p scale,
    log1p(forecast) = sum_m w_m * log1p(forecast_m),   w_m >= 0, sum w_m = 1.
On the log scale because RMSLE is an RMSE on log1p: averaging there is what reduces the metric
(a geometric mean of the forecasts, which is also less pulled by one model's big overshoot).

The weights are chosen on the time series CV folds (out-of-sample forecasts of each model), never
on the holdout. With 3 models there are only 2 free weights, so 3 x 16 days x 1,782 series of
validation data is plenty and the risk of over-fitting the weights is small.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import metrics


def combine(preds: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    log = sum(w * np.log1p(np.clip(preds[m], 0, None)) for m, w in weights.items() if w > 0)
    return np.clip(np.expm1(log), 0, None)


def simplex_grid(names: list[str], step: float = 0.05):
    """All weight vectors on a grid with the given step that sum to 1."""
    k = int(round(1 / step))
    for combo in itertools.product(range(k + 1), repeat=len(names) - 1):
        if sum(combo) <= k:
            yield dict(zip(names, [c / k for c in combo] + [(k - sum(combo)) / k]))


def fit_weights(cv: pd.DataFrame, names: list[str], step: float = 0.05,
                fold_col: str = "cutoff", true_col: str = "sales") -> tuple[dict, pd.DataFrame]:
    """Grid search of the weights that minimise the mean RMSLE over the CV folds.

    cv: one row per (fold, series, day) with the actual sales and one column per model.
    Returns the best weights and the full table of evaluated weight vectors.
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
    """Fitted members + weights, with the same interface as the single models (for MLflow)."""
    name = "ensemble"

    def __init__(self, members: dict, weights: dict[str, float], reconciler=None):
        self.members, self.weights, self.reconciler = members, weights, reconciler
        cutoffs = {pd.Timestamp(m.cutoff) for m in members.values()}
        assert len(cutoffs) == 1, f"members fitted at different cutoffs: {cutoffs}"
        self.cutoff = cutoffs.pop()

    def predict_members(self, rows: pd.DataFrame) -> dict[str, np.ndarray]:
        return {name: m.predict(rows) for name, m in self.members.items() if self.weights.get(name, 0) > 0}

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        pred = combine(self.predict_members(rows), self.weights)
        if self.reconciler is not None:
            pred = self.reconciler.apply(rows, pred, self.members["deep"])
        return pred


def score_table(df: pd.DataFrame, models: list[str], true_col: str = "sales") -> pd.DataFrame:
    return pd.DataFrame({m: metrics.evaluate(df[true_col], df[m]) for m in models}).T
