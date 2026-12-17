"""Evaluation metrics.

RMSLE is my primary metric. The competition scores with it, but I would have picked it anyway for
data whose series span four to five orders of magnitude. It works on log1p(sales), so it measures
relative error: a family selling 10 units and one selling 10,000 count equally, and log1p(0) = 0
takes care of the zero days. The models train with squared error on the same log1p scale
(models.DEFAULT_LGB_PARAMS), so they optimise this metric directly. I did think about the usual
alternatives. RMSE would be dominated by GROCERY I and BEVERAGES, and MAPE divides by the actual
value, which is undefined on the ~30% of rows with zero sales.

I report WAPE next to it: sum|error| / sum(actual). It is volume-weighted and reads as "share of
total units mis-forecast", which is closer to what a planner cares about. I wanted it as a check
on RMSLE, which treats a tiny series as importantly as a big one, and in this project the two did
disagree where it mattered: the hybrid has a slightly better holdout RMSLE than LightGBM alone
but a worse WAPE (14.3% against 13.1%), because it over-forecasts volume in a few large families.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rmsle(y_true, y_pred) -> float:
    """Negative forecasts are clipped to 0 first; the actual values are used as they are."""
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def wape(y_true, y_pred) -> float:
    """One WAPE over all rows passed in, not a mean of per-series WAPEs."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.abs(y_true - y_pred).sum() / y_true.sum())


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {"rmsle": rmsle(y_true, y_pred), "mae": mae(y_true, y_pred), "wape": wape(y_true, y_pred)}


def by_group(df: pd.DataFrame, by, pred_col: str = "pred", true_col: str = "sales") -> pd.DataFrame:
    """RMSLE, MAE and WAPE per group (e.g. family, store type, horizon day), with the row count
    and the actual total, so a group's score can be read together with its size."""
    rows = []
    for key, g in df.groupby(by, observed=True):
        rows.append({**({by: key} if isinstance(by, str) else dict(zip(by, key))),
                     **evaluate(g[true_col], g[pred_col]), "n": len(g),
                     "actual_total": g[true_col].sum()})
    return pd.DataFrame(rows)
