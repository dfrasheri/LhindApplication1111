"""Evaluation metrics.

RMSLE (primary, the competition metric) works on log1p(sales): it measures *relative* error, so a
family selling 10 units and one selling 10,000 count equally, and log1p(0) = 0 handles zero sales.
RMSE would be dominated by GROCERY I and BEVERAGES. MAPE divides by the actual value and is
undefined on the ~30% of rows with zero sales.

WAPE (second metric) = sum|error| / sum(actual). It is volume-weighted and reads as "share of total
units mis-forecast", which is what a planner cares about, so it complements RMSLE, which
treats a tiny series as importantly as a big one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rmsle(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def wape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.abs(y_true - y_pred).sum() / y_true.sum())


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {"rmsle": rmsle(y_true, y_pred), "mae": mae(y_true, y_pred), "wape": wape(y_true, y_pred)}


def by_group(df: pd.DataFrame, by, pred_col: str = "pred", true_col: str = "sales") -> pd.DataFrame:
    """RMSLE, MAE and WAPE per group (e.g. family, store type, horizon day)."""
    rows = []
    for key, g in df.groupby(by, observed=True):
        rows.append({**({by: key} if isinstance(by, str) else dict(zip(by, key))),
                     **evaluate(g[true_col], g[pred_col]), "n": len(g),
                     "actual_total": g[true_col].sum()})
    return pd.DataFrame(rows)
