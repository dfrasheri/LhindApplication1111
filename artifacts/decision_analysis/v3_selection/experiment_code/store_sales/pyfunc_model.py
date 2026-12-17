"""MLflow pyfunc wrapper: a registered model that forecasts 16 days from *raw* input rows.

The deployed model carries
  * the fitted model: the hybrid (time series coefficients at the cutoff + LightGBM booster + zero
    rules), or in notebook 08 the ensemble (hybrid + regression-only LightGBM + neural network,
    plus the MinT reconciliation matrix if it is used),
  * the raw history it needs for features: the last HISTORY_DAYS days of train.csv and
    transactions.csv, plus oil.csv, holidays_events.csv and stores.csv,
  * the package code (code_paths), so preprocessing is identical to training.

Input: rows in the format of the Kaggle test.csv: date, store_nbr, family, onpromotion (id optional),
for dates in (cutoff, cutoff + 16]. Output: the same rows with a `sales` forecast.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from . import config
from .data import build_table
from .features import add_features

HISTORY_DAYS = 450   # longest look-back: ly_bump reads days 380-407 before a forecast day (+ margin)
INPUT_COLUMNS = ["date", "store_nbr", "family", "onpromotion"]


def save_context(raw: dict[str, pd.DataFrame], cutoff: pd.Timestamp, out_dir: Path) -> dict[str, str]:
    """Write the raw history the deployed model needs. Returns MLflow artifact paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = cutoff - pd.Timedelta(days=HISTORY_DAYS)
    tables = {
        "train": raw["train"][raw["train"]["date"].between(start, cutoff)],
        "transactions": raw["transactions"][raw["transactions"]["date"].between(start, cutoff)],
        "oil": raw["oil"][raw["oil"]["date"] <= cutoff],
        "holidays_events": raw["holidays_events"],
        "stores": raw["stores"],
    }
    paths = {}
    for name, t in tables.items():
        p = out_dir / f"{name}.parquet"
        t.to_parquet(p, index=False)
        paths[name] = str(p)
    return paths


class HybridForecaster(mlflow.pyfunc.PythonModel):
    """Works for any fitted model with `.cutoff` and `.predict(rows)`: the hybrid (notebook 06) and
    the ensemble of hybrid + regression + deep learning, optionally reconciled (notebook 08)."""

    def load_context(self, context):
        self.model = joblib.load(context.artifacts["model"])
        self.history = {name: pd.read_parquet(context.artifacts[name])
                        for name in ["train", "transactions", "oil", "holidays_events", "stores"]}
        self.cutoff = pd.Timestamp(self.model.cutoff)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        inp = model_input.copy()
        inp["date"] = pd.to_datetime(inp["date"])
        inp["store_nbr"] = inp["store_nbr"].astype("int64")
        inp["onpromotion"] = inp["onpromotion"].astype("float64")

        first, last = inp["date"].min(), inp["date"].max()
        if first <= self.cutoff or last > self.cutoff + pd.Timedelta(days=config.HORIZON):
            raise ValueError(f"This model forecasts {self.cutoff.date() + pd.Timedelta(days=1)} to "
                             f"{(self.cutoff + pd.Timedelta(days=config.HORIZON)).date()}; "
                             f"got {first.date()} to {last.date()}.")

        raw = dict(self.history)
        raw["test"] = inp[INPUT_COLUMNS].assign(sales=np.nan)
        table = add_features(build_table(raw))

        rows = inp[["date", "store_nbr", "family"]].merge(table, on=["date", "store_nbr", "family"], how="left")
        out = inp.copy()
        out["sales"] = self.model.predict(rows)
        return out
