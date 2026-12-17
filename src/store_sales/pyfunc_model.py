"""The MLflow pyfunc model that is registered and served: raw rows in, a 16-day forecast out.

I wanted the registered model to take what a user of this data actually has, rows in the format
of the Kaggle test.csv, and not a feature table that the caller would have to build the right way.
That puts the data preparation inside the model, so the deployed model carries three things:

  * the fitted model: the hybrid (time series coefficients at the cutoff + LightGBM booster + zero
    rules), or in notebook 08 the ensemble (hybrid + regression-only LightGBM + horizon-specific
    LightGBM + neural network, plus the MinT reconciliation matrix if it is used);
  * the raw history it needs for the features: the last HISTORY_DAYS days of train.csv and
    transactions.csv, plus oil.csv, holidays_events.csv and stores.csv (see save_context);
  * the package code (code_paths), so the forecast rows are prepared by the same data.build_table
    and features.add_features as the training table.

Shipping the code is what keeps serving consistent with training. If serving had its own copy of
the feature code, the two copies could drift apart, and the model would get features that differ
from the ones it was trained on, without any error. With code_paths there is only one copy, so the
preprocessing is identical to training. It is also why everything in data.py starts from raw
inputs. databricks/notebooks/02_train_register.py registers the model the same way on Databricks.

Input: rows in the format of test.csv: id, date, store_nbr, family, onpromotion, for dates in
(cutoff, cutoff + 16]. The signature logged with the model (notebooks 06 and 08) requires `id`;
the forecast itself does not use it. Output: the same rows with a `sales` forecast (date as a
datetime, store_nbr as int64, onpromotion as float).

The caller has to pass the complete batch, all 1,782 series x 16 days, as test.csv is. Several
promotion features sum over stores or families, and the zero rule looks for the first promotion
day inside the rows it receives, so a partial batch changes the forecasts without an error. The
model does not check this, so the README tells the caller to pass the full batch.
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

# The feature with the longest look-back sets this. fam_yoy_112 reads days 380-491 before a forecast
# day (the 112 days ending 16 days back, one year earlier). The stored history must cover all of
# them, or the rolling windows at its start would see only part of their days and give other values
# than in training. 540 = 491 + a margin.
HISTORY_DAYS = 540
# the test.csv columns the model reads (`id` is required by the signature but not read)
INPUT_COLUMNS = ["date", "store_nbr", "family", "onpromotion"]


def save_context(raw: dict[str, pd.DataFrame], cutoff: pd.Timestamp, out_dir: Path) -> dict[str, str]:
    """Write the raw history the deployed model needs as parquet files; return {name: path} for
    the MLflow artifacts.

    train and transactions are cut to the days from cutoff - HISTORY_DAYS to the cutoff, which is
    all the features read. oil keeps every price up to the cutoff: a later price would not be known
    at forecast time. Keeping the older prices also means data.fill_oil starts the short history
    from the last real price before it, without a back-fill. holidays_events and stores are kept
    whole. Holidays are published in advance, so the flags of the forecast days come from this
    file, and stores is static metadata.
    """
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
    """Serves any fitted model with `.cutoff` and `.predict(rows)`: the hybrid (notebook 06) and
    the ensemble of hybrid + regression + horizon-specific LightGBM + deep learning, optionally
    reconciled (notebook 08).

    The name says hybrid, like the registered model store-sales-hybrid, but the champion version
    behind both names is the ensemble (see the registry table in the README)."""

    def load_context(self, context):
        """Called by MLflow when the model is loaded: the fitted model, the stored history and the
        cutoff they belong to."""
        self.model = joblib.load(context.artifacts["model"])
        self.history = {name: pd.read_parquet(context.artifacts[name])
                        for name in ["train", "transactions", "oil", "holidays_events", "stores"]}
        self.cutoff = pd.Timestamp(self.model.cutoff)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        inp = model_input.copy()
        # A request (CSV or JSON) can bring dates as strings and numbers in other types. Cast them
        # to the types the table code expects; date and store_nbr are also the join keys with the
        # stored history.
        inp["date"] = pd.to_datetime(inp["date"])
        inp["store_nbr"] = inp["store_nbr"].astype("int64")
        inp["onpromotion"] = inp["onpromotion"].astype("float64")

        # Only the 16 days after the cutoff can be forecast. A later day would need sales after the
        # cutoff for its lag-16 features, and a day on or before the cutoff is already history. I
        # check only the dates; a partial batch passes (see the module docstring).
        first, last = inp["date"].min(), inp["date"].max()
        if first <= self.cutoff or last > self.cutoff + pd.Timedelta(days=config.HORIZON):
            raise ValueError(f"This model forecasts {self.cutoff.date() + pd.Timedelta(days=1)} to "
                             f"{(self.cutoff + pd.Timedelta(days=config.HORIZON)).date()}; "
                             f"got {first.date()} to {last.date()}.")

        # The stored history plus the request, with unknown sales, go through the same build_table
        # and add_features as the training data. The request plays the part of test.csv.
        raw = dict(self.history)
        raw["test"] = inp[INPUT_COLUMNS].assign(sales=np.nan)
        table = add_features(build_table(raw))

        # one feature row per request row, in the request's order, so the forecasts line up with it
        rows = inp[["date", "store_nbr", "family"]].merge(table, on=["date", "store_nbr", "family"], how="left")
        out = inp.copy()
        out["sales"] = self.model.predict(rows)
        return out
