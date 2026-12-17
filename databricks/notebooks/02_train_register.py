# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Train, register in Unity Catalog and forecast (Databricks job task)
# MAGIC
# MAGIC 1. Load the Delta table written by task 01 into pandas (3 M rows fit easily on the driver).
# MAGIC 2. Refit the four ensemble members (hybrid, regression-only LightGBM, horizon-specific LightGBM, 5-seed neural network) at the latest
# MAGIC    labelled date, with the settings chosen locally: `artifacts/best_params.json` (tuning, notebook 04)
# MAGIC    and `artifacts/ensemble/weights.json` (ensemble weights, notebook 08).
# MAGIC 3. Log the pyfunc model (raw rows in, forecast out) to MLflow and register it in **Unity Catalog** as
# MAGIC    `<catalog>.<schema>.store_sales_forecaster` with the alias `champion`.
# MAGIC 4. Load it back from the registry, forecast the next 16 days and write them to a Delta table.
# MAGIC
# MAGIC MinT reconciliation needs the errors of earlier forecast windows; in production these would come
# MAGIC from the forecast table this job appends to every week. This job deploys the ensemble without it.

# COMMAND ----------

# MAGIC %pip install "pandas>=2.2" "lightgbm>=4.5" "mlflow>=3.1" torch --extra-index-url https://download.pytorch.org/whl/cpu

# COMMAND ----------

import json
import os
import sys
from pathlib import Path

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "store_sales")
dbutils.widgets.text("raw_path", "/Volumes/workspace/store_sales/raw")
dbutils.widgets.text("deep_seeds", "42,43,44,45,46")
catalog, schema, raw_path = (dbutils.widgets.get(k) for k in ["catalog", "schema", "raw_path"])
seeds = tuple(int(x) for x in dbutils.widgets.get("deep_seeds").split(","))

root = Path(os.getcwd()).parents[1]                  # synced project root
sys.path.insert(0, str(root / "src"))

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

from store_sales import config, data, models
from store_sales.deep import SeedEnsemble
from store_sales.horizon import HorizonLGBMForecaster
from store_sales.ensemble import EnsembleForecaster
from store_sales.pyfunc_model import HybridForecaster, INPUT_COLUMNS, save_context

best = json.loads((root / "artifacts" / "best_params.json").read_text())
ens_cfg = json.loads((root / "artifacts" / "ensemble" / "weights.json").read_text())
hz_rounds = {int(k): v for k, v in ens_cfg["horizon_rounds"].items()}   # JSON keys are strings; the model looks up int lags
print(best, ens_cfg)

# COMMAND ----------

import torch
from pyspark.sql import functions as F

from store_sales.features import CATEGORICAL, FEATURES

# Spark computes in double precision; the local pandas table stores the features as float32. Casting
# before toPandas gives the models the same input types and halves the driver memory for the table.
sdf = spark.table(f"{catalog}.{schema}.model_table")
to_float = (set(FEATURES) - set(CATEGORICAL)) | {"log_sales"}
missing = [c for c in FEATURES if c not in sdf.columns]
assert not missing, f"model_table lacks features {missing}: rerun the prepare task with the current package"
table = sdf.select(*[F.col(c).cast("float").alias(c) if c in to_float else F.col(c) for c in sdf.columns]).toPandas()
table["date"] = pd.to_datetime(table["date"])
table = table.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
cutoff = table.loc[table["sales"].notna(), "date"].max()
# serverless compute has no GPU: the network trains on the CPU (device "auto" picks CUDA only if present)
print("rows", len(table), "| features", len(FEATURES), "| cutoff", cutoff.date(),
      "| network device", "cuda" if torch.cuda.is_available() else "cpu")

members = {
    "hybrid": models.LGBMForecaster(best["params"], best["num_boost_round"], use_ts=True).fit(table, cutoff),
    "regression": models.LGBMForecaster(best["params"], ens_cfg["regression_rounds"], use_ts=False).fit(table, cutoff),
    "deep": SeedEnsemble(seeds=seeds).fit(table, cutoff),
}
# days 1-12 from the lag-L group models, days 13-16 from the regression model above (shared, not refitted)
members["by_horizon"] = HorizonLGBMForecaster(best["params"], hz_rounds, ens_cfg["regression_rounds"],
                                              verbose=False).fit(table, cutoff, base=members["regression"])
model = EnsembleForecaster(members, ens_cfg["weights"])

# COMMAND ----------

import joblib

mlflow.set_registry_uri("databricks-uc")
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/store-sales-forecast")
name = f"{catalog}.{schema}.store_sales_forecaster"

raw = data.load_raw(Path(raw_path))
work = Path("/tmp/store_sales_deploy")
work.mkdir(parents=True, exist_ok=True)
joblib.dump(model, work / "model.joblib")
artifacts = {"model": str(work / "model.joblib"), **save_context(raw, cutoff, work / "context")}
next_rows = raw["test"][["id"] + INPUT_COLUMNS]
example = next_rows.head(5)

with mlflow.start_run(run_name=f"ensemble-{cutoff:%Y%m%d}"):
    mlflow.log_params({"cutoff": str(cutoff.date()), **{f"weight_{k}": v for k, v in ens_cfg["weights"].items()},
                       "deep_seeds": str(list(seeds)), "deep_best_epoch_per_seed": str(members["deep"].best_epoch_),
                       "horizon_rounds": str(hz_rounds)})
    info = mlflow.pyfunc.log_model(name="model", python_model=HybridForecaster(), artifacts=artifacts,
                                   code_paths=[str(root / "src" / "store_sales")],
                                   signature=infer_signature(example, example.assign(sales=0.0)),
                                   input_example=example, registered_model_name=name)
client = mlflow.MlflowClient()
client.set_registered_model_alias(name, "champion", info.registered_model_version)

# COMMAND ----------

champion = mlflow.pyfunc.load_model(f"models:/{name}@champion")
fc = champion.predict(next_rows)
(spark.createDataFrame(fc.assign(model_version=str(info.registered_model_version), cutoff=str(cutoff.date())))
      .write.format("delta").mode("append").saveAsTable(f"{catalog}.{schema}.forecasts"))
display(fc.groupby("date", as_index=False)["sales"].sum())
