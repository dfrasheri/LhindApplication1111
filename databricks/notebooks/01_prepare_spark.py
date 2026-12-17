# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Prepare the modelling table with Spark (Databricks job task)
# MAGIC
# MAGIC 1. Read the six raw Kaggle CSVs from a Unity Catalog volume.
# MAGIC 2. Build the store × family × date table with all model features using `store_sales.spark_pipeline`
# MAGIC    (the same code that notebook 09 checks against pandas locally) and write it as the Delta table
# MAGIC    `<catalog>.<schema>.model_table`.
# MAGIC 3. Fit the 1,782 per-series time series models in parallel with `groupBy().applyInPandas`
# MAGIC    (the "many models" pattern) at the latest labelled date and write their 16-day forecasts to
# MAGIC    `<catalog>.<schema>.ts_forecasts`.

# COMMAND ----------

# MAGIC %pip install "pandas>=2.2" "lightgbm>=4.5"

# COMMAND ----------

import os
import shutil
import sys

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "store_sales")
dbutils.widgets.text("raw_path", "/Volumes/workspace/store_sales/raw")
catalog, schema, raw_path = (dbutils.widgets.get(k) for k in ["catalog", "schema", "raw_path"])

# the bundle syncs ../src next to this folder: import it on the driver ...
src = os.path.abspath(os.path.join(os.getcwd(), "..", "..", "src"))
sys.path.insert(0, src)
# ... and ship it to the workers for the pandas UDF of step 3
pkg_zip = shutil.make_archive("/tmp/store_sales_pkg", "zip", src, "store_sales")
try:
    spark.sparkContext.addPyFile(pkg_zip)            # classic cluster
    print("shipped with addPyFile")
except Exception:
    spark.addArtifacts(pkg_zip, pyfile=True)         # serverless (Spark Connect has no sparkContext)
    print("shipped with addArtifacts")

import pandas as pd
from pyspark.sql import functions as F

from store_sales.spark_pipeline import add_features_spark, build_table_spark, fit_ts_spark, read_raw

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")

# COMMAND ----------

raw = read_raw(spark, raw_path)
table = add_features_spark(build_table_spark(raw))
(table.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
      .partitionBy("split").saveAsTable(f"{catalog}.{schema}.model_table"))
display(spark.sql(f"SELECT split, count(*) AS rows, min(date) AS first, max(date) AS last "
                  f"FROM {catalog}.{schema}.model_table GROUP BY split"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Many models: one time series fit per series, in parallel

# COMMAND ----------

model_table = spark.table(f"{catalog}.{schema}.model_table")
cutoff = pd.Timestamp(model_table.filter(F.col("sales").isNotNull()).agg(F.max("date")).first()[0])
ts = fit_ts_spark(model_table, cutoff).withColumn("ts_forecast", F.greatest(F.expm1("ts_log"), F.lit(0.0)))
(ts.withColumn("cutoff", F.lit(cutoff.date()))
   .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
   .saveAsTable(f"{catalog}.{schema}.ts_forecasts"))
display(spark.sql(f"SELECT kind, count(DISTINCT store_nbr, family) AS series, count(*) AS rows "
                  f"FROM {catalog}.{schema}.ts_forecasts GROUP BY kind ORDER BY series DESC"))
