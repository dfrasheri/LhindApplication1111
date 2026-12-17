"""PySpark version of the data preparation, features and per-series time series fits (Bonus 1).

The pandas pipeline (data.py, features.py) is fine for 3 million rows on a laptop. The full Favorita
history at item level is ~125 million rows, and a production job would run on a cluster
(Databricks). This module reproduces the same table with the Spark DataFrame API, so the same logic
scales out:

    * build_table_spark   = data.build_table      (calendar grid, joins, holidays, oil, closed days)
    * add_features_spark  = features.add_features (lags and rolling windows via window functions)
    * fit_ts_spark        = models.FourierTrendModel, one fit per series in parallel with
                            groupBy(...).applyInPandas (the "many models" pattern)

Notebook 09 checks that every column equals the pandas result.

Window functions need a complete calendar per series (the grid), exactly like the pandas version:
then "n rows back" means "n days back", and `rowsBetween(-(16 + w - 1), -16)` is the w-day mean
that ends 16 days before the row.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import HOLIDAY_FLAGS
from .features import FEATURES, ROLL_WINDOWS, SALES_LAGS

H = config.HORIZON


# ------------------------------------------------------------------------------------------------
# Session
# ------------------------------------------------------------------------------------------------
def get_spark(app: str = "store-sales", driver_memory: str = "12g", shuffle_partitions: int = 64):
    """Reuse the active session (Databricks) or start a local one using all cores."""
    from pyspark.sql import SparkSession

    active = SparkSession.getActiveSession()
    if active is not None:
        return active
    java_ok = lambda home: bool(home) and (Path(home) / "bin" / ("java.exe" if os.name == "nt" else "java")).exists()
    if not java_ok(os.environ.get("JAVA_HOME")):            # unset or stale → portable JDK in ~/.jdks (local runs)
        jdks = sorted(glob.glob(str(Path.home() / ".jdks" / "jdk-17*"))) + sorted(glob.glob(str(Path.home() / ".jdks" / "jdk-21*")))
        if jdks:
            os.environ["JAVA_HOME"] = jdks[-1]
    # local Python workers inherit this environment: put the package on their path (on a cluster,
    # ship it with spark.sparkContext.addPyFile instead, as the Databricks notebooks do)
    src = str(config.ROOT / "src")
    if src not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    return (SparkSession.builder.master("local[*]").appName(app)
            .config("spark.driver.memory", driver_memory)
            .config("spark.driver.maxResultSize", "6g")
            .config("spark.sql.shuffle.partitions", shuffle_partitions)
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


def read_raw(spark, data_dir: str | Path):
    """Read the six Kaggle CSVs as Spark DataFrames with explicit types."""
    from pyspark.sql import functions as F

    d = str(data_dir).rstrip("/")
    read = lambda name: spark.read.csv(f"{d}/{name}.csv", header=True, inferSchema=True)
    raw = {n: read(n) for n in ["train", "test", "stores", "oil", "holidays_events", "transactions"]}
    for n in ["train", "test", "oil", "holidays_events", "transactions"]:
        raw[n] = raw[n].withColumn("date", F.to_date("date"))
    raw["test"] = raw["test"].withColumn("sales", F.lit(None).cast("double"))
    raw["holidays_events"] = raw["holidays_events"].withColumn(
        "transferred", F.col("transferred").cast("string").isin("True", "true"))
    return raw


# ------------------------------------------------------------------------------------------------
# Table
# ------------------------------------------------------------------------------------------------
def holiday_features_spark(holidays, stores):
    """Same rules as data.holiday_features: one row per (date, store) with the 7 flags."""
    from pyspark.sql import functions as F

    h = (holidays.filter(~F.col("transferred"))
         .filter(~F.lower("description").contains("terremoto")))
    kind = (F.when(F.col("type").isin("Holiday", "Transfer"), F.concat(F.lit("hol_"), F.lower("locale")))
            .when(F.col("type") == "Bridge", "hol_bridge").when(F.col("type") == "Additional", "hol_additional")
            .when(F.col("type") == "Event", "event").when(F.col("type") == "Work Day", "workday"))
    h = h.withColumn("flag", kind)
    st = stores.select("store_nbr", "city", "state")
    nat = h.filter(F.col("locale") == "National").crossJoin(st)
    reg = h.filter(F.col("locale") == "Regional").join(st, h["locale_name"] == st["state"])
    loc = h.filter(F.col("locale") == "Local").join(st, h["locale_name"] == st["city"])
    applied = (nat.select("date", "store_nbr", "flag").unionByName(reg.select("date", "store_nbr", "flag"))
               .unionByName(loc.select("date", "store_nbr", "flag")).distinct())
    return (applied.groupBy("date", "store_nbr").pivot("flag", HOLIDAY_FLAGS).agg(F.max(F.lit(1)))
            .fillna(0, subset=HOLIDAY_FLAGS))


def build_table_spark(raw):
    """Spark equivalent of data.build_table (same columns that the features and models use)."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    data = raw["train"].unionByName(raw["test"].select(*raw["train"].columns))
    rng = data.agg(F.min("date").alias("lo"), F.max("date").alias("hi"))
    dates = rng.select(F.explode(F.sequence("lo", "hi", F.expr("interval 1 day"))).alias("date"))
    stores = raw["stores"].select("store_nbr").distinct()
    fams = data.select("family").distinct()
    grid = stores.crossJoin(fams).crossJoin(dates)

    df = grid.join(data, ["store_nbr", "family", "date"], "left")
    df = df.withColumn("onpromotion", F.coalesce(F.col("onpromotion").cast("double"), F.lit(0.0)))

    known = data.select("date").distinct().withColumn("known", F.lit(1))
    df = df.join(known, "date", "left").withColumn("closed_day", F.when(F.col("known").isNull(), 1).otherwise(0)).drop("known")
    last_known = data.filter(F.col("sales").isNotNull()).agg(F.max("date")).first()[0]
    df = df.withColumn("split", F.when(F.col("date") <= F.lit(config.TRAIN_END.date()), "train")
                       .when(F.col("date") <= F.lit(config.HOLDOUT_END.date()), "holdout")
                       .when(F.col("date") > F.lit(last_known), "future").otherwise("train_extra"))

    df = df.join(raw["stores"], "store_nbr", "left")

    # oil: forward-fill on the daily calendar (past values only), then back-fill the first day
    w_past = Window.orderBy("date").rowsBetween(Window.unboundedPreceding, 0)
    w_next = Window.orderBy("date").rowsBetween(0, Window.unboundedFollowing)
    oil = (dates.join(raw["oil"], "date", "left")
           .withColumn("oil", F.last("dcoilwtico", ignorenulls=True).over(w_past))
           .withColumn("oil", F.coalesce("oil", F.first("dcoilwtico", ignorenulls=True).over(w_next)))
           .select("date", "oil"))
    df = df.join(F.broadcast(oil), "date", "left")
    df = df.join(raw["transactions"], ["date", "store_nbr"], "left")
    df = df.join(holiday_features_spark(raw["holidays_events"], raw["stores"]), ["date", "store_nbr"], "left")
    df = df.fillna(0, subset=HOLIDAY_FLAGS)
    df = df.withColumn("quake_period", F.col("date").between(F.lit(config.QUAKE_START.date()),
                                                             F.lit(config.QUAKE_END.date())).cast("int"))

    store_day = Window.partitionBy("store_nbr", "date")
    df = df.withColumn("store_closed", ((F.sum("sales").over(store_day) == 0) & F.col("sales").isNotNull()).cast("int"))
    df = df.withColumn("log_sales", F.when((F.col("store_closed") == 1) | (F.col("closed_day") == 1), None)
                       .otherwise(F.log1p("sales")))
    return df


# ------------------------------------------------------------------------------------------------
# Features
# ------------------------------------------------------------------------------------------------
def add_features_spark(df):
    """Spark equivalent of features.add_features (all 51 model features)."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    # category codes: position in the sorted list of values (same as the pandas Categorical codes)
    for col in ["family", "city", "state", "type"]:
        w = Window.orderBy(col)
        codes = df.select(col).distinct().withColumn(f"{col}_code", F.row_number().over(w) - 1)
        df = df.join(F.broadcast(codes), col, "left")

    df = df.withColumn("log_onpromotion", F.log1p("onpromotion"))
    store_promo = F.sum("onpromotion").over(Window.partitionBy("store_nbr", "date"))
    df = df.withColumn("promo_store_share", F.coalesce(F.col("onpromotion") / F.when(store_promo != 0, store_promo), F.lit(0.0)))

    day = F.dayofmonth("date")
    df = (df.withColumn("dow", (F.dayofweek("date") + 5) % 7)              # Monday = 0, as in pandas
            .withColumn("day", day).withColumn("month", F.month("date")).withColumn("dayofyear", F.dayofyear("date"))
            .withColumn("payday", ((day == 15) | (F.col("date") == F.last_day("date"))).cast("int"))
            .withColumn("days_since_payday", F.when(day >= 15, day - 15).otherwise(day))
            .withColumn("days_to_payday", F.when(day <= 15, 15 - day).otherwise(F.dayofmonth(F.last_day("date")) - day))
            .withColumn("year_end", ((F.month("date") == 12) & (day >= 20)).cast("int")))
    holiday_any = F.greatest("hol_national", "hol_regional", "hol_local", "hol_bridge")
    df = df.withColumn("day_off", (((F.col("dow") >= 5) & (F.col("workday") == 0)) | (holiday_any == 1)).cast("int"))

    s = Window.partitionBy("store_nbr", "family").orderBy("date")
    back = lambda a, b: s.rowsBetween(-b, -a)                                # rows a..b days back
    ls = F.col("log_sales")
    for lag in SALES_LAGS:
        df = df.withColumn(f"lag_{lag}", F.lag(ls, lag).over(s))
    for w in ROLL_WINDOWS:
        df = df.withColumn(f"roll_mean_{w}", F.avg(ls).over(back(H, H + w - 1)))
    cnt = lambda a, b: F.count(ls).over(back(a, b))
    df = df.withColumn("roll_std_28", F.when(cnt(H, H + 27) >= 7, F.stddev_samp(ls).over(back(H, H + 27))))
    df = df.withColumn("dow_mean_4w", (F.lag(ls, 21).over(s) + F.lag(ls, 28).over(s) + F.lag(ls, 35).over(s) + F.lag(ls, 42).over(s)) / 4)
    df = df.withColumn("zero_share_28", F.avg(F.when(ls.isNotNull(), (ls == 0).cast("double"))).over(back(H, H + 27)))
    mean_min7 = lambda a, b: F.when(cnt(a, b) >= 7, F.avg(ls).over(back(a, b)))
    df = df.withColumn("series_trend_56", mean_min7(H, H + 27) - mean_min7(H + 28, H + 55))
    df = df.withColumn("ly_week_mean", F.avg(ls).over(back(361, 367)))
    df = df.withColumn("ly_bump", F.col("ly_week_mean") - mean_min7(364 + H, 364 + H + 27))

    # store-level transactions and date-level oil, lagged 16 days
    st = Window.partitionBy("store_nbr").orderBy("date")
    tr = (df.select("store_nbr", "date", "transactions").distinct()
            .withColumn("lt", F.log1p("transactions"))
            .withColumn("trans_lag16", F.lag("lt", H).over(st))
            .withColumn("trans_roll28", F.when(F.count("lt").over(st.rowsBetween(-(H + 27), -H)) >= 7,
                                               F.avg("lt").over(st.rowsBetween(-(H + 27), -H))))
            .select("store_nbr", "date", "trans_lag16", "trans_roll28"))
    od = Window.orderBy("date")
    oil = (df.select("date", "oil").distinct()
             .withColumn("oil_lag16", F.lag("oil", H).over(od))
             .withColumn("oil_roll28", F.avg("oil").over(od.rowsBetween(-(H + 27), -H)))
             .withColumn("oil_change_28", F.col("oil_lag16") / F.lag("oil", H + 28).over(od) - 1)
             .select("date", "oil_lag16", "oil_roll28", "oil_change_28"))
    df = df.join(tr, ["store_nbr", "date"], "left").join(F.broadcast(oil), "date", "left")
    return df


# ------------------------------------------------------------------------------------------------
# Per-series time series model, fitted in parallel
# ------------------------------------------------------------------------------------------------
TS_OUT_SCHEMA = "store_nbr int, family string, date date, ts_log double, kind string"


def fit_ts_spark(table, cutoff: pd.Timestamp, ts_params: dict | None = None):
    """One FourierTrendModel fit per series with groupBy().applyInPandas.

    Each group receives one series' history in the window and returns its 16-day forecast on the
    log1p scale. The design matrix and the solver are the pandas model's own code, so the result is
    identical; Spark only distributes the 1,782 small regressions.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    from .models import FourierTrendModel

    params = ts_params or {}
    proto = FourierTrendModel(**params)
    start = cutoff - pd.Timedelta(days=proto.window_days - 1)
    c, s0 = F.lit(cutoff.date()), F.lit(start.date())

    # trainable rows, as in data.trainable_mask: window, observed, no quake, series started, not zero-ruled
    ser = Window.partitionBy("store_nbr", "family")
    past = table.filter(F.col("date") <= c)
    status = (past.filter(F.col("sales").isNotNull())
              .groupBy("store_nbr", "family")
              .agg(F.min(F.when(F.col("sales") > 0, F.col("date"))).alias("series_start"),
                   F.sum(F.when(F.col("date") > F.date_sub(c, config.INACTIVE_DAYS), F.col("sales"))).alias("recent")))
    status = status.withColumn("predict_zero", F.col("series_start").isNull() | (F.coalesce("recent", F.lit(0.0)) == 0))
    hist = (table.filter(F.col("date").between(s0, F.date_add(c, H)))
            .join(status, ["store_nbr", "family"], "left")
            .withColumn("train", F.col("date").between(s0, c) & F.col("log_sales").isNotNull()
                        & (F.col("quake_period") == 0) & (F.col("date") >= F.col("series_start"))
                        & ~F.coalesce("predict_zero", F.lit(True)))
            .select("store_nbr", "family", "date", "log_sales", "train"))

    def fit_one(pdf: pd.DataFrame) -> pd.DataFrame:
        m = FourierTrendModel(**params)
        m.origin_ = start
        pdf = pdf.sort_values("date")
        dates = pd.to_datetime(pdf["date"])
        X = m._design(dates)
        k, sets = m._column_sets()
        tr = pdf["train"].to_numpy(bool)
        n = int(tr.sum())
        kind = ("none" if n == 0 else "full" if n >= m.min_days_trend
                else "weekly" if n >= m.min_days_weekly else "level")
        coef = np.zeros(k)
        if n:
            cols = sets[kind]
            Xj, yj = X[tr][:, cols], pdf["log_sales"].to_numpy(float)[tr]
            pen = m.ridge * np.eye(len(cols))
            pen[0, 0] = 0.0
            coef[cols] = np.linalg.solve(Xj.T @ Xj + pen, Xj.T @ yj)
        fut = (dates > cutoff).to_numpy()
        return pd.DataFrame({"store_nbr": pdf["store_nbr"].to_numpy()[fut], "family": pdf["family"].to_numpy()[fut],
                             "date": pdf["date"].to_numpy()[fut], "ts_log": X[fut] @ coef, "kind": kind})

    return hist.groupBy("store_nbr", "family").applyInPandas(fit_one, TS_OUT_SCHEMA)
