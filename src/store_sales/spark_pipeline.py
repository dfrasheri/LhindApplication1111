"""PySpark version of the data preparation, the features and the per-series time series fits
(Bonus 1).

For this assignment the pandas pipeline in data.py and features.py is enough: about 3 million
rows, which fit on a laptop. The full Favorita history at item level is about 125 million rows,
and a production job of that size would run on a cluster (Databricks). So I built the same table a
second time with the Spark DataFrame API, to show that the same logic scales out:

    * build_table_spark   = data.build_table: calendar grid, joins, holidays, oil, closed days
    * add_features_spark  = features.add_features: lags and rolling windows as window functions,
                            same-day group values as windows over (family, date) or (store, date)
    * fit_ts_spark        = models.FourierTrendModel, one fit per series in parallel with
                            groupBy(...).applyInPandas (the "many models" pattern)

I wrote the Spark table and features from the rules, with window functions, instead of translating
the pandas code line by line. That is what makes notebook 09 a real check. It compares the two
tables column by column, and all 68 compared columns agree to within 4e-6
(artifacts/spark/equivalence_check.csv; the largest gap, 3.8e-6 in oil_roll28, is there because
pandas stores float32 and Spark double). The per-series time series forecasts agree to 2.1e-7 on
the log scale. Two versions written separately that still agree are unlikely to share the same
leak or the same off-by-one, so I count this as one of my leakage checks (notebook 09).

The agreement also matters in practice. On Databricks, databricks/notebooks/02_train_register.py
trains the ensemble on the table built here, and the registered model (pyfunc_model.py) then
prepares its forecast rows with the pandas code. If the two versions disagreed, that model would be
served other features than the ones it learned from.

What it costs: on one laptop Spark is slower. The per-series fits take 18 s against 2.5 s in
pandas, because the regressions are tiny and Spark pays for its workers and the Arrow transfer. It
pays off when the data no longer fit on one machine, like the item-level history above.

Everything below relies on a complete calendar per series (the grid), exactly as the pandas version
does. With a row for every day, "n rows back" means "n days back", and
`rowsBetween(-(16 + w - 1), -16)` is the w-day mean that ends 16 days before the row, the same as
shift(16).rolling(w) in pandas. Without the grid, the missing 25 December would shift every window
that crosses it by one day.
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
    """Return the active session if there is one (as on Databricks), otherwise start a local one
    on all cores. The local settings are for running notebook 09 on a laptop."""
    from pyspark.sql import SparkSession

    active = SparkSession.getActiveSession()
    if active is not None:
        return active
    # Spark needs Java. If JAVA_HOME is unset or stale (it points to a JDK that is no longer
    # installed), local runs fall back to a portable JDK under ~/.jdks: the last jdk-21* folder in
    # sorted order, or the last jdk-17* if there is no 21. If there is none, JAVA_HOME stays as
    # it is.
    java_ok = lambda home: bool(home) and (Path(home) / "bin" / ("java.exe" if os.name == "nt" else "java")).exists()
    if not java_ok(os.environ.get("JAVA_HOME")):
        jdks = sorted(glob.glob(str(Path.home() / ".jdks" / "jdk-17*"))) + sorted(glob.glob(str(Path.home() / ".jdks" / "jdk-21*")))
        if jdks:
            os.environ["JAVA_HOME"] = jdks[-1]
    # The Python workers that Spark starts locally inherit this environment, so with src on
    # PYTHONPATH they can import store_sales, which the applyInPandas function in fit_ts_spark
    # needs. On a cluster the workers run elsewhere and the package has to be shipped to them:
    # databricks/notebooks/01_prepare_spark.py uses spark.sparkContext.addPyFile on a classic
    # cluster and spark.addArtifacts on serverless.
    src = str(config.ROOT / "src")
    if src not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")]))
    # driver and workers run the same Python, so they see the same packages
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
    """Read the six Kaggle CSVs as Spark DataFrames, the Spark side of data.load_raw.

    inferSchema guesses the column types; I then set by hand the ones that matter. The date columns
    become dates, test gets an empty (null) `sales` column so that it can be stacked under train
    (load_raw does the same with NaN), and `transferred` becomes a boolean. That column goes
    through a string first, so it works whether inferSchema read it as a boolean or as text.
    """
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
    """Spark version of data.holiday_features: one row per (date, store) with the 7 HOLIDAY_FLAGS.

    The rules are written out in that docstring, and both versions apply them the same way:
    transferred rows are dropped (the matching Transfer row carries the real date), "Terremoto"
    events are left out because the quake is handled as a structural break, National rows go to
    every store, Regional rows to the stores of that state and Local rows to the stores of that
    city. A (date, store) pair without any holiday row is not returned; build_table_spark sets its
    flags to 0 after the join.
    """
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
    """Spark version of data.build_table, with the columns that the features and the models use.

    The reasons for each step are in data.build_table and data.fill_oil, and I do not repeat them
    here (25 December reinserted as missing instead of 0, closed store days kept out of log_sales,
    oil forward-filled). One harmless difference: this table is not sorted at the end, because
    every window in add_features_spark orders its own rows by date.
    """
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

    # closed_day: a date with no row at all in train or test (25 December), as in data.build_table
    known = data.select("date").distinct().withColumn("known", F.lit(1))
    df = df.join(known, "date", "left").withColumn("closed_day", F.when(F.col("known").isNull(), 1).otherwise(0)).drop("known")
    last_known = data.filter(F.col("sales").isNotNull()).agg(F.max("date")).first()[0]
    df = df.withColumn("split", F.when(F.col("date") <= F.lit(config.TRAIN_END.date()), "train")
                       .when(F.col("date") <= F.lit(config.HOLDOUT_END.date()), "holdout")
                       .when(F.col("date") > F.lit(last_known), "future").otherwise("train_extra"))

    df = df.join(raw["stores"], "store_nbr", "left")

    # Oil, as in data.fill_oil: carry the last published price forward over the daily calendar
    # (past values only, so no later price moves into an earlier day), then back-fill the first
    # day, which has no earlier price. The two versions differ in one case. pandas also reads oil
    # rows dated before the calendar starts, so if oil.csv started earlier than train.csv, it would
    # fill the first days from the last earlier price, while this version only sees the calendar's
    # own days and back-fills them. In the Kaggle files both start on 2013-01-01, so the results
    # are the same here (the oil column differs by 0 in notebook 09).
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

    # store_closed and log_sales follow data.build_table: a day on which a whole store sold
    # nothing counts as closed (1 January, before opening, temporary closures). A closed day says
    # nothing about demand, so log_sales is null on it, as on the reinserted 25 December.
    store_day = Window.partitionBy("store_nbr", "date")
    df = df.withColumn("store_closed", ((F.sum("sales").over(store_day) == 0) & F.col("sales").isNotNull()).cast("int"))
    df = df.withColumn("log_sales", F.when((F.col("store_closed") == 1) | (F.col("closed_day") == 1), None)
                       .otherwise(F.log1p("sales")))
    return df


# ------------------------------------------------------------------------------------------------
# Features
# ------------------------------------------------------------------------------------------------
def add_features_spark(df):
    """Spark version of features.add_features: every column in features.FEATURES (the assert at
    the end fails if one is missing).

    All windows over a series are row frames (`rowsBetween`). On the complete daily calendar a row
    is a day, and rows are also what `shift(n)` counts in pandas, so each frame here maps to one
    pandas expression. Where the pandas window has a `min_periods` (the first days of a series,
    where the frame is only partly filled), I count the non-missing values in the frame and return
    null below the same minimum. min_periods=1 needs no count: the mean of an all-null frame is
    already null.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    # Category codes: the position of the value in the sorted list of distinct values, which is
    # what features.add_features gets from pd.Categorical. They have to match exactly, because on
    # Databricks the models train on this table while the registered model computes the codes
    # with pandas at forecast time.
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
    # day_off, the same rule as features.add_features: a weekend day without a Work Day, or any
    # day with a national, regional, local or bridge holiday for the store. A Work Day cancels only
    # the weekend's day off, so when a holiday falls on the same date, the holiday wins. The data
    # has one such date, 2016-11-12 in Ambato (stores 23 and 50), and day_off = 1 there in both
    # versions. I let the holiday win because the local holiday is the more specific entry for
    # those stores (data.holiday_features has the details).
    holiday_any = F.greatest("hol_national", "hol_regional", "hol_local", "hol_bridge")
    df = df.withColumn("day_off", (((F.col("dow") >= 5) & (F.col("workday") == 0)) | (holiday_any == 1)).cast("int"))

    # Sales history, horizon safe as in features.py: every frame ends at least H = 16 days back,
    # so for a forecast day up to 16 days after the cutoff it only reads days on or before the
    # cutoff. back(H, H + w - 1) is the pandas shift(16).rolling(w).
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
    # mean over the frame, or null when it holds fewer than 7 known days (pandas min_periods=7)
    mean_min7 = lambda a, b: F.when(cnt(a, b) >= 7, F.avg(ls).over(back(a, b)))
    df = df.withColumn("series_trend_56", mean_min7(H, H + 27) - mean_min7(H + 28, H + 55))
    # last year's bump: the same week a year ago (days 361-367 back) against the level that was
    # known 16+ days before that week (days 380-407 back)
    df = df.withColumn("ly_week_mean", F.avg(ls).over(back(361, 367)))
    df = df.withColumn("ly_bump", F.col("ly_week_mean") - mean_min7(364 + H, 364 + H + 27))

    # Transactions (one value per store and day) and oil (one per day) are not known in advance
    # either, so they are read 16 or more days back too. Their windows run on the distinct
    # (store, date) and date rows, and the result is joined back. On the full table each day
    # would appear 33 times, once per family, and "n rows back" would no longer be "n days back".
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

    df = _add_promo_features(df, s, back)
    df = _add_promo_response(df, s, back)
    df = df.join(_family_yoy(df), ["family", "date"], "left")

    missing = [c for c in FEATURES if c not in df.columns]
    assert not missing, f"features.FEATURES has columns that the Spark pipeline does not build: {missing}"
    return df


def _add_promo_features(df, s, back):
    """Promotion campaign and depth features: the promotion part of features.add_features.

    The leakage rule is looser here than for sales. Promotions are published in advance for the
    whole forecast window (they are in test.csv), so a row may use the promotions of its own day
    and of earlier days. Every window below ends at the current row or earlier, and the group sums
    only combine series on the same day, so no row reads a later day.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    lp = F.col("log_onpromotion")
    on = F.col("onpromotion") > 0                     # never null: build_table_spark fills it with 0

    # promo_run: days in a row on promotion up to and including today, capped at 90.
    # pandas does this with a loop over the days in which each value builds on the one before
    # (features.add_features). A window function cannot read its own previous value, so here I
    # used the "gaps and islands" approach: number the days of the series and remember the number
    # of the latest day without a promotion. The current run is the distance to that day, or the
    # day number itself when the series has been on promotion since its first day.
    df = df.withColumn("_day_nbr", F.row_number().over(s))
    last_off = F.max(F.when(~on, F.col("_day_nbr"))).over(s.rowsBetween(Window.unboundedPreceding, 0))
    run = F.when(on, F.col("_day_nbr") - F.coalesce(last_off, F.lit(0))).otherwise(0)
    df = df.withColumn("promo_run", F.least(run, F.lit(90)).cast("double")).drop("_day_nbr")

    # promo_roll7: mean of the last 7 days including today; fewer at the start (min_periods=1)
    df = df.withColumn("promo_roll7", F.avg(lp).over(s.rowsBetween(-6, 0)))
    # promo_vs_usual: today against the series' usual level, the mean of the previous 364 days,
    # once at least 28 of them exist (min_periods=28 in pandas)
    usual = back(1, 364)
    df = df.withColumn("promo_vs_usual", F.when(F.count(lp).over(usual) >= 28, lp - F.avg(lp).over(usual)))
    df = (df.withColumn("ly_promo", F.lag(lp, 364).over(s))             # same day last year
            .withColumn("promo_lag_1", F.lag(lp, 1).over(s))
            .withColumn("promo_lag_7", F.lag(lp, 7).over(s))
            .withColumn("promo_chg_7", lp - F.col("promo_lag_7")))      # vs the same weekday last week

    # Depth: items on promotion that day, summed over the store and over the family in all stores.
    # Their pandas versions are one reason why the deployed model needs the complete batch of
    # forecast rows (pyfunc_model.py).
    store_day = Window.partitionBy("store_nbr", "date")
    fam_day = Window.partitionBy("family", "date")
    fam_items = F.sum("onpromotion").over(fam_day)
    df = (df.withColumn("store_promo_log", F.log1p(F.sum("onpromotion").over(store_day)))
            .withColumn("fam_promo_log", F.log1p(fam_items))
            .withColumn("fam_promo_items_share", F.coalesce(F.col("onpromotion") / F.when(fam_items > 0, fam_items), F.lit(0.0)))
            .withColumn("fam_promo_share", F.avg(on.cast("double")).over(fam_day)))   # share of the family's stores on promotion
    return df


def _add_promo_response(df, s, back, window: int = 180, min_days: int = 5):
    """promo_resp_180 and fam_promo_resp_180, as in features.add_features: over the days
    d-195..d-16, the mean log sales on days with a promotion minus the mean log sales on days
    without one. The series value uses that series only; the family value pools all stores of the
    family. Either is missing unless both kinds of day have at least `min_days` days with known
    sales.

    Leakage: the sales and the promotion flags are both read 16 or more days back (frame
    d-195..d-16), so for a forecast day only days on or before the cutoff are used. The flags are
    lagged too, although promotions are known in advance, because each flag has to be paired with
    the sales of its own day. The family value adds up the per-series sums of the same day, so it
    inherits the lag.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    ls = F.col("log_sales")
    known = ls.isNotNull()                               # closed and reinserted days do not count
    on = F.col("onpromotion") > 0
    past = back(H, H + window - 1)
    parts = {"_s_p": F.when(on & known, ls).otherwise(0.0), "_n_p": F.when(on & known, 1).otherwise(0),
             "_s_q": F.when(~on & known, ls).otherwise(0.0), "_n_q": F.when(~on & known, 1).otherwise(0)}
    # per-series sums over the frame (null for the first 16 days, where the frame is empty)
    for name, value in parts.items():
        df = df.withColumn(name, F.sum(value).over(past))

    def response(s_p, n_p, s_q, n_q):
        """Mean on promotion days minus mean on other days, as features._promo_response."""
        return F.when((n_p >= min_days) & (n_q >= min_days), s_p / n_p - s_q / n_q)

    df = df.withColumn("promo_resp_180", response(*(F.col(c) for c in parts)))
    fam_day = Window.partitionBy("family", "date")
    df = df.withColumn("fam_promo_resp_180", response(*(F.sum(c).over(fam_day) for c in parts)))
    return df.drop(*parts)


def _family_yoy(df):
    """fam_yoy_112, the family's year-over-year size (features.add_features): its chain-wide sales
    over the 112 days d-127..d-16 against the same 112 days one year (364 days) earlier, as a
    difference of log1p totals. One value per (family, date). A total needs at least 56 days with
    known sales in its frame (the reinserted 25 December and the future days have none).

    Leakage: sales are read 16 or more days back, so a forecast day only uses days <= cutoff.

    With days 380-491 back, this is the longest look-back of all features, and it is what sets
    HISTORY_DAYS = 540 in pyfunc_model.py.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    fam = df.groupBy("family", "date").agg(F.sum("sales").alias("fam_sales"))   # null if no store has sales
    w = Window.partitionBy("family").orderBy("date")
    frame = w.rowsBetween(-(H + 111), -H)
    total = F.when(F.count("fam_sales").over(frame) >= 56, F.sum("fam_sales").over(frame))
    return (fam.withColumn("_log_total", F.log1p(total))
               .withColumn("fam_yoy_112", F.col("_log_total") - F.lag("_log_total", 364).over(w))
               .select("family", "date", "fam_yoy_112"))


# ------------------------------------------------------------------------------------------------
# Per-series time series model, fitted in parallel
# ------------------------------------------------------------------------------------------------
# one row per series and forecast day; `kind` is the model kind the series got (full, weekly,
# level, or none when it had no training rows)
TS_OUT_SCHEMA = "store_nbr int, family string, date date, ts_log double, kind string"


def fit_ts_spark(table, cutoff: pd.Timestamp, ts_params: dict | None = None):
    """One FourierTrendModel fit per series, run in parallel with groupBy().applyInPandas.

    Each group receives one series' history in the window and returns its 16-day forecast on the
    log1p scale. The design matrix and the column sets come from the pandas model itself. The
    choice of model kind and the ridge solve are the same few lines as in FourierTrendModel.fit,
    copied here, because fit works on all series at once as a wide matrix and a group here holds
    one series. The cost of the copy is that a change to the solve in models.py has to be made here
    as well. The forecasts agree with the pandas model's (notebook 09, to 2.1e-7 on the log scale);
    Spark only distributes the 1,782 small regressions.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    from .models import FourierTrendModel

    params = ts_params or {}
    proto = FourierTrendModel(**params)
    start = cutoff - pd.Timedelta(days=proto.window_days - 1)
    c, s0 = F.lit(cutoff.date()), F.lit(start.date())

    # Trainable rows, the same conditions as data.series_status and data.trainable_mask: inside
    # the window, log_sales known, outside the quake window, on or after the series' first sale,
    # and not a series that the zero rule forecasts as 0 (never sold, or no sale in the last
    # INACTIVE_DAYS days).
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
        """Fit one series on its trainable rows; return its forecasts after the cutoff."""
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
            pen[0, 0] = 0.0                     # don't shrink the level, as in models.py
            coef[cols] = np.linalg.solve(Xj.T @ Xj + pen, Xj.T @ yj)
        fut = (dates > cutoff).to_numpy()
        return pd.DataFrame({"store_nbr": pdf["store_nbr"].to_numpy()[fut], "family": pdf["family"].to_numpy()[fut],
                             "date": pdf["date"].to_numpy()[fut], "ts_log": X[fut] @ coef, "kind": kind})

    return hist.groupBy("store_nbr", "family").applyInPandas(fit_one, TS_OUT_SCHEMA)
