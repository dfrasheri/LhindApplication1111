"""Load the raw Kaggle files and join them into one modelling table at store x family x date level.

Every function here works on raw inputs only. I kept it that way on purpose: the deployed MLflow
model receives raw rows in the test.csv format and has to build the table itself (pyfunc_model.py).
So the notebooks and the deployed model prepare the data with the same code, and there is no
second pandas copy of the preparation that could drift away from the first. The Spark version in
spark_pipeline.py is a deliberate rewrite, and notebook 09 compares it with this one column by
column.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

RAW_FILES = ["train", "test", "stores", "oil", "holidays_events", "transactions"]


# ------------------------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------------------------
def load_raw(data_dir: Path = config.DATA_DIR) -> dict[str, pd.DataFrame]:
    """Read the six Kaggle CSVs (unzipping the download first if needed). test gets an empty
    sales column, so build_table can stack it under train."""
    data_dir = Path(data_dir)
    if not (data_dir / "train.csv").exists():
        with zipfile.ZipFile(config.ZIP_PATH) as z:
            z.extractall(data_dir)

    dates = {"train": ["date"], "test": ["date"], "oil": ["date"],
             "holidays_events": ["date"], "transactions": ["date"]}
    raw = {name: pd.read_csv(data_dir / f"{name}.csv", parse_dates=dates.get(name, False))
           for name in RAW_FILES}
    raw["test"]["sales"] = np.nan
    return raw


# ------------------------------------------------------------------------------------------------
# Oil
# ------------------------------------------------------------------------------------------------
def fill_oil(oil: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """Daily oil price on every calendar day.

    I reindex to every day and forward-fill. A missing day (weekend, market holiday, gap in the
    file) gets the last price that was actually published, which on a day without trading is also
    the true state of the market. Forward-fill only uses the past, so it never puts a future price
    into an earlier date. Linear interpolation does, and that is why I did not use it: it moves the
    next published price into the days before it, and since the features read oil 16 days back, a
    gap right at a cutoff would let a price from after the cutoff into a forecast row. The very
    first day (2013-01-01) has no earlier price and is back-filled once. That day is years before
    FIT_START, so the back-fill never reaches a training row.
    """
    s = oil.set_index("date")["dcoilwtico"].sort_index()
    s = s.reindex(s.index.union(dates)).ffill().bfill()
    return s.reindex(dates).rename("oil")


# ------------------------------------------------------------------------------------------------
# Holidays
# ------------------------------------------------------------------------------------------------
HOLIDAY_FLAGS = ["hol_national", "hol_regional", "hol_local", "hol_bridge",
                 "hol_additional", "event", "workday"]


def holiday_features(holidays: pd.DataFrame, stores: pd.DataFrame,
                     dates: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per store x date with the holiday flags that apply to that particular store.

    I am spelling the rules out because the holiday file is the messiest of the inputs, and every
    rule changes which days the model sees as a day off. They come from the assignment and the
    Kaggle data description.

    * transferred == True: the holiday is NOT celebrated on that date, so I drop the row. The
      matching 'Transfer' row carries the real date and counts as a holiday.
    * 'Bridge': an extra day off added to make a long weekend. Its own flag.
    * 'Additional': days added around a holiday (e.g. 24 Dec). Its own flag.
    * 'Work Day': a weekend day that is a normal working day (it pays back a Bridge). I flag it so
      the model can treat that Saturday like a weekday. It cancels only the weekend's day off:
      `day_off` (features.add_features, spark_pipeline) is 1 on a weekend day without a Work Day,
      or on any day with a national, regional, local or bridge holiday for that store.
      Precedence: when a Work Day and a holiday fall on the same date for a store, the holiday wins
      and `day_off` stays 1. Both flags are kept, so the model still sees both. The data has one
      such case: 2016-11-12, stores 23 and 50 in Ambato (the national Work Day "Recupero Puente Dia
      de Difuntos" and the local holiday "Independencia de Ambato"). I let the holiday win because
      the local entry is the more specific one for those two stores. pandas and Spark give the same
      value (artifacts/spark/equivalence_check.csv).
    * 'Event': national events (Mother's Day, Black Friday, World Cup...). The earthquake events
      ("Terremoto") are left out here, because the quake is handled as a structural break instead
      (config.QUAKE_START to QUAKE_END).
    * National rows apply to every store, Regional rows to stores in that state, Local rows to
      stores in that city.

    Why separate flags and not one "holiday" column: the EDA found very different effects over the
    same weekday. National holidays were about +9%, bridge days +26%, the additional days around
    Christmas +22%, and local holidays barely moved sales.
    """
    h = holidays[~holidays["transferred"]].copy()
    h = h[~h["description"].str.contains("Terremoto", case=False)]

    kind = h["type"].map({"Holiday": "holiday", "Transfer": "holiday", "Bridge": "hol_bridge",
                          "Additional": "hol_additional", "Event": "event", "Work Day": "workday"})
    h["flag"] = np.where(kind == "holiday", "hol_" + h["locale"].str.lower(), kind)

    st = stores[["store_nbr", "city", "state"]]
    nat = h[h["locale"] == "National"].merge(st, how="cross")
    reg = h[h["locale"] == "Regional"].merge(st, left_on="locale_name", right_on="state")
    loc = h[h["locale"] == "Local"].merge(st, left_on="locale_name", right_on="city")
    applied = pd.concat([nat, reg, loc])[["date", "store_nbr", "flag"]].drop_duplicates()
    applied = applied[applied["date"].isin(dates)]

    flags = (applied.assign(v=1)
             .pivot_table(index=["date", "store_nbr"], columns="flag", values="v", aggfunc="max")
             .reindex(columns=HOLIDAY_FLAGS).fillna(0).astype("int8").reset_index())
    return flags


# ------------------------------------------------------------------------------------------------
# Modelling table
# ------------------------------------------------------------------------------------------------
def build_table(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join all sources into one table with one row per date x store x family.

    Missing dates: train.csv has no rows for 25 December (stores closed). I reinsert them so the
    calendar is regular; then shift(n) means "n days ago" for every row, and lag_364 really is the
    same weekday one year back. Their sales stay NaN, not 0. A closed store says nothing about
    demand, and a 0 would teach the model "Christmas = no sales" and drag down the rolling averages
    around year end. These rows are flagged `closed_day` and never used as a target.

    Store-closed days: on some normal dates a whole store sells nothing (1 January, days before the
    store opened, temporary closures). The raw sales stay 0, but `log_sales`, the history the
    features are computed from, is NaN on those days for the same reason as above.
    """
    train, test = raw["train"], raw["test"]
    data = pd.concat([train, test], ignore_index=True)

    dates = pd.date_range(data["date"].min(), data["date"].max(), freq="D")
    stores_list = np.sort(raw["stores"]["store_nbr"].unique())
    families = np.sort(data["family"].unique())

    grid = pd.MultiIndex.from_product([stores_list, families, dates],
                                      names=["store_nbr", "family", "date"]).to_frame(index=False)
    df = grid.merge(data, on=["store_nbr", "family", "date"], how="left")
    df["onpromotion"] = df["onpromotion"].fillna(0).astype("float32")

    known_dates = set(data["date"].unique())
    df["closed_day"] = (~df["date"].isin(known_dates)).astype("int8")   # reinserted 25 Dec rows

    last_known = data.loc[data["sales"].notna(), "date"].max()
    df["split"] = np.select(
        [df["date"] <= config.TRAIN_END,
         df["date"] <= config.HOLDOUT_END,
         df["date"] > last_known],
        ["train", "holdout", "future"], default="train_extra")
    # 'train_extra' is for days after HOLDOUT_END that still have sales. train.csv ends exactly on
    # HOLDOUT_END, so with the Kaggle files it never appears; it is there for a longer history.

    # Store metadata
    df = df.merge(raw["stores"], on="store_nbr", how="left")

    # Oil (daily, forward-filled)
    df = df.merge(fill_oil(raw["oil"], dates).rename_axis("date").reset_index(), on="date", how="left")

    # Transactions per store and day. A missing value means the store was closed or the day was not
    # recorded; I leave it NaN instead of guessing. The features only read it 16 days back.
    df = df.merge(raw["transactions"], on=["date", "store_nbr"], how="left")

    # Holidays matched to each store's city/state
    df = df.merge(holiday_features(raw["holidays_events"], raw["stores"], dates),
                  on=["date", "store_nbr"], how="left")
    df[HOLIDAY_FLAGS] = df[HOLIDAY_FLAGS].fillna(0).astype("int8")

    # Earthquake window (see config); trainable_mask keeps it out of the training targets
    df["quake_period"] = df["date"].between(config.QUAKE_START, config.QUAKE_END).astype("int8")

    # Store open/closed per day (from that day's own sales; only known for past days)
    store_day_sales = df.groupby(["store_nbr", "date"])["sales"].transform("sum", min_count=1)
    df["store_closed"] = ((store_day_sales == 0) & df["sales"].notna()).astype("int8")

    df["log_sales"] = np.log1p(df["sales"]).astype("float32")
    df.loc[(df["store_closed"] == 1) | (df["closed_day"] == 1), "log_sales"] = np.nan

    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    return df


# ------------------------------------------------------------------------------------------------
# Series status at a cutoff (computed only from data up to the cutoff, so no leakage)
# ------------------------------------------------------------------------------------------------
def series_status(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Per store x family: first sale, first day the store was open, and activity at the cutoff.

    Everything is read from data up to the cutoff, so a CV fold never learns from its own future
    which series are going to be dead.

    * store_open_date: first day the store sold anything. Earlier rows are 'not open yet'.
    * series_start:    first day this family sold anything in this store. Earlier rows are
                       'not listed yet' (some families start partway through the period).
    * never_sold:      no sale at all up to the cutoff, so the forecast is 0.
    * inactive:        no sale in the last INACTIVE_DAYS days before the cutoff, so the forecast is
                       0 unless a promotion is scheduled (see zero_forecast_mask).
    * predict_zero:    never_sold or inactive. These series are not used as training targets.
    """
    past = df[(df["date"] <= cutoff) & df["sales"].notna()]
    sold = past[past["sales"] > 0]

    store_open = sold.groupby("store_nbr")["date"].min().rename("store_open_date")
    start = sold.groupby(["store_nbr", "family"])["date"].min().rename("series_start")
    recent = past[past["date"] > cutoff - pd.Timedelta(days=config.INACTIVE_DAYS)]
    recent_sales = recent.groupby(["store_nbr", "family"])["sales"].sum().rename("recent_sales")

    status = (past[["store_nbr", "family"]].drop_duplicates()
              .merge(start, on=["store_nbr", "family"], how="left")
              .merge(store_open, on="store_nbr", how="left")
              .merge(recent_sales, on=["store_nbr", "family"], how="left"))
    status["never_sold"] = status["series_start"].isna()
    status["inactive"] = status["recent_sales"].fillna(0) == 0
    status["predict_zero"] = status["never_sold"] | status["inactive"]
    return status


def zero_forecast_mask(rows: pd.DataFrame, status: pd.DataFrame) -> np.ndarray:
    """The zero-forecast rule: True for the forecast rows that must be forecast as 0.

    rows: forecast rows (store_nbr, family, date, onpromotion) for days after the cutoff, normally
    all 16 days of each series; status: series_status at the same cutoff.

    * A series that never sold up to the cutoff, or that the status does not know, is 0 on every
      day.
    * An inactive series (no sale in the last INACTIVE_DAYS days) is 0 until its first forecast day
      with a scheduled promotion (onpromotion > 0) and is forecast by the model from that day on.
      Promotions are known in advance, so this uses no future information.

    Why a zero rule at all: on the training period, only 7.6% of inactive series sold anything
    in the next 16 days, and those sales were well under 1% of all units. A small positive forecast
    for every one of them would add error on the large majority that stay at 0.

    The promotion exception came later, and I want to be open about where the idea came from. The
    holdout error analysis of the first version showed four inactive series with a scheduled
    promotion that were forecast at 0. The check itself used the training period only
    (01_data_preparation, weekly cutoffs, never-sold series left out): inactive series with a
    promotion in the next 16 days sold again in 144 of 144 cases, against 14.7% of those without
    one.

    The promotion days are read from `rows`, so pass every forecast day of a series together. The
    deployed model has the same requirement for the same reason (see pyfunc_model.py).
    """
    keys = ["store_nbr", "family"]
    s = rows[keys].merge(status[keys + ["predict_zero", "never_sold"]], on=keys, how="left")
    zero = s["predict_zero"].astype("boolean").fillna(True).to_numpy(bool)   # unknown series: 0
    never = s["never_sold"].astype("boolean").fillna(True).to_numpy(bool)
    # started: a promotion on this day or an earlier one, within the rows of the same series
    promo = (rows["onpromotion"].fillna(0) > 0).to_numpy("int8")
    order = rows[keys + ["date"]].assign(promo=promo, pos=np.arange(len(rows))).sort_values(keys + ["date"])
    started = np.zeros(len(rows), bool)
    started[order["pos"].to_numpy()] = order.groupby(keys)["promo"].cummax().to_numpy() > 0
    return zero & ~(started & ~never)


def trainable_mask(df: pd.DataFrame, status: pd.DataFrame, cutoff: pd.Timestamp,
                   start: pd.Timestamp = config.FIT_START) -> pd.Series:
    """Rows that may be used as training targets for a model with this cutoff.

    Excluded: rows after the cutoff, before FIT_START, reinserted/closed days, the earthquake
    window, rows before the series started selling, and series I forecast as 0 anyway. The zero
    rule overwrites their forecast, so I saw no point in fitting on them. The cost is that a series
    which stopped selling recently loses its older rows too, also when a scheduled promotion later
    hands it back to the model (zero_forecast_mask).

    The time series model calls this with its own window start (models.FourierTrendModel.fit), and
    the same selection is repeated in spark_pipeline.fit_ts_spark and sequence.training_frame.
    """
    s = df[["store_nbr", "family"]].merge(
        status[["store_nbr", "family", "series_start", "predict_zero"]],
        on=["store_nbr", "family"], how="left")
    return pd.Series(
        (df["date"].between(start, cutoff)
         & df["log_sales"].notna()
         & (df["quake_period"] == 0)
         & (df["date"] >= s["series_start"]).fillna(False).to_numpy()
         & ~s["predict_zero"].fillna(True).to_numpy()).to_numpy(),
        index=df.index)
