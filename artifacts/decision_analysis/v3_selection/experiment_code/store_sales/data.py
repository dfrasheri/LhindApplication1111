"""Load the raw Kaggle files and join them into one modelling table at store x family x date level.

Every function here works on raw inputs only, so the same code prepares the data in the notebooks
and inside the deployed MLflow model (which receives raw rows and has to build the table itself).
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
    """Read the six Kaggle CSVs (unzipping the download first if needed)."""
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

    Method: reindex to every day, then forward-fill. A missing day (weekend, market holiday, gap in
    the file) gets the last price that was actually published. Forward-fill only uses the past, so it
    never puts a future price into an earlier date, unlike linear interpolation. The very first day
    (2013-01-01) has no earlier price and is back-filled once.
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
    """One row per store x date with holiday flags that apply to *that* store.

    Rules (from the assignment and the Kaggle data description):
    * transferred == True: the holiday is NOT celebrated on that date, so the row is dropped.
      The matching 'Transfer' row carries the real date and is treated as a holiday.
    * 'Bridge': extra day off added to make a long weekend, a separate flag.
    * 'Additional': days added around a holiday (e.g. 24 Dec), a separate flag.
    * 'Work Day': a weekend day that is a normal working day (it pays back a Bridge). Flagged so
      the model can treat that Saturday like a weekday, and it switches `day_off` off.
    * 'Event': national events (Mother's Day, Black Friday, World Cup...). Earthquake events
      ("Terremoto") are left out here; the quake is handled as a structural break instead.
    * National rows apply to every store, Regional rows to stores in that state, Local rows to
      stores in that city.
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

    Missing dates: train.csv has no rows for 25 December (stores closed). We *reinsert* them so the
    calendar is regular, which makes shift(n) mean "n days ago" for every row. Their sales are
    left as NaN, not 0: a closed store tells us nothing about demand, and a 0 would drag down the
    rolling averages around Christmas. They are flagged `closed_day` and never used as a target.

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
    # 'train_extra' only appears when a later history is passed in (e.g. the refit on all data).

    # Store metadata
    df = df.merge(raw["stores"], on="store_nbr", how="left")

    # Oil (daily, forward-filled)
    df = df.merge(fill_oil(raw["oil"], dates).rename_axis("date").reset_index(), on="date", how="left")

    # Transactions per store and day. Missing = store closed or not recorded; left as NaN.
    df = df.merge(raw["transactions"], on=["date", "store_nbr"], how="left")

    # Holidays matched to each store's city/state
    df = df.merge(holiday_features(raw["holidays_events"], raw["stores"], dates),
                  on=["date", "store_nbr"], how="left")
    df[HOLIDAY_FLAGS] = df[HOLIDAY_FLAGS].fillna(0).astype("int8")

    # Earthquake window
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

    * store_open_date: first day the store sold anything. Earlier rows are 'not open yet'.
    * series_start:    first day this family sold anything in this store. Earlier rows are
                       'not listed yet' (some families start partway through the period).
    * never_sold:      no sale at all up to the cutoff → forecast 0.
    * inactive:        no sale in the last INACTIVE_DAYS days before the cutoff → forecast 0.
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


def trainable_mask(df: pd.DataFrame, status: pd.DataFrame, cutoff: pd.Timestamp,
                   start: pd.Timestamp = config.FIT_START) -> pd.Series:
    """Rows that may be used as training targets for a model with this cutoff.

    Excluded: rows after the cutoff, before FIT_START, reinserted/closed days, the earthquake
    window, rows before the series started selling, and series we forecast as 0 anyway.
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
