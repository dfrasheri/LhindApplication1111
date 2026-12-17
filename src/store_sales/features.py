"""Features for the regression model: LightGBM on its own, and LightGBM inside the hybrid.

The first thing I had to settle here was how one model forecasts 16 days ahead. I looked at three
ways. Recursive forecasting predicts day 1, feeds that prediction back as a lag and predicts day 2,
and so on; each step inherits the error of the one before, 16 times over, and the training rows
never contain the model's own errors. Sixteen direct models, one per day, would cost 16 times the
training. I went with the third way: one direct model for all 16 days, where every feature built
from sales, transactions or oil looks back at least 16 days. I call these lags "horizon safe". For
any forecast day d in (cutoff, cutoff + 16], such a feature only reads data from the cutoff or
earlier, whichever of the 16 days d is.

That is also why the feature table is computed once (notebook 01, artifacts/model_table.parquet)
and reused for every cutoff in the cross-validation. Nothing in a row comes from the future
relative to a cutoff at most 16 days before it, so I do not rebuild features per fold, and I
cannot leak by forgetting to.

What it costs: day 1 of the forecast ignores the most recent 15 days of sales, although they are
known by then. Two members of the final ensemble are there mainly to win those days back.
horizon.py keeps every feature of this file and adds fresher ones for the horizon groups 1, 2,
3-4, 5-8 and 9-12 (a lag of L days is safe for every day up to L). The network in deep.py does not
use this table at all; it reads the 56 days up to the cutoff directly.

Promotions are the exception to the 16-day rule. `onpromotion` is published in advance for the
whole forecast window (it is in test.csv), so promotion features may read the forecast day itself
and earlier days, but never a later day. One consequence is easy to miss: some of them read other
forecast rows. On forecast day 5, promo_lag_1 reads day 4, and the store and family totals add up
every series of the same day. That is why the deployed model must get the full 16-day batch for
all 1,782 series in one call (see pyfunc_model.py).

Feature groups (65 features in all, see FEATURES):
    * static store / family metadata and the calendar (holidays, paydays, ...);
    * promotions of the day, and promotion campaigns: how long a promotion has been running, how it
      compares with the series' usual promotions and with last year, how deep it is for the store
      and for the family across all stores (all known in advance);
    * sales history of the series (lags, rolling statistics, last year's bump), the family's
      year-over-year size and the series' measured response to past promotions (all lag >= 16);
    * store transactions and the oil price (lag >= 16).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

H = config.HORIZON
SALES_LAGS = [16, 17, 18, 19, 20, 21, 28, 35, 42, 364]
ROLL_WINDOWS = [7, 14, 28, 56, 112]

CATEGORICAL = ["store_nbr", "family_code", "city_code", "state_code", "type_code", "cluster"]

FEATURES = (
    CATEGORICAL
    + ["onpromotion", "log_onpromotion", "promo_store_share"]
    + ["dow", "day", "month", "dayofyear", "payday", "days_since_payday", "days_to_payday",
       "year_end", "day_off", "workday", "hol_national", "hol_regional", "hol_local", "hol_bridge",
       "hol_additional", "event"]
    + [f"lag_{l}" for l in SALES_LAGS]
    + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
    + ["roll_std_28", "dow_mean_4w", "zero_share_28", "series_trend_56"]
    + ["ly_week_mean", "ly_bump"]
    + ["trans_lag16", "trans_roll28"]
    + ["oil_lag16", "oil_roll28", "oil_change_28"]
    # promotion campaigns (known in advance): days in a row on promotion, last 7 days, share of the
    # family's stores on promotion, today vs the series' usual promotion level, same day last year
    + ["promo_run", "promo_roll7", "fam_promo_share", "promo_vs_usual", "ly_promo"]
    # the family's size across all stores vs a year earlier (lag >= 16)
    + ["fam_yoy_112"]
    # promotion depth (known in advance): items on promotion in the store and in the family across
    # all stores, this series' share of the family's promoted items, change vs 1 and 7 days earlier
    + ["store_promo_log", "fam_promo_log", "fam_promo_items_share", "promo_chg_7", "promo_lag_1", "promo_lag_7"]
    # response to past promotions (lag >= 16): promotion days vs other days, per series and family
    + ["promo_resp_180", "fam_promo_resp_180"]
)
# The last four groups are the 14 features of feature set v3 (config.FEATURE_SET_VERSION). I added
# them after the first version and they stay at the end of the list on purpose: LightGBM samples
# columns by position (feature_fraction), so reordering the list would change the fitted models,
# even with the same seed. Which groups made it in was decided on training-period windows with a
# written adoption rule per stage; three other candidate groups failed that rule and were dropped
# (notebook 12, section 5, and artifacts/decision_analysis/v3_selection).

# The leakage statement, one row per input: where it comes from, whether it is known in advance at
# forecast time, and how I use it. Notebook 01 displays it. The sequence models (sequence.py) take
# their future inputs only from its "known in advance = yes" rows.
LEAKAGE_TABLE = pd.DataFrame([
    ("store_nbr, family, city, state, type, cluster", "stores.csv / train.csv", "yes", "static metadata, used as is"),
    ("onpromotion (+ log, store share)", "train.csv / test.csv", "yes", "known in advance (given in test.csv), same-day value"),
    ("calendar: dow, day, month, dayofyear, year_end", "date", "yes", "deterministic from the date"),
    ("payday, days since/to payday", "date", "yes", "15th and last day of month, deterministic"),
    ("holiday / bridge / additional / event / work day flags", "holidays_events.csv", "yes", "published calendar, same-day value"),
    ("sales lags, rolling mean/std, zero share, trend", "train.csv", "no", "lag >= 16 days (horizon-safe)"),
    ("last-year week mean and bump", "train.csv", "no", "days 361-367 and 380-407 back (>= 16 days)"),
    ("transactions", "transactions.csv", "no", "lag >= 16 days (trans_lag16, trans_roll28)"),
    ("oil price", "oil.csv", "no", "lag >= 16 days (oil_lag16, oil_roll28, oil_change_28)"),
    ("promo_run, promo_roll7, promo_vs_usual, ly_promo", "train.csv / test.csv", "yes", "promotions of the same day and earlier days only"),
    ("fam_promo_share", "train.csv / test.csv", "yes", "share of the family's series on promotion that day (same day)"),
    ("store_promo_log, fam_promo_log, fam_promo_items_share", "train.csv / test.csv", "yes", "promoted items that day, summed over the store / the family across all stores"),
    ("promo_chg_7, promo_lag_1, promo_lag_7", "train.csv / test.csv", "yes", "promotions 1 and 7 days earlier (earlier days only)"),
    ("fam_yoy_112", "train.csv", "no", "family total over all stores, 112 days ending 16 days back vs a year earlier (lag >= 16)"),
    ("promo_resp_180, fam_promo_resp_180", "train.csv", "no", "sales on promotion days vs other days over days d-195..d-16 (lag >= 16)"),
    ("ts_pred (hybrid only)", "time series model", "yes", "forecast made at the cutoff from data <= cutoff (training rows: out-of-sample forecasts, see models.oos_ts_predictions)"),
], columns=["feature", "source", "known in advance?", "how it is used"])


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """dates x series matrix. The table is sorted by (store, family, date) with a complete calendar,
    so each series is one contiguous block of equal length and a plain reshape is exact. That only
    holds because data.build_table builds the full store x family x date grid. The time series model
    (models.FourierTrendModel) uses this helper too."""
    dates = np.sort(df["date"].unique())
    arr = df[col].to_numpy(dtype="float32").reshape(-1, len(dates)).T
    return pd.DataFrame(arr, index=pd.DatetimeIndex(dates))


def _long(wide: pd.DataFrame) -> np.ndarray:
    """Back to the long order (store, family, date)."""
    return wide.T.to_numpy(dtype="float32").ravel()


def _group_total(wide: pd.DataFrame, key) -> pd.DataFrame:
    """Daily total of the series columns of `wide` over each group in `key` (one label per series),
    broadcast back to every series of the group (same shape as `wide`; NaN if every member is
    NaN). I use it for the store and family promotion totals and the pooled promotion response."""
    codes, _ = pd.factorize(np.asarray(key))
    out = wide.T.groupby(codes).sum(min_count=1).T.iloc[:, codes]
    out.columns = wide.columns
    return out


def _promo_response(s_p, n_p, s_q, n_q, min_days: int = 5) -> pd.DataFrame:
    """Mean log sales on promotion days minus mean log sales on other days, from window sums and
    day counts; NaN if either kind has fewer than `min_days` days, so a series with only two or
    three promotion days does not get a number that looks more certain than it is."""
    ok = (n_p >= min_days) & (n_q >= min_days)
    return (s_p / n_p - s_q / n_q).where(ok)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add every feature in FEATURES. `df` must come from data.build_table.

    The deployed pyfunc runs this same function on its stored history plus the rows it is asked to
    forecast. spark_pipeline.add_features_spark rebuilds every column with window functions, and
    notebook 09 checks that the two agree.
    """
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    n_dates = df["date"].nunique()
    assert len(df) == n_dates * df.groupby(["store_nbr", "family"]).ngroups, "calendar must be complete"

    # --- categories as integer codes. The values are sorted first, so the codes do not depend on
    # row order and the deployed model, which builds its own table, gets the same codes as training.
    for col in ["family", "city", "state", "type"]:
        cats = np.sort(df[col].unique())
        df[f"{col}_code"] = pd.Categorical(df[col], categories=cats).codes.astype("int16")

    # --- promotions (known in advance)
    df["log_onpromotion"] = np.log1p(df["onpromotion"]).astype("float32")
    store_promo = df.groupby(["store_nbr", "date"])["onpromotion"].transform("sum")
    df["promo_store_share"] = (df["onpromotion"] / store_promo.replace(0, np.nan)).fillna(0).astype("float32")

    # --- promotion campaigns and depth (known in advance: the same day and earlier days only)
    store_of = df["store_nbr"].to_numpy()[::n_dates]                     # one label per series
    family_of = df["family"].to_numpy()[::n_dates]
    onp = _wide(df, "onpromotion")                                       # items on promotion
    lp = _wide(df, "log_onpromotion")
    on = (lp.to_numpy() > 0).astype("float32")
    run = np.zeros_like(on)
    for t in range(len(on)):                                             # days in a row on promotion
        run[t] = (run[t - 1] + 1) * on[t] if t else on[t]
    df["promo_run"] = np.minimum(run, 90).T.ravel()                      # capped at 90 days
    df["promo_roll7"] = _long(lp.rolling(7, min_periods=1).mean())
    df["fam_promo_share"] = (df["onpromotion"] > 0).groupby([df["family"], df["date"]]).transform("mean").astype("float32")
    # today vs the series' usual promotion level over the previous year. My thinking was that a
    # promotion means more for a series that is rarely promoted than for one that always is. In the
    # SHAP ranking of notebook 05 this became the 4th most important feature overall.
    df["promo_vs_usual"] = _long(lp - lp.shift(1).rolling(364, min_periods=28).mean())
    df["ly_promo"] = _long(lp.shift(364))
    store_tot = _group_total(onp, store_of)                              # store's promoted items
    fam_tot = _group_total(onp, family_of)                               # family's, all stores
    df["store_promo_log"] = _long(np.log1p(store_tot))
    df["fam_promo_log"] = _long(np.log1p(fam_tot))
    df["fam_promo_items_share"] = _long((onp / fam_tot.where(fam_tot > 0)).fillna(0))
    df["promo_chg_7"] = _long(lp - lp.shift(7))                          # vs the same weekday last week
    df["promo_lag_1"] = _long(lp.shift(1))
    df["promo_lag_7"] = _long(lp.shift(7))

    # --- calendar
    d = df["date"]
    df["dow"] = d.dt.dayofweek.astype("int8")
    df["day"] = d.dt.day.astype("int8")
    df["month"] = d.dt.month.astype("int8")
    df["dayofyear"] = d.dt.dayofyear.astype("int16")
    month_end = d.dt.is_month_end
    df["payday"] = ((df["day"] == 15) | month_end).astype("int8")
    # Public-sector wages in Ecuador are paid on the 15th and on the last day of the month. In the
    # EDA (notebook 02) the 1-2 days after a payday sold about 9% more, while the payday itself was
    # about normal, so I give the model the distance from and to the payday, not only a flag.
    # days_since_payday counts the days since the 15th from the 15th on; before the 15th it is the
    # day of the month, which is the number of days since the previous month end. One thing looks
    # like a bug and is not: on a month-end payday the value is not reset to 0, it reads 13 to 16
    # depending on the month length. I left it, because the model also gets payday, day and
    # days_to_payday and can tell those days apart. days_to_payday is the days left until the next
    # payday. deep._calendar and spark_pipeline use the same definition.
    days_in_month = d.dt.days_in_month
    df["days_since_payday"] = np.where(df["day"] >= 15, df["day"] - 15, df["day"]).astype("int8")
    df["days_to_payday"] = np.where(df["day"] <= 15, 15 - df["day"], days_in_month - df["day"]).astype("int8")
    df["year_end"] = ((df["month"] == 12) & (df["day"] >= 20)).astype("int8")
    # day_off: a weekend day that is not a Work Day, or any day with a national, regional, local or
    # bridge holiday for this store. A Work Day cancels only the weekend part. If a holiday falls on
    # the same date, the holiday wins; the data has one such case, 2016-11-12 for the Ambato stores
    # 23 and 50, and data.holiday_features explains why. spark_pipeline applies the same rule.
    holiday_any = df[["hol_national", "hol_regional", "hol_local", "hol_bridge"]].max(axis=1)
    weekend_off = (df["dow"] >= 5) & (df["workday"] == 0)
    df["day_off"] = (weekend_off | (holiday_any == 1)).astype("int8")

    # --- sales history (all lags >= 16 days). The EDA showed a strong weekly cycle (autocorrelation
    # peaks at lags 7, 14 and 21), so next to lags 16-21 there are the same-weekday lags 28, 35, 42
    # and 364, and dow_mean_4w averages the same weekday 3 to 6 weeks back.
    ls = _wide(df, "log_sales")
    for lag in SALES_LAGS:
        df[f"lag_{lag}"] = _long(ls.shift(lag))
    base = ls.shift(H)
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = _long(base.rolling(w, min_periods=1).mean())
    df["roll_std_28"] = _long(base.rolling(28, min_periods=7).std())
    df["dow_mean_4w"] = _long((ls.shift(21) + ls.shift(28) + ls.shift(35) + ls.shift(42)) / 4)
    df["zero_share_28"] = _long((base == 0).astype("float32").where(base.notna()).rolling(28, min_periods=1).mean())
    # short-term momentum: mean of the latest 28 known days minus the 28 days before them
    df["series_trend_56"] = _long(base.rolling(28, min_periods=7).mean()
                                  - ls.shift(H + 28).rolling(28, min_periods=7).mean())

    # Last year's bump: how far the same week last year (days 361-367 back, centred on 364, the same
    # weekday a year ago) was above the level that was known 16+ days before it (days 380-407 back).
    # I added it so the model can learn yearly one-off events such as the August back-to-school
    # peak, which the 91-day time series model cannot see. It did not rescue SCHOOL AND OFFICE
    # SUPPLIES on the 2017 holdout, though: the 2016 season started about two weeks later in the
    # calendar, so ly_week_mean read 2016's quiet weeks (notebook 12).
    df["ly_week_mean"] = _long(ls.shift(361).rolling(7, min_periods=1).mean())
    df["ly_bump"] = df["ly_week_mean"] - _long(ls.shift(364 + H).rolling(28, min_periods=7).mean())

    # Response to past promotions over days d-195..d-16: mean log sales on days with a promotion
    # minus mean log sales on days without one, per series and pooled over all stores of the family.
    # The flags are known in advance but the sales are not, so both are shifted by 16 days and stay
    # paired with the same days. The pooled family value is more often available, because a single
    # series can have fewer than 5 days of either kind (then it is NaN, see _promo_response).
    valid = ls.notna()
    promo_day = (onp > 0) & valid
    plain_day = ~(onp > 0) & valid
    x = ls.fillna(0)

    def window_sum(m: pd.DataFrame) -> pd.DataFrame:
        return m.astype("float64").shift(H).rolling(180, min_periods=1).sum()

    sums = [window_sum(x.where(promo_day, 0)), window_sum(promo_day),
            window_sum(x.where(plain_day, 0)), window_sum(plain_day)]
    df["promo_resp_180"] = _long(_promo_response(*sums))
    df["fam_promo_resp_180"] = _long(_promo_response(*(_group_total(m, family_of) for m in sums)))

    # --- transactions per store (not known in advance, so lag 16)
    tr = (df.drop_duplicates(["store_nbr", "date"])
            .pivot(index="date", columns="store_nbr", values="transactions").sort_index())
    tr = np.log1p(tr)
    tr_feats = pd.DataFrame({
        "trans_lag16": tr.shift(H).stack(future_stack=True),
        "trans_roll28": tr.shift(H).rolling(28, min_periods=7).mean().stack(future_stack=True),
    }).reset_index()
    df = df.merge(tr_feats, on=["date", "store_nbr"], how="left")

    # --- oil (not known in advance, so lag 16). The EDA found oil linked to sales mostly through
    # opposite long-term trends (month-to-month correlation 0.06), so I did not expect much from it;
    # SHAP in notebook 05 gives it about 2% of the impact.
    oil = df.drop_duplicates("date").set_index("date")["oil"].sort_index()
    oil_feats = pd.DataFrame({
        "oil_lag16": oil.shift(H),
        "oil_roll28": oil.shift(H).rolling(28, min_periods=1).mean(),
        "oil_change_28": oil.shift(H) / oil.shift(H + 28) - 1,
    }).reset_index()
    df = df.merge(oil_feats, on="date", how="left")

    # --- the family's year-over-year size: total sales of the family across all stores over the 112
    # days ending 16 days back, vs the same 112 days a year earlier (log ratio; lag >= 16). This is
    # the longest look-back in the table (days 380-491 before a forecast day), and the reason the
    # deployed model carries 540 days of raw history (pyfunc_model.HISTORY_DAYS).
    fam = df.groupby(["date", "family"])["sales"].sum(min_count=1).unstack("family").sort_index()
    roll = fam.shift(H).rolling(112, min_periods=56).sum()
    yoy = (np.log1p(roll) - np.log1p(roll.shift(364))).stack(future_stack=True).rename("fam_yoy_112").reset_index()
    df = df.merge(yoy, on=["date", "family"], how="left")

    df[FEATURES] = df[FEATURES].astype({c: "float32" for c in FEATURES if c not in CATEGORICAL})
    return df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
