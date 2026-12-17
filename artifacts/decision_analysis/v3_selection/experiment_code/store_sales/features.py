"""Feature engineering for the regression model.

Multi-step strategy: **direct, with horizon-safe lags.** One model predicts all 16 days at once.
Every feature that depends on sales, transactions or oil looks back at least 16 days, so for any
forecast day d in (cutoff, cutoff + 16] it only reads data from on or before the cutoff. That makes
the table safe to compute once for all cutoffs: nothing in a row comes from the future relative to
any cutoff at most 16 days earlier. The price is that day 1 of the forecast ignores the most
recent 15 days. The alternative, recursive forecasting, feeds predictions back as lags and lets
errors pile up.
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
)

# Leakage statement: is each input known in advance at forecast time, and how do we use it?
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
    ("ts_pred (hybrid only)", "time series model", "yes", "forecast made at the cutoff from data <= cutoff (training rows: out-of-sample forecasts, see models.oos_ts_predictions)"),
], columns=["feature", "source", "known in advance?", "how it is used"])


NEW_FEATURES = ["promo_run", "promo_roll7", "fam_promo_share", "promo_vs_usual", "ly_promo", "fam_yoy_112"]
FEATURES_V3 = FEATURES + NEW_FEATURES


def add_v3(df: pd.DataFrame) -> pd.DataFrame:
    """Campaign features (all known in advance) and the family's year-over-year size (lag >= 16)."""
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    lp = _wide(df, "log_onpromotion")
    on = (lp.to_numpy() > 0).astype("float32")
    run = np.zeros_like(on)
    for t in range(len(on)):                                   # consecutive promotion days so far
        run[t] = (run[t - 1] + 1) * on[t] if t else on[t]
    df["promo_run"] = np.minimum(run, 90).T.ravel()
    df["promo_roll7"] = _long(lp.rolling(7, min_periods=1).mean())
    df["fam_promo_share"] = (df["onpromotion"] > 0).groupby([df["family"], df["date"]]).transform("mean").astype("float32")
    df["promo_vs_usual"] = _long(lp - lp.shift(1).rolling(364, min_periods=28).mean())
    df["ly_promo"] = _long(lp.shift(364))
    fam = df.groupby(["date", "family"])["sales"].sum(min_count=1).unstack("family").sort_index()
    roll = fam.shift(H).rolling(112, min_periods=56).sum()
    yoy = (np.log1p(roll) - np.log1p(roll.shift(364))).stack(future_stack=True).rename("fam_yoy_112").reset_index()
    df = df.merge(yoy, on=["date", "family"], how="left")
    df[NEW_FEATURES] = df[NEW_FEATURES].astype("float32")
    return df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """dates x series matrix. The table is sorted by (store, family, date) with a complete calendar,
    so each series is one contiguous block of equal length and a reshape is exact."""
    dates = np.sort(df["date"].unique())
    arr = df[col].to_numpy(dtype="float32").reshape(-1, len(dates)).T
    return pd.DataFrame(arr, index=pd.DatetimeIndex(dates))


def _long(wide: pd.DataFrame) -> np.ndarray:
    """Back to the long order (store, family, date)."""
    return wide.T.to_numpy(dtype="float32").ravel()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add every feature in FEATURES. `df` must come from data.build_table."""
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    n_dates = df["date"].nunique()
    assert len(df) == n_dates * df.groupby(["store_nbr", "family"]).ngroups, "calendar must be complete"

    # --- categories as stable integer codes (sorted lists, so the deployed model gets the same codes)
    for col in ["family", "city", "state", "type"]:
        cats = np.sort(df[col].unique())
        df[f"{col}_code"] = pd.Categorical(df[col], categories=cats).codes.astype("int16")

    # --- promotions (known in advance)
    df["log_onpromotion"] = np.log1p(df["onpromotion"]).astype("float32")
    store_promo = df.groupby(["store_nbr", "date"])["onpromotion"].transform("sum")
    df["promo_store_share"] = (df["onpromotion"] / store_promo.replace(0, np.nan)).fillna(0).astype("float32")

    # --- calendar
    d = df["date"]
    df["dow"] = d.dt.dayofweek.astype("int8")
    df["day"] = d.dt.day.astype("int8")
    df["month"] = d.dt.month.astype("int8")
    df["dayofyear"] = d.dt.dayofyear.astype("int16")
    month_end = d.dt.is_month_end
    df["payday"] = ((df["day"] == 15) | month_end).astype("int8")
    # days since the last payday (15th or previous month end) and until the next one
    days_in_month = d.dt.days_in_month
    df["days_since_payday"] = np.where(df["day"] >= 15, df["day"] - 15, df["day"]).astype("int8")
    df["days_to_payday"] = np.where(df["day"] <= 15, 15 - df["day"], days_in_month - df["day"]).astype("int8")
    df["year_end"] = ((df["month"] == 12) & (df["day"] >= 20)).astype("int8")
    holiday_any = df[["hol_national", "hol_regional", "hol_local", "hol_bridge"]].max(axis=1)
    weekend_off = (df["dow"] >= 5) & (df["workday"] == 0)
    df["day_off"] = (weekend_off | (holiday_any == 1)).astype("int8")

    # --- sales history (all lags >= 16 days)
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

    # last year's bump: how far the same week last year (days 361-367 back) was above the level that
    # was known 16+ days before it (days 380-407 back). Lets the model learn yearly one-off events
    # such as the August back-to-school peak, which the 91-day time series model cannot see.
    df["ly_week_mean"] = _long(ls.shift(361).rolling(7, min_periods=1).mean())
    df["ly_bump"] = df["ly_week_mean"] - _long(ls.shift(364 + H).rolling(28, min_periods=7).mean())

    # --- transactions per store (not known in advance → lag 16)
    tr = (df.drop_duplicates(["store_nbr", "date"])
            .pivot(index="date", columns="store_nbr", values="transactions").sort_index())
    tr = np.log1p(tr)
    tr_feats = pd.DataFrame({
        "trans_lag16": tr.shift(H).stack(future_stack=True),
        "trans_roll28": tr.shift(H).rolling(28, min_periods=7).mean().stack(future_stack=True),
    }).reset_index()
    df = df.merge(tr_feats, on=["date", "store_nbr"], how="left")

    # --- oil (not known in advance → lag 16)
    oil = df.drop_duplicates("date").set_index("date")["oil"].sort_index()
    oil_feats = pd.DataFrame({
        "oil_lag16": oil.shift(H),
        "oil_roll28": oil.shift(H).rolling(28, min_periods=1).mean(),
        "oil_change_28": oil.shift(H) / oil.shift(H + 28) - 1,
    }).reset_index()
    df = df.merge(oil_feats, on="date", how="left")

    df[FEATURES] = df[FEATURES].astype({c: "float32" for c in FEATURES if c not in CATEGORICAL})
    return df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)


# ================================================================================================
# v4: candidate group features (second round)
#
# Every function below takes the feature table (sorted by store, family, date, complete calendar)
# and returns it with new float32 columns. All work happens on (dates x series) matrices: one
# column per store x family series, one row per calendar day, so `shift(k)` means "k days earlier".
#
# Leakage rules, as in the rest of this module:
#   * promotions (`onpromotion`) are known in advance for the forecast day and every earlier day,
#     so promotion features may use the same day or earlier days, never later days;
#   * sales are not known in advance, so every sales-based value is read with shift(>= H) (H = 16):
#     for a forecast day d <= cutoff + 16 that only touches days <= cutoff. Group aggregates across
#     stores or families are built from these lagged per-series values, so they inherit the lag.
# ================================================================================================

V4_GROUPS = {
    # G1 (known in advance): how deep is the promotion, for the store, for the family chain-wide
    "promo_depth": ["store_promo_log", "fam_promo_log", "fam_promo_items_share", "promo_chg_7",
                    "promo_lag_1", "promo_lag_7"],
    # G2 (sales, lag >= 16): level of the series' peers, and the series relative to them
    "rel_level": ["fam_city_level", "fam_cluster_level", "fam_type_level", "store_level",
                  "rel_fam_city", "rel_fam_cluster", "rel_fam_type", "rel_store"],
    # G3 (sales, lag >= 16): is the group (family chain-wide, family in city, store) growing?
    "group_momentum": ["fam_mom_28", "fam_city_mom_28", "store_mom_28",
                       "fam_mom_7", "fam_city_mom_7", "store_mom_7"],
    # G4 (sales, >= 361 days old): last year's bump for the family chain-wide and in the city
    "ly_group_bump": ["fam_ly_week_mean", "fam_ly_bump", "fam_city_ly_week_mean", "fam_city_ly_bump"],
    # G5 (sales and promotions, lag >= 16): how strongly did this series / family react to promotions
    "promo_response": ["promo_resp_180", "fam_promo_resp_180"],
}
V4_FEATURES = [c for cols in V4_GROUPS.values() for c in cols]


def _series_meta(df: pd.DataFrame) -> pd.DataFrame:
    """One row per series, in the column order of the (dates x series) matrices from `_wide`."""
    n_dates = df["date"].nunique()
    return df.iloc[::n_dates][["store_nbr", "family", "city", "type", "cluster"]].reset_index(drop=True)


def _group_agg(wide: pd.DataFrame, key, how: str) -> pd.DataFrame:
    """Aggregate the series columns of `wide` by `key` (one label per series) for each day, and
    broadcast the group value back to every series of the group (result has the shape of `wide`).
    how = "sum" (NaN if every member is NaN) or "mean" (mean over non-NaN members)."""
    codes, _ = pd.factorize(np.asarray(key))
    g = wide.T.groupby(codes)
    agg = g.sum(min_count=1) if how == "sum" else g.mean()
    out = agg.T.iloc[:, codes]
    out.columns = wide.columns
    return out


def _fam_city_key(meta: pd.DataFrame) -> np.ndarray:
    return (meta["family"].astype(str) + "|" + meta["city"].astype(str)).to_numpy()


def add_promo_depth(df: pd.DataFrame) -> pd.DataFrame:
    """G1, promotion depth. Leakage: only `onpromotion` of the row's own day or earlier days
    (lags 1 and 7). Promotions are published in advance for the whole forecast window (test.csv),
    so every value is known at the cutoff for each of the 16 forecast days; no later day is read."""
    meta = _series_meta(df)
    onp = _wide(df, "onpromotion")                          # items on promotion, same day
    lp = np.log1p(onp)
    store_tot = _group_agg(onp, meta["store_nbr"], "sum")   # store's promoted items that day
    fam_tot = _group_agg(onp, meta["family"], "sum")        # family's promoted items, all stores
    df["store_promo_log"] = _long(np.log1p(store_tot))
    df["fam_promo_log"] = _long(np.log1p(fam_tot))
    df["fam_promo_items_share"] = _long((onp / fam_tot.where(fam_tot > 0)).fillna(0))
    df["promo_chg_7"] = _long(lp - lp.shift(7))             # change vs the same weekday last week
    df["promo_lag_1"] = _long(lp.shift(1))
    df["promo_lag_7"] = _long(lp.shift(7))
    return df


def add_relative_level(df: pd.DataFrame) -> pd.DataFrame:
    """G2, relative level. For each series: its 28-day mean log sales over days d-43..d-16
    (= roll_mean_28, recomputed here from log_sales with shift(H)), averaged over the peers with
    the same family in the same city / cluster / store type, and over all families of the store;
    plus the series' own level minus each peer level. Leakage: every input is log_sales shifted by
    16 days, and the peer average only combines those lagged values of the same day."""
    meta = _series_meta(df)
    own = _wide(df, "log_sales").shift(H).rolling(28, min_periods=1).mean()   # == roll_mean_28
    peers = {
        "fam_city": _fam_city_key(meta),
        "fam_cluster": (meta["family"].astype(str) + "|" + meta["cluster"].astype(str)).to_numpy(),
        "fam_type": (meta["family"].astype(str) + "|" + meta["type"].astype(str)).to_numpy(),
        "store": meta["store_nbr"].to_numpy(),
    }
    for name, key in peers.items():
        level = _group_agg(own, key, "mean")
        df[f"{name}_level"] = _long(level)
        df[f"rel_{name}"] = _long(own - level)
    return df


def _log_group_totals(df: pd.DataFrame, key) -> pd.DataFrame:
    """log1p of the group's total sales per day (dates x series, broadcast to the group's series).
    Days on which a store was closed (log_sales NaN) do not count. NOT lagged: callers shift."""
    sales = _wide(df, "sales").where(_wide(df, "log_sales").notna())
    return np.log1p(_group_agg(sales, key, "sum"))


def add_group_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """G3, group momentum on log1p(daily group total) for the family chain-wide, the family in the
    city and the store total:
        mom_28 = mean over days d-43..d-16  minus  mean over days d-71..d-44
        mom_7  = mean over days d-22..d-16  minus  mean over days d-43..d-16
    Leakage: the group totals are shifted by H = 16 before any window, so day d reads <= d-16."""
    meta = _series_meta(df)
    groups = {"fam": meta["family"].to_numpy(), "fam_city": _fam_city_key(meta),
              "store": meta["store_nbr"].to_numpy()}
    for name, key in groups.items():
        lt = _log_group_totals(df, key).shift(H)
        m28 = lt.rolling(28, min_periods=7).mean()
        df[f"{name}_mom_28"] = _long(m28 - lt.shift(28).rolling(28, min_periods=7).mean())
        df[f"{name}_mom_7"] = _long(lt.rolling(7, min_periods=3).mean() - m28)
    return df


def add_ly_group_bump(df: pd.DataFrame) -> pd.DataFrame:
    """G4, last year's bump for the group (same construction as ly_week_mean / ly_bump, but on the
    log1p of the family's chain-wide total and of the family-in-city total):
        ly_week_mean = mean over days d-367..d-361 (the same week last year)
        ly_bump      = ly_week_mean minus mean over days d-407..d-380 (the level known 16 days
                       before that week)
    Leakage: the newest day read is d-361, far beyond the 16-day horizon."""
    meta = _series_meta(df)
    for name, key in (("fam", meta["family"].to_numpy()), ("fam_city", _fam_city_key(meta))):
        lt = _log_group_totals(df, key)
        week = lt.shift(361).rolling(7, min_periods=1).mean()
        df[f"{name}_ly_week_mean"] = _long(week)
        df[f"{name}_ly_bump"] = _long(week - lt.shift(364 + H).rolling(28, min_periods=7).mean())
    return df


def add_promo_response(df: pd.DataFrame, window: int = 180, min_days: int = 5) -> pd.DataFrame:
    """G5, promotion response over the `window` days d-195..d-16: mean log sales on days with a
    promotion minus mean log sales on days without one (NaN if either kind has < min_days days),
    per series and pooled over all stores of the family. Leakage: sales and the promotion flags of
    those past days are both shifted by H = 16, so day d reads only days <= d-16."""
    meta = _series_meta(df)
    ls = _wide(df, "log_sales")
    valid = ls.notna()
    promo = (_wide(df, "onpromotion") > 0) & valid
    plain = ~(_wide(df, "onpromotion") > 0) & valid
    x = ls.fillna(0)

    def window_sum(m: pd.DataFrame) -> pd.DataFrame:
        return m.astype("float64").shift(H).rolling(window, min_periods=1).sum()

    s_p, n_p = window_sum(x.where(promo, 0)), window_sum(promo)
    s_q, n_q = window_sum(x.where(plain, 0)), window_sum(plain)

    def response(s_p, n_p, s_q, n_q):
        ok = (n_p >= min_days) & (n_q >= min_days)
        return (s_p / n_p - s_q / n_q).where(ok)

    df["promo_resp_180"] = _long(response(s_p, n_p, s_q, n_q))
    fam = meta["family"].to_numpy()
    df["fam_promo_resp_180"] = _long(response(*(_group_agg(m, fam, "sum") for m in (s_p, n_p, s_q, n_q))))
    return df


V4_FUNCS = {"promo_depth": add_promo_depth, "rel_level": add_relative_level,
            "group_momentum": add_group_momentum, "ly_group_bump": add_ly_group_bump,
            "promo_response": add_promo_response}


def add_v4(df: pd.DataFrame, groups=None) -> pd.DataFrame:
    """Add the v4 candidate groups (default: all of them) to a table that has the v2 columns."""
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    for g in (groups or V4_FUNCS):
        df = V4_FUNCS[g](df)
        df[V4_GROUPS[g]] = df[V4_GROUPS[g]].astype("float32")
    return df


# ------------------------------------------------------------------------------------------------
# Final feature set (decided 2026-12-16 on the 8 training-period windows, regression member only;
# rule: keep a group if the mean of the 3 CV folds improves by >= 0.0005, the mean of the 4
# season-start windows is not worse by > 0.0005, and it wins >= 5 of 8 windows):
#   kept     promo_depth    (CV3 -0.0008, season -0.0007, 7/8 windows better)
#   kept     promo_response (CV3 -0.0010, season -0.0011, 6/8 windows better)
#   rejected rel_level, group_momentum, ly_group_bump
# No v3 feature was dropped: removing any v3 group made CV3 or the season mean worse.
# ------------------------------------------------------------------------------------------------
V4_KEPT = ["promo_depth", "promo_response"]
FEATURES_FINAL = FEATURES_V3 + [c for g in V4_KEPT for c in V4_GROUPS[g]]


def add_final(df: pd.DataFrame) -> pd.DataFrame:
    """Everything FEATURES_FINAL needs on top of the v2 table: the v3 columns and the kept v4 groups."""
    return add_v4(add_v3(df), groups=V4_KEPT)

# Leakage statement for the v3 and kept v4 features (same columns as LEAKAGE_TABLE)
LEAKAGE_TABLE_FINAL = pd.concat([LEAKAGE_TABLE, pd.DataFrame([
    ("promo_run, promo_roll7, promo_vs_usual, ly_promo", "train.csv / test.csv", "yes", "promotions of the same day and earlier days only"),
    ("fam_promo_share", "train.csv / test.csv", "yes", "share of the family's series on promotion that day (same day)"),
    ("fam_yoy_112", "train.csv", "no", "family chain total, 112 days ending 16 days back vs a year earlier (lag >= 16)"),
    ("store_promo_log, fam_promo_log, fam_promo_items_share", "train.csv / test.csv", "yes", "promoted items that day, summed over the store / the family chain-wide"),
    ("promo_chg_7, promo_lag_1, promo_lag_7", "train.csv / test.csv", "yes", "promotions 1 and 7 days earlier (earlier days only)"),
    ("promo_resp_180, fam_promo_resp_180", "train.csv", "no", "sales on promotion vs other days over days d-195..d-16 (lag >= 16)"),
], columns=LEAKAGE_TABLE.columns)], ignore_index=True)
