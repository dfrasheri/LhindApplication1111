"""Build sweep_table.parquet (keys + v4 candidate columns) and run the leakage checks.

Check 1 (truncation test, all v4 + v3 features): scramble sales after day X and promotions after
day X+16, recompute; every feature on rows with date <= X+16 must be unchanged.
Check 2 (raw recomputation): for random rows, recompute four sales-based features directly from
the raw long table restricted to dates <= row date - 16 and compare."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
from store_sales import features as F

t0 = time.time()
RAW = ["store_nbr", "family", "date", "city", "type", "cluster", "sales", "log_sales", "onpromotion"]
raw = pd.read_parquet(HERE / "table_v3.parquet", columns=RAW + ["log_onpromotion"] + F.NEW_FEATURES)
base = raw[RAW].copy()
v4 = F.add_v4(base.copy())
assert (v4[["store_nbr", "family", "date"]].values == raw[["store_nbr", "family", "date"]].values).all()
print(f"built v4 [{time.time()-t0:.0f}s]", flush=True)

# --- check 1: truncation test -------------------------------------------------------------------
rng = np.random.default_rng(0)
for X in (pd.Timestamp("2016-07-30"), pd.Timestamp("2017-03-18")):
    s = base.copy()
    late_s = (s["date"] > X).to_numpy()
    late_p = (s["date"] > X + pd.Timedelta(days=16)).to_numpy()
    fac = rng.uniform(0, 5, late_s.sum())
    s.loc[late_s, "sales"] = s.loc[late_s, "sales"] * fac
    s.loc[late_s, "log_sales"] = np.log1p(s.loc[late_s, "sales"]).astype("float32")
    s.loc[late_p, "onpromotion"] = rng.integers(0, 50, late_p.sum()).astype("float32")
    t = F.add_v4(s.copy())
    keep = (t["date"] <= X + pd.Timedelta(days=16)).to_numpy()
    for c in F.V4_FEATURES:
        a, b = v4.loc[keep, c].to_numpy(), t.loc[keep, c].to_numpy()
        assert np.array_equal(a, b, equal_nan=True), (X, c)
    # the v3 features too (add_v3 needs log_onpromotion)
    s["log_onpromotion"] = np.log1p(s["onpromotion"]).astype("float32")
    t3 = F.add_v3(s.copy())
    for c in F.NEW_FEATURES:
        a, b = raw.loc[keep, c].to_numpy(), t3.loc[keep, c].to_numpy()
        assert np.allclose(a, b, equal_nan=True, rtol=1e-6, atol=1e-6), (X, c)
    # and confirm the scrambling does change the later rows (the test has teeth)
    later = (t["date"] > X + pd.Timedelta(days=16)).to_numpy()
    changed = [c for c in F.V4_FEATURES if not np.array_equal(v4.loc[later, c].to_numpy(), t.loc[later, c].to_numpy(), equal_nan=True)]
    print(f"truncation test X={X.date()}: all {len(F.V4_FEATURES)} v4 + {len(F.NEW_FEATURES)} v3 features unchanged on rows <= X+16; "
          f"{len(changed)}/{len(F.V4_FEATURES)} v4 features change on later rows [{time.time()-t0:.0f}s]", flush=True)
    del s, t, t3

# --- check 2: recompute from raw data restricted to dates <= d - 16 -------------------------------
def close(a, b): return (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-4
rows = v4[(v4["date"] >= "2016-01-01") & (v4["date"] <= "2017-07-30")].sample(25, random_state=1)
D = pd.Timedelta
for _, r in rows.iterrows():
    d = r["date"]
    past = raw[raw["date"] <= d - D(days=16)]                       # the only data the feature may see
    # fam_city_level: mean over same-family stores in the city of their 28-day mean log sales (d-43..d-16)
    w = past[(past["family"] == r["family"]) & (past["city"] == r["city"]) & (past["date"] >= d - D(days=43))]
    val = w.groupby("store_nbr")["log_sales"].mean().mean()
    assert close(val, r["fam_city_level"]), ("fam_city_level", r["store_nbr"], r["family"], d, val, r["fam_city_level"])
    # fam_mom_28: log1p chain total of the family per day, mean d-43..d-16 minus mean d-71..d-44
    w = past[(past["family"] == r["family"]) & (past["date"] >= d - D(days=71))]
    tot = np.log1p(w[w["log_sales"].notna()].groupby("date")["sales"].sum())
    val = tot[tot.index >= d - D(days=43)].mean() - tot[tot.index < d - D(days=43)].mean()
    assert close(val, r["fam_mom_28"]), ("fam_mom_28", d, val, r["fam_mom_28"])
    # promo_resp_180: series' mean log sales on promotion days minus other days, d-195..d-16
    w = past[(past["store_nbr"] == r["store_nbr"]) & (past["family"] == r["family"]) & (past["date"] >= d - D(days=195))]
    w = w[w["log_sales"].notna()]
    p, q = w[w["onpromotion"] > 0]["log_sales"], w[w["onpromotion"] <= 0]["log_sales"]
    val = p.mean() - q.mean() if len(p) >= 5 and len(q) >= 5 else np.nan
    assert close(val, r["promo_resp_180"]), ("promo_resp_180", d, val, r["promo_resp_180"])
    # fam_ly_bump: chain-total week d-367..d-361 minus the level d-407..d-380
    w = past[(past["family"] == r["family"]) & (past["date"] >= d - D(days=407)) & (past["date"] <= d - D(days=361))]
    tot = np.log1p(w[w["log_sales"].notna()].groupby("date")["sales"].sum())
    val = tot[tot.index >= d - D(days=367)].mean() - tot[tot.index <= d - D(days=380)].mean()
    assert close(val, r["fam_ly_bump"]), ("fam_ly_bump", d, val, r["fam_ly_bump"])
print(f"raw recomputation: fam_city_level, fam_mom_28, promo_resp_180, fam_ly_bump match on 25 random rows [{time.time()-t0:.0f}s]")

out = v4[["store_nbr", "family", "date"] + F.V4_FEATURES]
out.to_parquet(HERE / "sweep_table.parquet")
print(out[F.V4_FEATURES].describe().T[["count", "mean", "std", "min", "max"]].round(3).to_string())
print("saved sweep_table.parquet", f"{(HERE / 'sweep_table.parquet').stat().st_size/1e6:.0f} MB", f"[{time.time()-t0:.0f}s]")
