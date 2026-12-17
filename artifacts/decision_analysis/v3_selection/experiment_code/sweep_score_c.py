"""Part C table: v2 / v3 (from pred_*.parquet, new zero rule) vs FINAL (sweep_c_*.parquet)."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
SCH = "SCHOOL AND OFFICE SUPPLIES"
SEASON = ["2016-07-30", "2016-08-15", "2017-03-18", "2017-04-03"]; CV = ["2017-06-12", "2017-06-28", "2017-07-14"]
K = ["store_nbr", "family", "date"]
c = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(HERE / "sweep_c_*.parquet")))])
p = pd.concat([pd.read_parquet(HERE / f"pred_{pd.Timestamp(x):%Y%m%d}.parquet") for x in c["cutoff"].unique()])
cols = [f"{m}_{v}_new" for m in ("reg", "hyb", "byh") for v in ("v2", "v3")]
r = c.merge(p[K + cols], on=K, how="left")
assert r["date"].max() <= pd.Timestamp("2017-07-30") and r[cols].notna().all().all()
r = r[r["sales"].notna()]
r = r.rename(columns={f"{m}_{v}_new": f"{m}_{v}" for m in ("reg", "hyb", "byh") for v in ("v2", "v3")})
def blend(h, b): return np.expm1((0.25 * np.log1p(h) + 0.30 * np.log1p(b)) / 0.55)
for v in ("v2", "v3", "final"):
    r[f"blend_{v}"] = blend(r[f"hyb_{v}"], r[f"byh_{v}"])
r["blend_final_noR"] = blend(r["hyb_final"], r["byh_final_noR"])
def rm(p, a): return float(np.sqrt(np.mean((np.log1p(np.clip(p, 0, None)) - np.log1p(a)) ** 2)))
models = [f"{m}_{v}" for m in ("reg", "hyb", "byh", "blend") for v in ("v2", "v3", "final")] + ["byh_final_noR", "blend_final_noR"]
def table(sub):
    t = sub.groupby("cutoff").apply(lambda g: pd.Series({m: rm(g[m], g["sales"]) for m in models}), include_groups=False).T
    t.columns = [x.strftime("%Y-%m-%d") for x in t.columns]
    w = list(t.columns)
    t["cv3"] = t[[x for x in CV if x in w]].mean(axis=1); t["season4"] = t[[x for x in SEASON if x in w]].mean(axis=1)
    t["mean8"] = t[w].mean(axis=1)
    for m in models:   # wins of each model vs the v3 version of the same member
        ref = m.split("_")[0] + "_v3"
        t.loc[m, "wins_vs_v3"] = int((t.loc[m, w] < t.loc[ref, w]).sum())
    return t
print(f"windows: {r['cutoff'].nunique()}")
a = table(r); print("ALL SERIES"); print(a.round(4).to_string()); print()
s = table(r[r["family"] == SCH]); print("SCHOOL AND OFFICE SUPPLIES"); print(s[["cv3", "season4", "mean8", "wins_vs_v3"]].round(4).to_string()); print()
w = [x for x in a.columns if x[:2] == "20"]
d_cv = a.loc["byh_final_noR", "cv3"] - a.loc["byh_final", "cv3"]; d_se = a.loc["byh_final_noR", "season4"] - a.loc["byh_final", "season4"]
dead = not (d_cv >= 0.0003) and not (d_se >= 0.0005)
print(f"r_fam_lift / r_city_lift ablation (horizon model): removing them worsens cv3 by {d_cv:+.4f}, season4 by {d_se:+.4f}, "
      f"with-R wins {int((a.loc['byh_final', w] < a.loc['byh_final_noR', w]).sum())}/{len(w)} -> {'DROP' if dead else 'KEEP'}")
