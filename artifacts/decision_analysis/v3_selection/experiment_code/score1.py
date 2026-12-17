import glob, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
SCH = "SCHOOL AND OFFICE SUPPLIES"
r = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("pred_*.parquet"))])
r = r[r["sales"].notna()]
def rm(p, a): return float(np.sqrt(np.mean((np.log1p(np.clip(p, 0, None)) - np.log1p(a)) ** 2)))
for v in ("v2_old", "v2_new", "v3_old", "v3_new"):   # LightGBM-only blend with the ensemble's relative weights
    r[f"blend_{v}"] = np.expm1((0.25 * np.log1p(r[f"hyb_{v}"]) + 0.30 * np.log1p(r[f"byh_{v}"])) / 0.55)
cols = [f"{m}_{v}" for m in ("reg", "hyb", "byh", "blend") for v in ("v2_old", "v2_new", "v3_old", "v3_new")]
all_ = r.groupby("cutoff").apply(lambda g: pd.Series({c: rm(g[c], g["sales"]) for c in cols}), include_groups=False)
sch = r[r.family == SCH].groupby("cutoff").apply(lambda g: pd.Series({c: rm(g[c], g["sales"]) for c in cols}), include_groups=False)
for name, t in (("ALL SERIES", all_), ("SCHOOL SUPPLIES ONLY", sch)):
    print(name)
    for m in ("reg", "hyb", "byh", "blend"):
        x = t[[f"{m}_{v}" for v in ("v2_old", "v2_new", "v3_old", "v3_new")]].copy()
        x["rule gain"] = x[f"{m}_v2_old"] - x[f"{m}_v2_new"]; x["total gain"] = x[f"{m}_v2_old"] - x[f"{m}_v3_new"]
        print(x.round(4).to_string()); print()
