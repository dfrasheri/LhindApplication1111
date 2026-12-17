"""Part A table + Part B decision rule. Reads sweep_a_*.parquet (all dates <= 2017-07-30)."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
SCH = "SCHOOL AND OFFICE SUPPLIES"
SEASON = [pd.Timestamp(x) for x in ("2016-07-30", "2016-08-15", "2017-03-18", "2017-04-03")]
CV = [pd.Timestamp(x) for x in ("2017-06-12", "2017-06-28", "2017-07-14")]
r = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(HERE / "sweep_a_*.parquet")))])
assert r["date"].max() <= pd.Timestamp("2017-07-30")
r = r[r["sales"].notna()]
variants = [c for c in r.columns if c == "v2" or c.startswith("v3")]
variants = [v for v in variants if r.groupby("cutoff")[v].apply(lambda s: s.notna().all()).all()]
def rm(p, a): return float(np.sqrt(np.mean((np.log1p(np.clip(p, 0, None)) - np.log1p(a)) ** 2)))

def table(sub):
    t = sub.groupby("cutoff").apply(lambda g: pd.Series({v: rm(g[v], g["sales"]) for v in variants}), include_groups=False).T
    t.columns = [c.strftime("%Y-%m-%d") for c in t.columns]
    cv = [c.strftime("%Y-%m-%d") for c in CV if c.strftime("%Y-%m-%d") in t.columns]
    se = [c.strftime("%Y-%m-%d") for c in SEASON if c.strftime("%Y-%m-%d") in t.columns]
    w = list(t.columns)
    t["cv3"] = t[cv].mean(axis=1); t["season4"] = t[se].mean(axis=1)
    t["wins"] = (t[w] < t.loc["v3", w]).sum(axis=1)
    return t

all_, sch = table(r), table(r[r["family"] == SCH])
print(f"windows: {len(r['cutoff'].unique())}")
print("RMSLE, ALL SERIES"); print(all_.round(4).to_string()); print()
print("SCHOOL AND OFFICE SUPPLIES: cv3 / season4 / wins")
print(sch[["cv3", "season4", "wins"]].round(4).to_string()); print()

print("DECISION (Part B) — deltas vs v3, positive = better than v3")
b = all_.loc["v3"]
for v in variants:
    if v in ("v3", "v2"): continue
    d_cv, d_se, wins = b["cv3"] - all_.loc[v, "cv3"], b["season4"] - all_.loc[v, "season4"], int(all_.loc[v, "wins"])
    if v.startswith("v3+"):
        keep = d_cv >= 0.0005 and d_se >= -0.0005 and wins >= 5
        print(f"  {v:22s} cv3 gain {d_cv:+.4f}  season4 gain {d_se:+.4f}  wins {wins}/8  -> {'KEEP' if keep else 'reject'}")
    else:   # ablation: removing the group; worsening = -gain
        dead = not (-d_cv >= 0.0003) and not (-d_se >= 0.0005)
        print(f"  {v:22s} removing: cv3 worse by {-d_cv:+.4f}  season4 worse by {-d_se:+.4f}  wins {wins}/8  -> {'DROP (dead weight)' if dead else 'keep group'}")
