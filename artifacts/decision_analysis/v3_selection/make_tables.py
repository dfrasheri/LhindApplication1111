"""Rebuild the v2 -> v3 selection tables from the saved backtest predictions of the selection experiment.

The selection experiment (2026-12-16, 00:55-02:50) wrote one prediction file per training-period window:
  pred_<cutoff>.parquet     stage 1: reg / hyb / byh members x feature set v2 / v3 x zero rule old / new
  sweep_a_<cutoff>.parquet  stage 2: regression member only, one column per feature-group variant
  sweep_c_<cutoff>.parquet  stage 3: the three LightGBM members with the final feature set (+ one ablation)
Those files (about 70 MB) are not part of the hand-in; the code that wrote them is in experiment_code/.
This script turns them into the CSV tables next to it, and checks that every window ends on or before
2017-07-30 (the last training day), so no holdout day is read.

usage:  python make_tables.py <folder with the prediction files>
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
SRC = Path(sys.argv[1])
SCHOOL = "SCHOOL AND OFFICE SUPPLIES"
TRAIN_END = pd.Timestamp("2017-07-30")
WINDOWS = pd.DataFrame([
    ("2016-07-30", "season start", "Sierra (highlands) school season 2016, first half"),
    ("2016-08-15", "season start", "Sierra (highlands) school season 2016, second half"),
    ("2017-03-18", "season start", "Coast school season 2017, first half"),
    ("2017-04-03", "season start", "Coast school season 2017, second half"),
    ("2017-05-27", "regular", "extra regular window (reported, not part of the rule's CV mean)"),
    ("2017-06-12", "CV fold", "CV fold 1"),
    ("2017-06-28", "CV fold", "CV fold 2"),
    ("2017-07-14", "CV fold", "CV fold 3"),
], columns=["cutoff", "role", "description"])
WINDOWS["forecast_from"] = (pd.to_datetime(WINDOWS["cutoff"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
WINDOWS["forecast_to"] = (pd.to_datetime(WINDOWS["cutoff"]) + pd.Timedelta(days=16)).dt.strftime("%Y-%m-%d")
SEASON = WINDOWS.loc[WINDOWS["role"] == "season start", "cutoff"].tolist()
CV = WINDOWS.loc[WINDOWS["role"] == "CV fold", "cutoff"].tolist()
ALL8 = WINDOWS["cutoff"].tolist()


def rmsle(p, a):
    return float(np.sqrt(np.mean((np.log1p(np.clip(p, 0, None)) - np.log1p(a)) ** 2)))


def blend(hyb, byh):
    """LightGBM-only blend with the old ensemble's relative weights (hybrid 0.25, horizon-specific 0.30)."""
    return np.expm1((0.25 * np.log1p(hyb) + 0.30 * np.log1p(byh)) / 0.55)


def load(pattern):
    r = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(SRC / pattern)))])
    assert r["date"].max() <= TRAIN_END, "a selection window reaches into the holdout"
    assert sorted(r["cutoff"].dt.strftime("%Y-%m-%d").unique()) == sorted(ALL8)
    return r[r["sales"].notna()]


def scores(r, cols):
    """RMSLE per window for every column, all series and the school family; wide, windows as columns."""
    out = {}
    for scope, sub in (("all series", r), (SCHOOL, r[r["family"] == SCHOOL])):
        t = sub.groupby("cutoff").apply(lambda g: pd.Series({c: rmsle(g[c], g["sales"]) for c in cols}),
                                        include_groups=False).T
        t.columns = [c.strftime("%Y-%m-%d") for c in t.columns]
        t["cv3_mean"] = t[CV].mean(axis=1)
        t["season4_mean"] = t[SEASON].mean(axis=1)
        t["mean8"] = t[ALL8].mean(axis=1)
        out[scope] = t
    return out


WINDOWS.to_csv(OUT / "selection_windows.csv", index=False)

# --- stage 1: zero-rule exception and the first group of new features (v3) -----------------------------
p = load("pred_*.parquet")
VAR = ["v2_old", "v2_new", "v3_old", "v3_new"]
for v in VAR:
    p[f"blend_{v}"] = blend(p[f"hyb_{v}"], p[f"byh_{v}"])
cols = [f"{m}_{v}" for m in ("reg", "hyb", "byh", "blend") for v in VAR]
s1 = scores(p, cols)
rows = []
for scope, t in s1.items():
    for c in cols:
        m, fs, rule = c.split("_")
        rows.append({"scope": scope, "member": m, "feature_set": fs,
                     "zero_rule": "with promotion exception" if rule == "new" else "old (no exception)",
                     **t.loc[c].round(4).to_dict()})
stage1 = pd.DataFrame(rows)
stage1.to_csv(OUT / "stage1_zero_rule_and_v3.csv", index=False)

# --- stage 2: feature groups added to / removed from v3, regression member only ---------------------------
a = load("sweep_a_*.parquet")
variants = [c for c in a.columns if c == "v2" or c.startswith("v3")]
s2 = scores(a, variants)["all series"]
s2["wins_vs_v3_of_8"] = (s2[ALL8] < s2.loc["v3", ALL8]).sum(axis=1)
dec = []
for v in variants:
    d_cv = s2.loc["v3", "cv3_mean"] - s2.loc[v, "cv3_mean"]         # positive = better than v3
    d_se = s2.loc["v3", "season4_mean"] - s2.loc[v, "season4_mean"]
    wins = int(s2.loc[v, "wins_vs_v3_of_8"])
    if v.startswith("v3+"):
        rule = "add if cv3 gain >= 0.0005 and season4 gain >= -0.0005 and wins >= 5 of 8"
        d = "add" if d_cv >= 0.0005 and d_se >= -0.0005 and wins >= 5 else "reject"
    elif v.startswith("v3-"):
        rule = "drop the group only if removing it worsens neither cv3 by >= 0.0003 nor season4 by >= 0.0005"
        d = "drop" if not (-d_cv >= 0.0003) and not (-d_se >= 0.0005) else "keep"
    else:
        rule, d = "reference", ""
    dec.append({"variant": v, "cv3_gain_vs_v3": round(d_cv, 4), "season4_gain_vs_v3": round(d_se, 4),
                "rule": rule, "decision": d})
stage2 = s2.round(4).reset_index(names="variant").merge(pd.DataFrame(dec), on="variant")
stage2.to_csv(OUT / "stage2_feature_groups.csv", index=False)

# --- stage 3: final feature set vs v2 and v3 (all members, promotion exception on) -----------------------
c = load("sweep_c_*.parquet")
K = ["store_nbr", "family", "date"]
old = pd.concat([pd.read_parquet(SRC / f"pred_{pd.Timestamp(x):%Y%m%d}.parquet") for x in ALL8])
r = c.merge(old[K + [f"{m}_{v}_new" for m in ("reg", "hyb", "byh") for v in ("v2", "v3")]], on=K, how="left")
r = r.rename(columns={f"{m}_{v}_new": f"{m}_{v}" for m in ("reg", "hyb", "byh") for v in ("v2", "v3")})
for v in ("v2", "v3", "final"):
    r[f"blend_{v}"] = blend(r[f"hyb_{v}"], r[f"byh_{v}"])
r["blend_final_noR"] = blend(r["hyb_final"], r["byh_final_noR"])
cols3 = [f"{m}_{v}" for m in ("reg", "hyb", "byh", "blend") for v in ("v2", "v3", "final")] + ["byh_final_noR", "blend_final_noR"]
s3 = scores(r, cols3)
stage3 = pd.concat([t.round(4).reset_index(names="model").assign(scope=scope) for scope, t in s3.items()])
stage3.to_csv(OUT / "stage3_final_vs_v2.csv", index=False)

# --- headline: what the adoption decision rested on ------------------------------------------------------
t1, t3 = s1["all series"], s3["all series"]
head = pd.DataFrame([
    ("stage 1", "v2, old zero rule", "blend_v2_old", t1),
    ("stage 1", "v2, promotion exception", "blend_v2_new", t1),
    ("stage 1", "v3, promotion exception", "blend_v3_new", t1),
    ("stage 3", "final (v3 + promo depth + promo response), promotion exception", "blend_final", t3),
], columns=["stage", "variant", "col", "t"])
head = pd.DataFrame([{"stage": s, "variant": v, **t.loc[col, SEASON + ["season4_mean"] + CV + ["cv3_mean", "2017-05-27"]].round(4).to_dict()}
                     for s, v, col, t in head.itertuples(index=False)])
head.to_csv(OUT / "headline.csv", index=False)

pd.set_option("display.width", 250)
print(head.to_string(index=False))
print()
print(stage2[["variant", "cv3_mean", "season4_mean", "wins_vs_v3_of_8", "cv3_gain_vs_v3", "season4_gain_vs_v3", "decision"]].to_string(index=False))
