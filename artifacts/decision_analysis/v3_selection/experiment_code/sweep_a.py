"""Part A: regression member only (120 rounds), one fit per feature variant and cutoff.
usage: sweep_a.py <cutoff> [<cutoff> ...]   -> sweep_a_<cutoff>.parquet (one column per variant)"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
from store_sales import features as F, models
PROJ = Path("<project folder>")  # local path of the project at the time, replaced for the hand-in
best = json.loads((PROJ / "artifacts/best_params.json").read_text())
wj = json.loads((PROJ / "artifacts/ensemble/weights.json").read_text())
params = {**best["params"], "num_threads": 8}
reg_rounds = wj["regression_rounds"]
models.PROMO_WAKES = True
ALLOWED = {pd.Timestamp(x) for x in ("2016-07-30", "2016-08-15", "2017-03-18", "2017-04-03",
                                     "2017-05-27", "2017-06-12", "2017-06-28", "2017-07-14")}

V3 = F.FEATURES_V3
ABL = {"campaign": ["promo_run", "promo_roll7", "fam_promo_share", "promo_vs_usual"],
       "ly_promo": ["ly_promo"], "fam_yoy": ["fam_yoy_112"]}
VARIANTS = {"v3": V3, "v2": F.FEATURES}
VARIANTS.update({f"v3-{k}": [c for c in V3 if c not in v] for k, v in ABL.items()})
VARIANTS.update({f"v3+{g}": V3 + cols for g, cols in F.V4_GROUPS.items()})

KEYS = ["store_nbr", "family", "date"]
BASE = ["sales", "log_sales", "onpromotion", "quake_period"]
need = list(dict.fromkeys(KEYS + BASE + V3))
df = pd.read_parquet(HERE / "table_v3.parquet", columns=need)
sw = pd.read_parquet(HERE / "sweep_table.parquet")
assert (sw[KEYS].values == df[KEYS].values).all()
for c in F.V4_FEATURES:
    df[c] = sw[c].to_numpy()
del sw

for c in [pd.Timestamp(x) for x in sys.argv[1:]]:
    assert c in ALLOWED, c
    out = HERE / f"sweep_a_{c:%Y%m%d}.parquet"
    t0 = time.time()
    train = df[df["date"] <= c].reset_index(drop=True)
    rows = df[(df["date"] > c) & (df["date"] <= c + pd.Timedelta(days=16))].reset_index(drop=True)
    assert rows["date"].max() <= pd.Timestamp("2017-07-30")
    res = rows[KEYS + ["sales", "onpromotion"]].copy(); res["cutoff"] = c
    if out.exists():
        res = pd.read_parquet(out)
    for name, feats in VARIANTS.items():
        if name in res.columns: continue
        t1 = time.time()
        m = models.LGBMForecaster(params, reg_rounds, use_ts=False, features=feats).fit(train, c)
        res[name] = m.predict(rows)
        res.to_parquet(out)
        print(f"  {c.date()} {name:22s} {len(feats)} feats  fit+predict {time.time() - t1:.0f}s", flush=True)
    print("saved", out.name, f"{time.time() - t0:.0f}s", flush=True)
