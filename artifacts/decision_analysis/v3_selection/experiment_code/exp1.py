"""Stage 1: do the campaign features (v3) and the promotion exception to the zero rule help at season starts
inside the training period, without hurting the normal CV folds? usage: exp1.py <cutoff> [<cutoff> ...]"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
from store_sales import features, models, horizon
from store_sales.horizon import HorizonLGBMForecaster
PROJ = Path("<project folder>")  # local path of the project at the time, replaced for the hand-in
best = json.loads((PROJ / "artifacts/best_params.json").read_text())
wj = json.loads((PROJ / "artifacts/ensemble/weights.json").read_text())
params = {**best["params"], "num_threads": 8}
hz_rounds = {int(k): v for k, v in wj["horizon_rounds"].items()}; reg_rounds = wj["regression_rounds"]
t3 = HERE / "table_v3.parquet"
if t3.exists():
    df = pd.read_parquet(t3)
else:
    df = features.add_v3(pd.read_parquet(PROJ / "artifacts/model_table.parquet")); df.to_parquet(t3)
END = pd.Timestamp(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--end" else None
cutoffs = [pd.Timestamp(c) for c in (sys.argv[3:] if END is not None else sys.argv[1:])]
for c in cutoffs:
    out = HERE / f"pred_{c:%Y%m%d}.parquet"
    if out.exists(): print("skip", c.date()); continue
    t0 = time.time()
    train = df[df["date"] <= c].reset_index(drop=True)
    rows = df[(df["date"] > c) & (df["date"] <= c + pd.Timedelta(days=16))].reset_index(drop=True)
    res = rows[["store_nbr", "family", "date", "sales", "onpromotion"]].copy(); res["cutoff"] = c
    ts_oos = models.oos_ts_predictions(train, c)
    for fs, feats, rf in (("v2", features.FEATURES, horizon.R_FEATURES), ("v3", features.FEATURES_V3, horizon.R_FEATURES_V3)):
        reg = models.LGBMForecaster(params, reg_rounds, use_ts=False, features=feats).fit(train, c)
        hyb = models.LGBMForecaster(params, best["num_boost_round"], use_ts=True, features=feats).fit(train, c, ts_oos)
        byh = HorizonLGBMForecaster(params, hz_rounds, reg_rounds, verbose=False, features=feats, r_features=rf).fit(train, c, base=reg)
        for rule in (False, True):
            models.PROMO_WAKES = rule
            for nm, m in (("reg", reg), ("hyb", hyb), ("byh", byh)):
                res[f"{nm}_{fs}_{'new' if rule else 'old'}"] = m.predict(rows)
        models.PROMO_WAKES = False
        print(f"  {c.date()} {fs} done [{time.time() - t0:.0f}s]", flush=True)
    res.to_parquet(out); print("saved", out.name, f"{time.time() - t0:.0f}s", flush=True)
