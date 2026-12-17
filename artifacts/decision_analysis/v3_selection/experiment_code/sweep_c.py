"""Part C: all three LightGBM members with FEATURES_FINAL, plus the horizon model with R_FEATURES
(without r_fam_lift / r_city_lift) as an ablation. Same protocol as exp1.py.
usage: sweep_c.py <cutoff> [...]  -> sweep_c_<cutoff>.parquet"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
from store_sales import features as F, models, horizon
from store_sales.horizon import HorizonLGBMForecaster
PROJ = Path("<project folder>")  # local path of the project at the time, replaced for the hand-in
best = json.loads((PROJ / "artifacts/best_params.json").read_text())
wj = json.loads((PROJ / "artifacts/ensemble/weights.json").read_text())
params = {**best["params"], "num_threads": 8}
hz_rounds = {int(k): v for k, v in wj["horizon_rounds"].items()}; reg_rounds = wj["regression_rounds"]
models.PROMO_WAKES = True
ALLOWED = {pd.Timestamp(x) for x in ("2016-07-30", "2016-08-15", "2017-03-18", "2017-04-03",
                                     "2017-05-27", "2017-06-12", "2017-06-28", "2017-07-14")}
FINAL = F.FEATURES_FINAL
KEYS = ["store_nbr", "family", "date"]
v4_used = [c for c in FINAL if c in F.V4_FEATURES]
base_cols = ["sales", "log_sales", "onpromotion", "quake_period", "city", "transactions", "oil"]
df = pd.read_parquet(HERE / "table_v3.parquet", columns=list(dict.fromkeys(KEYS + base_cols + [c for c in FINAL if c not in v4_used])))
if v4_used:
    sw = pd.read_parquet(HERE / "sweep_table.parquet", columns=KEYS + v4_used)
    assert (sw[KEYS].values == df[KEYS].values).all()
    for c in v4_used: df[c] = sw[c].to_numpy()
    del sw

for c in [pd.Timestamp(x) for x in sys.argv[1:]]:
    assert c in ALLOWED, c
    out = HERE / f"sweep_c_{c:%Y%m%d}.parquet"
    if out.exists(): print("skip", c.date()); continue
    t0 = time.time(); tm = {}
    train = df[df["date"] <= c].reset_index(drop=True)
    rows = df[(df["date"] > c) & (df["date"] <= c + pd.Timedelta(days=16))].reset_index(drop=True)
    assert rows["date"].max() <= pd.Timestamp("2017-07-30")
    res = rows[KEYS + ["sales", "onpromotion"]].copy(); res["cutoff"] = c
    t = time.time(); reg = models.LGBMForecaster(params, reg_rounds, use_ts=False, features=FINAL).fit(train, c); tm["reg"] = time.time() - t
    res["reg_final"] = reg.predict(rows)
    t = time.time(); ts_oos = models.oos_ts_predictions(train, c)
    hyb = models.LGBMForecaster(params, best["num_boost_round"], use_ts=True, features=FINAL).fit(train, c, ts_oos); tm["hyb"] = time.time() - t
    res["hyb_final"] = hyb.predict(rows); del hyb, ts_oos
    t = time.time(); byh = HorizonLGBMForecaster(params, hz_rounds, reg_rounds, verbose=False, features=FINAL,
                                                 r_features=horizon.R_FEATURES_V3).fit(train, c, base=reg); tm["byh"] = time.time() - t
    res["byh_final"] = byh.predict(rows); del byh
    t = time.time(); byh2 = HorizonLGBMForecaster(params, hz_rounds, reg_rounds, verbose=False, features=FINAL,
                                                  r_features=horizon.R_FEATURES).fit(train, c, base=reg); tm["byh_noR"] = time.time() - t
    res["byh_final_noR"] = byh2.predict(rows); del byh2
    res.to_parquet(out)
    print(f"saved {out.name} {time.time() - t0:.0f}s  " + "  ".join(f"{k} {v:.0f}s" for k, v in tm.items()), flush=True)
