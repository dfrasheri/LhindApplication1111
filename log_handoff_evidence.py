"""Add the hand-off evidence to the MLflow store: links between runs, the ensemble's per-family breakdown
and the v2 -> v3 selection evidence.

Run it after notebooks 01-12 (it reads their saved outputs; it trains nothing and changes no model):

    python log_handoff_evidence.py

What it does (every step can be run again; nothing is logged twice):
1. Registered hybrid (aliases `holdout-validated` and `hybrid-refit`): tags each version's run with the ids of
   the four notebook 05 runs (baseline, time series only, regression only, hybrid) that hold the holdout
   metrics, including RMSLE for all 33 families (`rmsle_family_*`). The same ids go to `linked_runs.json`.
2. Evaluated ensemble (alias `ensemble-holdout-validated`): logs `evaluation/ensemble_by_family.csv` (RMSLE, WAPE,
   bias and units per family for the ensemble and its four members on the holdout) and the ensemble's
   `rmsle_family_*` metrics, named as in notebook 05. The `champion` run (trained to 2017-08-15, no holdout)
   gets a tag pointing to it. The CSV is also written to artifacts/ensemble/.
3. store-sales/model-selection: a run `v3-selection-evidence` with artifacts/decision_analysis/ (notebook 12's
   outputs and the selection tables in v3_selection/) and the headline selection scores as metrics.

Every run it touches gets a tag `handoff_backfill` that says what was added afterwards and by this script.
"""
import json
import re
import sys
from datetime import date
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from store_sales import config, metrics  # noqa: E402
from store_sales.ensemble import combine  # noqa: E402

mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
client = MlflowClient()
MODEL = config.REGISTERED_MODEL_NAME
STAMP = f"added {date.today()} by log_handoff_evidence.py, after the run"


def latest_run(experiment: str, run_name: str, before_ms: int | None = None):
    exp = client.get_experiment_by_name(f"store-sales/{experiment}")
    filt = f"attributes.run_name = '{run_name}'"
    if before_ms is not None:
        filt += f" and attributes.start_time <= {before_ms}"
    runs = client.search_runs([exp.experiment_id], filt, order_by=["attributes.start_time DESC"], max_results=1)
    return runs[0] if runs else None


def has_artifact(run_id: str, path: str) -> bool:
    folder, _, name = path.rpartition("/")
    return any(a.path == path for a in client.list_artifacts(run_id, folder or None))


def note(run_id: str, what: str):
    old = client.get_run(run_id).data.tags.get("handoff_backfill", "")
    if what not in old:
        client.set_tag(run_id, "handoff_backfill", (old + "; " if old else "") + f"{what} ({STAMP})")


def family_metric(name: str) -> str:        # same naming as notebook 05
    return "rmsle_family_" + re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").lower()


# --- 1. registered hybrid -> notebook 05 evaluation runs ------------------------------------------------------
EVAL = {"seasonal naive": "baseline", "time series only": "ts-fourier",
        "regression only": "regression-lgbm", "hybrid": "hybrid"}
for alias in ("holdout-validated", "hybrid-refit"):
    mv = client.get_model_version_by_alias(MODEL, alias)
    reg_run = client.get_run(mv.run_id)
    links = {}
    for model, exp in EVAL.items():
        r = latest_run(exp, f"{exp}-holdout", before_ms=reg_run.info.start_time)
        fam = [k for k in r.data.metrics if k.startswith("rmsle_family_")]
        assert len(fam) == 33, (exp, len(fam))
        links[model] = {"run_id": r.info.run_id, "experiment": f"store-sales/{exp}",
                        "holdout_rmsle": round(r.data.metrics["holdout_rmsle"], 4), "family_metrics": len(fam)}
        client.set_tag(mv.run_id, f"evaluation_run.{exp}", r.info.run_id)
    if alias == "holdout-validated":     # the registered model and notebook 05's hybrid run must agree
        assert abs(reg_run.data.metrics["holdout_rmsle"] - links["hybrid"]["holdout_rmsle"]) < 1e-4
    client.set_model_version_tag(MODEL, mv.version, "evaluation_runs",
                                 ", ".join(f"{m}: {v['run_id']}" for m, v in links.items()))
    if not has_artifact(mv.run_id, "linked_runs.json"):
        client.log_dict(mv.run_id, {"note": "Holdout evaluation of the four required models (notebook 05). "
                                            "Each run holds holdout_* metrics and rmsle_family_* for all 33 families, "
                                            "by store type and by horizon day.", "runs": links}, "linked_runs.json")
    note(mv.run_id, "tags evaluation_run.* and linked_runs.json")
    print(f"1. version {mv.version} (@{alias}) -> " + ", ".join(f"{m} {v['run_id'][:8]}" for m, v in links.items()))

# --- 2. per-family breakdown of the evaluated ensemble ------------------------------------------------------
w = json.loads((ROOT / "artifacts/ensemble/weights.json").read_text())
assert w["reconciliation"] == "bottom-up"
bt = pd.read_parquet(ROOT / "artifacts/ensemble/backtest_predictions.parquet")
hold = bt[bt["cutoff"] == config.TRAIN_END].copy()
assert hold["date"].min() == config.HOLDOUT_START and hold["date"].max() == config.HOLDOUT_END and len(hold) == 28512
MEMBERS = ["hybrid", "regression", "by_horizon", "deep"]
hold["ensemble"] = combine({m: hold[m].to_numpy(float) for m in MEMBERS}, w["weights"])
ref = pd.read_csv(ROOT / "artifacts/ensemble/holdout_comparison.csv", index_col=0)
assert abs(metrics.rmsle(hold["sales"], hold["ensemble"]) - ref.loc["ensemble", "rmsle"]) < 1e-6

rows = []
for fam_name, g in hold.groupby("family", observed=True):
    for m in ["ensemble"] + MEMBERS:
        rows.append({"family": fam_name, "model": m, "rmsle": metrics.rmsle(g["sales"], g[m]),
                     "wape": metrics.wape(g["sales"], g[m]) if g["sales"].sum() > 0 else np.nan,
                     "bias": g[m].sum() / g["sales"].sum() - 1 if g["sales"].sum() > 0 else np.nan,
                     "actual_units": g["sales"].sum(), "forecast_units": g[m].sum()})
by_fam = pd.DataFrame(rows).sort_values(["model", "rmsle"], ascending=[True, False])
out_csv = ROOT / "artifacts/ensemble/ensemble_by_family.csv"
by_fam.round(6).to_csv(out_csv, index=False)

ens = client.get_model_version_by_alias(MODEL, "ensemble-holdout-validated")
assert abs(client.get_run(ens.run_id).data.metrics["holdout_rmsle"] - ref.loc["ensemble", "rmsle"]) < 1e-6
if not has_artifact(ens.run_id, "evaluation/ensemble_by_family.csv"):
    client.log_artifact(ens.run_id, str(out_csv), "evaluation")
e = by_fam[by_fam["model"] == "ensemble"]
have = client.get_run(ens.run_id).data.metrics
for fam_name, v in zip(e["family"], e["rmsle"]):
    if family_metric(fam_name) not in have:
        client.log_metric(ens.run_id, family_metric(fam_name), float(v))
note(ens.run_id, "evaluation/ensemble_by_family.csv and rmsle_family_* metrics")
champ = client.get_model_version_by_alias(MODEL, "champion")
client.set_tag(champ.run_id, "holdout_evaluation_run", ens.run_id)
client.set_model_version_tag(MODEL, champ.version, "holdout_evaluation",
                             f"version {ens.version} (same model trained to 2017-07-30), run {ens.run_id}")
note(champ.run_id, "tag holdout_evaluation_run")
print(f"2. ensemble by family -> version {ens.version} run {ens.run_id[:8]}; champion version {champ.version} linked")

# --- 3. v2 -> v3 selection evidence and notebook 12's outputs ------------------------------------------------
DA = ROOT / "artifacts/decision_analysis"
sel = DA / "v3_selection"
exp = client.get_experiment_by_name("store-sales/model-selection")
found = client.search_runs([exp.experiment_id], "attributes.run_name = 'v3-selection-evidence'", max_results=1)
if found:
    run_id = found[0].info.run_id
else:
    head = pd.read_csv(sel / "headline.csv")
    with mlflow.start_run(experiment_id=exp.experiment_id, run_name="v3-selection-evidence") as run:
        run_id = run.info.run_id
        mlflow.set_tag("mlflow.note.content",
                       "Evidence for the v2 -> v3 change (zero-rule promotion exception + 14 features), chosen on 8 "
                       "training-period windows ending on or before 2017-07-30. The holdout prompted the change, so it "
                       "is not a fully untouched test of it; see the project README. Logged afterwards from the saved "
                       "experiment outputs; the experiment itself ran on 2026-12-16.")
        mlflow.log_params({"windows_season_start": "2016-07-30, 2016-08-15, 2017-03-18, 2017-04-03",
                           "windows_cv": "2017-06-12, 2017-06-28, 2017-07-14", "window_extra": "2017-05-27",
                           "rule_stage1": "adopt if season4 improves and cv3 does not worsen",
                           "rule_stage2_add": "cv3 gain >= 0.0005, season4 gain >= -0.0005, wins >= 5 of 8",
                           "rule_stage2_drop": "drop only if cv3 worsens < 0.0003 and season4 worsens < 0.0005",
                           "compared_model": "LightGBM blend: hybrid 0.25 + horizon-specific 0.30 (log scale)"})
        for i, tag in enumerate(["v2_old_rule", "v2_exception", "v3_exception", "final_exception"]):
            mlflow.log_metrics({f"{tag}_cv3": float(head.loc[i, "cv3_mean"]),
                                f"{tag}_season4": float(head.loc[i, "season4_mean"])})
        mlflow.log_artifacts(str(DA), "decision_analysis")
note(run_id, "run created from artifacts/decision_analysis")
print(f"3. selection evidence -> store-sales/model-selection run {run_id}")
