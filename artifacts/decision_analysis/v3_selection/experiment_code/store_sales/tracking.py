"""MLflow helpers. Naming convention: one experiment per model family / stage,

    store-sales/eda               EDA summary and plots
    store-sales/model-selection   CV comparisons used to design the model (notebook 03)
    store-sales/tuning            Grid Search and HyperOpt trials (notebook 04)
    store-sales/baseline          seasonal naive
    store-sales/ts-fourier        time series model alone
    store-sales/regression-lgbm   LightGBM alone
    store-sales/hybrid            time series + LightGBM on residuals (registered versions 1-2)
    store-sales/deep-learning     neural network, one run per backtest cutoff (notebook 07)
    store-sales/ensemble          ensemble + reconciliation, registered versions 3-4 (notebook 08)
    store-sales/pyspark           Spark pipeline equivalence check and timings (notebook 09)

Tracking data lives in mlflow.db (SQLite) and artifacts in ./mlruns.
View it with:  python -m mlflow ui --backend-store-uri "sqlite:///mlflow.db"
"""
from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import mlflow  # noqa: E402

from . import config  # noqa: E402


def setup() -> None:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_registry_uri(config.MLFLOW_TRACKING_URI)


def use_experiment(stage: str) -> str:
    """Create (if needed) and activate the experiment `store-sales/<stage>`; return its id."""
    setup()
    name = f"{config.EXPERIMENT_PREFIX}/{stage}"
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        exp_id = mlflow.create_experiment(name, artifact_location=f"{config.MLFLOW_ARTIFACT_ROOT}/{stage}")
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def split_params() -> dict:
    """Parameters logged with every run: data split and feature set version."""
    return {
        "train_start": str(config.TRAIN_START.date()),
        "fit_start": str(config.FIT_START.date()),
        "train_end": str(config.TRAIN_END.date()),
        "holdout_start": str(config.HOLDOUT_START.date()),
        "holdout_end": str(config.HOLDOUT_END.date()),
        "horizon": config.HORIZON,
        "feature_set_version": config.FEATURE_SET_VERSION,
        "quake_window": f"{config.QUAKE_START.date()}..{config.QUAKE_END.date()}",
        "inactive_days_rule": config.INACTIVE_DAYS,
    }
