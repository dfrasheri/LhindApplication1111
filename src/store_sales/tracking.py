"""MLflow helpers. I keep one experiment per model family or project stage, named
store-sales/<stage>:

    store-sales/eda                  EDA summary and plots
    store-sales/model-selection      CV comparisons used to design the model (notebook 03), and
                                     the v3-selection-evidence run (how the feature set was chosen)
    store-sales/tuning               Grid Search and HyperOpt trials (notebook 04)
    store-sales/baseline             seasonal naive
    store-sales/ts-fourier           time series model alone
    store-sales/regression-lgbm      LightGBM alone
    store-sales/hybrid               time series + LightGBM on residuals (registered by notebook 06)
    store-sales/deep-learning        neural network, one run per backtest cutoff (notebook 07)
    store-sales/ensemble             ensemble + reconciliation (registered by notebook 08)
    store-sales/pyspark              Spark pipeline equivalence check and timings (notebook 09)
    store-sales/advanced-evaluation  rolling backtest, significance tests, prediction intervals
                                     (notebook 10)
    store-sales/sequence-models      LSTM, N-BEATS, N-BEATSx, TFT comparison, one run per model
                                     (notebook 11)

With one experiment per stage, the runs that should be compared with each other sit in the same
table in the MLflow UI, and runs of another kind do not get mixed in.

Tracking data lives in mlflow.db (SQLite) and artifacts in ./mlruns, both in the project folder.
View it with:  python -m mlflow ui --backend-store-uri "sqlite:///mlflow.db"
"""
from __future__ import annotations

import os

# Two MLflow settings that only change what it prints (a hint message and the progress bar of
# artifact uploads), set before mlflow is imported, hence the noqa marks below. setdefault keeps a
# value that is already in the environment.
# sequence.run_parallel passes MLFLOW_DISABLE_AGENT_HINT on to its worker processes too.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import mlflow  # noqa: E402

from . import config  # noqa: E402


def setup() -> None:
    """Point tracking and the model registry at the same SQLite file (config.MLFLOW_TRACKING_URI),
    so runs and registered models are stored together in mlflow.db."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_registry_uri(config.MLFLOW_TRACKING_URI)


def use_experiment(stage: str) -> str:
    """Create (if needed) and activate the experiment `store-sales/<stage>`; return its id.

    mlflow.set_experiment(name) would also create a missing experiment, but it takes no artifact
    location. I create it myself so that the artifacts of each stage go to mlruns/<stage>, a folder
    I can find by name, instead of a folder named after the numeric experiment id.
    """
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
    """Parameters logged with every run: the data split and the feature set version, plus the
    quake window and the zero rule's INACTIVE_DAYS. If one of these changes, the older runs stay
    recognisable by their values."""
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
