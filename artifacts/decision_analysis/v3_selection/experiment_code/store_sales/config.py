"""Project-wide constants: paths, split dates and the decisions that every notebook shares.

Keeping these in one place means the data split, the forecast horizon and the earthquake window
are identical in data prep, tuning, evaluation and the deployed MLflow model.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
ZIP_PATH = ROOT / "store-sales-time-series-forecasting.zip"

# --- Split (given by the assignment) -------------------------------------------------------------
TRAIN_START = pd.Timestamp("2013-01-01")
TRAIN_END = pd.Timestamp("2017-07-30")       # last day we may fit on
HOLDOUT_START = pd.Timestamp("2017-07-31")
HOLDOUT_END = pd.Timestamp("2017-08-15")
HORIZON = 16                                  # days, same as the Kaggle forecast horizon

# --- Time series cross-validation ----------------------------------------------------------------
# Expanding window: each fold trains on FIT_START..cutoff and validates on the next 16 days. The
# last fold ends exactly at TRAIN_END, so the holdout is never touched. The cutoffs are 16 days
# apart (TRAIN_END - 16k), which lets one set of out-of-sample time series forecasts serve all folds.
CV_CUTOFFS = [pd.Timestamp("2017-06-12"), pd.Timestamp("2017-06-28"), pd.Timestamp("2017-07-14")]

# Rolling-origin backtest for the ensemble and reconciliation (notebooks 07-08): one extra window
# before the CV folds (its errors give the first MinT covariance estimate), the 3 CV folds, and the
# holdout cutoff. Consecutive 16-day windows, so the errors of earlier windows are known at each cutoff.
BACKTEST_CUTOFFS = [pd.Timestamp("2017-05-27")] + CV_CUTOFFS + [TRAIN_END]

# --- Modelling window ----------------------------------------------------------------------------
# Models are fitted on data from FIT_START onwards (an expanding window that ends at the cutoff).
# Two years is enough for the yearly seasonality and for lag_364, and it skips 2013-2014 when the
# chain was much smaller and several stores did not exist yet.
FIT_START = pd.Timestamp("2015-08-01")

# --- Structural break ----------------------------------------------------------------------------
# Magnitude 7.8 earthquake on 2016-04-16. holidays_events.csv lists "Terremoto Manabi" events up to
# 2016-05-16 and the EDA shows sales back at their normal level by then. These days are excluded
# from fitting, because their pattern (relief buying) will not repeat in the forecast window.
QUAKE_START = pd.Timestamp("2016-04-16")
QUAKE_END = pd.Timestamp("2016-05-16")

# --- Zero-forecast rule --------------------------------------------------------------------------
# A series with no sales in the last INACTIVE_DAYS days before the cutoff is forecast as 0.
# 01_data_preparation measures how often such a series sells again within 16 days.
INACTIVE_DAYS = 28

# --- Feature set ---------------------------------------------------------------------------------
FEATURE_SET_VERSION = "v2"   # v2 adds ly_week_mean / ly_bump
SEED = 42

# --- MLflow --------------------------------------------------------------------------------------
MLFLOW_TRACKING_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
MLFLOW_ARTIFACT_ROOT = (ROOT / "mlruns").as_uri()
EXPERIMENT_PREFIX = "store-sales"
REGISTERED_MODEL_NAME = "store-sales-hybrid"
