"""Project-wide constants: paths, split dates and the decisions that every notebook shares.

I keep these in one place so the data split, the forecast horizon and the earthquake window are
identical in data prep, tuning, evaluation and the deployed MLflow model. tracking.split_params
logs the split, the horizon, the earthquake window, the zero-rule days and the feature set version
as parameters of the MLflow runs, so a run can be traced back to these values.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
ZIP_PATH = ROOT / "store-sales-time-series-forecasting.zip"

# --- Split (given by the assignment) -------------------------------------------------------------
TRAIN_START = pd.Timestamp("2013-01-01")
TRAIN_END = pd.Timestamp("2017-07-30")       # last day I may fit on
HOLDOUT_START = pd.Timestamp("2017-07-31")
HOLDOUT_END = pd.Timestamp("2017-08-15")
HORIZON = 16                                  # days, same as the Kaggle forecast horizon

# --- Time series cross-validation ----------------------------------------------------------------
# Expanding window: each fold trains on FIT_START..cutoff and validates on the next 16 days, the
# length of the forecast. Never random k-fold, which would let a model train on days after the
# ones it is validated on. The last fold ends exactly at TRAIN_END, so the holdout is never
# touched. The cutoffs are 16 days apart (TRAIN_END - 16k), which lets one set of out-of-sample
# time series forecasts (models.oos_ts_predictions) serve all folds.
# Three folds are not many. Fold scores differ with a standard deviation of about 0.008 RMSLE, and
# I read every comparison between models against that number before calling a gap real.
CV_CUTOFFS = [pd.Timestamp("2017-06-12"), pd.Timestamp("2017-06-28"), pd.Timestamp("2017-07-14")]

# Rolling-origin backtest for the ensemble and reconciliation (notebooks 07-08): one extra window
# before the CV folds (its errors give the first MinT covariance estimate), the 3 CV folds, and the
# holdout cutoff. The windows are consecutive 16-day blocks, so at each cutoff the errors of all
# earlier windows are already known. Notebook 10 uses the same five windows (80 days) for the
# rolling evaluation and to calibrate the prediction intervals.
BACKTEST_CUTOFFS = [pd.Timestamp("2017-05-27")] + CV_CUTOFFS + [TRAIN_END]

# --- Modelling window ----------------------------------------------------------------------------
# Models are fitted on data from FIT_START onwards (an expanding window that ends at the cutoff;
# the time series model only uses the last 91 days of it). Two years is enough for the yearly
# seasonality and for lag_364, and it skips 2013-2014, when the chain was much smaller and several
# stores did not exist yet. The EDA gave a second reason: about a dozen families have whole months
# without recorded sales, almost all of them until May 2015, and starting in August 2015 keeps
# those gaps out of the training targets.
FIT_START = pd.Timestamp("2015-08-01")

# --- Structural break ----------------------------------------------------------------------------
# Magnitude 7.8 earthquake on 2016-04-16. holidays_events.csv lists "Terremoto Manabi" events up to
# 2016-05-16, and the EDA shows sales back at their normal level by then (national sales peaked at
# about 1.45 times normal, the Manabi stores at +65%). I exclude these days from fitting, because
# their pattern (relief buying) will not repeat in the forecast window. The window is masked in
# data.trainable_mask, in the network's targets (deep.py) and in the sequence models'
# available_mask, and data.holiday_features drops the "Terremoto" events for the same reason.
QUAKE_START = pd.Timestamp("2016-04-16")
QUAKE_END = pd.Timestamp("2016-05-16")

# --- Zero-forecast rule --------------------------------------------------------------------------
# A series that never sold up to the cutoff, or sold nothing in the last INACTIVE_DAYS days before
# it, is forecast as 0. Promotion exception: for an inactive series (not for one that never sold) a
# scheduled promotion lifts the rule from the first forecast day with onpromotion > 0 onwards; the
# days before it stay 0. 01_data_preparation measures both cases on the training period: how often
# an inactive series sells again within 16 days, without and with a promotion scheduled (14.7%
# against 144 of 144). Implemented once in data.zero_forecast_mask and used by every model, the
# sequence models of notebook 11 included. What it still misses is a seasonal series that wakes up
# without a promotion (notebook 12, section 6).
INACTIVE_DAYS = 28

# --- Feature set ---------------------------------------------------------------------------------
# v3 adds campaign / promotion-depth features (known in advance), the family's year-over-year size
# and the response to past promotions: the last four groups of features.FEATURES, 14 features.
# The idea for them came from the holdout errors of the first version (v2), mostly SCHOOL AND
# OFFICE SUPPLIES, but which groups to keep was decided on training-period windows only
# (artifacts/decision_analysis/v3_selection). Because the diagnosis looked at the holdout, the
# holdout is no longer a fully untouched test of this change; the Kaggle test period is.
FEATURE_SET_VERSION = "v3"
SEED = 42

# --- Number of boosting rounds -------------------------------------------------------------------
# Tuning (notebook 04) and models.rounds_by_cv train LightGBM for up to MAX_BOOST_ROUNDS rounds and
# stop when the validation score has not improved for EARLY_STOPPING_ROUNDS rounds. In tuning, the
# rounds are picked on the same folds that are scored, which makes those CV scores slightly
# optimistic. It does so equally for every trial, so the comparison between trials still holds,
# and the holdout is free of it. For a final fit, models.rounds_by_cv returns the mean
# early-stopping iteration over the folds.
MAX_BOOST_ROUNDS = 3000
EARLY_STOPPING_ROUNDS = 100

# --- MLflow --------------------------------------------------------------------------------------
MLFLOW_TRACKING_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
MLFLOW_ARTIFACT_ROOT = (ROOT / "mlruns").as_uri()
EXPERIMENT_PREFIX = "store-sales"
REGISTERED_MODEL_NAME = "store-sales-hybrid"
