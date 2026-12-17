# Store sales forecasting with a hybrid time series model

This is my solution to the "Training Hybrid Time Series Model" assignment, built on the Kaggle
*Store Sales – Time Series Forecasting* data (Corporación Favorita, Ecuador).

The task is to forecast daily sales for 54 stores and 33 product families, 1,782 series in total,
for the next 16 days. The main model is a hybrid of two parts:

1. **A small time series model for each series.** A straight-line trend plus the weekly pattern
   (Fourier terms). It is fitted separately to each of the 1,782 series.
2. **One LightGBM model for all series together.** It learns what the first model gets wrong:
   promotions, holidays, paydays, differences between stores, and how these interact.

The forecast is the sum of the two. On top of that I did the bonus parts: a neural network, an
ensemble of four models, hierarchical reconciliation, a PySpark version of the data pipeline, a
Databricks job, a Kaggle submission, and a comparison with LSTM, N-BEATS and a Temporal Fusion
Transformer. Everything is logged in MLflow.

The two-page summary the assignment asks for (EDA findings, approach, results against the
baseline, limitations and next steps) is `SUMMARY.pdf`.
My handwritten notes, `handwritten_notes.pdf`, work through WAPE, RMSLE and why the hybrid can
beat the time series part alone, on four days of one series from the holdout.
Both PDFs come with the hand-in zip, `LHIND_hybrid_time_series.zip`; they are not in the Git
repository.

## Results in short

All scores are RMSLE (root mean squared log error, lower is better), the metric of the Kaggle
competition. It compares the logarithms of forecast and actual sales, so it measures relative
errors: missing 10 units on a series that sells 20 counts about as much as missing 100 on one
that sells 200.

**How the models were tested:**

- **Cross-validation (CV):** three practice tests just before the holdout. Each one trains on all
  data up to a cutoff (2017-06-12, 06-28 and 07-14) and forecasts the next 16 days. The CV score
  is their average. The model settings, the ensemble weights and the reconciliation method were
  all chosen on CV. Two choices also used earlier training-period windows: the current feature
  set (notebook 12) and the input scaling of the sequence models (notebook 11).
- **Holdout:** the last 16 days of the training data, 2017-07-31 to 08-15. The models never saw
  them, and I used them only to report the final scores, as the assignment requires.

| Model | CV RMSLE | Holdout RMSLE | Holdout WAPE |
| --- | --- | --- | --- |
| Seasonal naive (baseline: repeat last week) | 0.5208 | 0.6170 | 20.7% |
| Time series part only | 0.4116 | 0.5188 | 17.3% |
| LightGBM only | 0.3807 | 0.4054 | 13.1% |
| Hybrid | 0.3793 | 0.4042 | 14.3% |
| LightGBM with one model per forecast day | 0.3776 | 0.4090 | 12.9% |
| Neural network (average of 5 training runs) | 0.3823 | 0.4162 | 13.3% |
| **Final ensemble (deployed)** | **0.3744** | **0.4033** | 13.0% |

WAPE is the total absolute error divided by total sales, an easier number to read in business
terms.

The final ensemble is a weighted average (on the log scale) of four models: the per-day LightGBM
35%, the hybrid 30%, the neural network 30% and plain LightGBM 5%. The weights were chosen on
CV. The ensemble's holdout error is 34.6% below the baseline's; the hybrid alone gets 34.5%.

Late submissions to Kaggle scored **0.37754** for the ensemble and 0.39135 for the hybrid alone
(public leaderboard).

The sequence models from notebook 11 were trained with library defaults, one seed and no tuning
except for the input scaling. None of them beat the hybrid in any window (CV / holdout): TFT
0.3880 / 0.4598, N-BEATSx 0.4121 / 0.4328, N-BEATS 0.3995 / 0.4861, LSTM 0.4230 / 0.5135.
Because they were not tuned, this does not prove such models can't do better. They are a
comparison only, not part of the deployed model.

**An honest note about the holdout.** The current version of the model came out of looking at
the errors of my first version. Two things changed:

- Inactive series are no longer always forecast as zero when they have a promotion coming.
- 14 features were added: 13 about promotions, plus the family's sales compared with a year
  earlier.

I chose these changes using only backtests on the training period. But I only went looking
because of the first version's holdout errors, so the holdout is not a completely untouched test
of the current version. The Kaggle test period is the independent check: the public score went
from 0.37819 (first version) to 0.37754 (current). Notebook 12 shows how the change was chosen,
with the rules, the results and how far that evidence goes.

## How to run it

**Requirements.**

- Python 3.11 or newer. I used 3.14.
- The packages in `requirements.txt`, with pinned versions:

```text
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

On Linux or macOS use `.venv/bin/python`.

**Data.** Download `store-sales-time-series-forecasting.zip` from Kaggle and put it in this
folder. The first notebook unpacks it into `data/`.

**Hardware.**

- The neural networks (notebooks 07, 08 and 11) use a GPU if PyTorch finds one, otherwise the
  CPU. LightGBM always runs on the CPU.
- The saved outputs come from a laptop with an RTX 4070.
- A CPU-only rerun gives exactly the same LightGBM numbers. The network's numbers match to about
  the third decimal, because GPU training is not bit-for-bit repeatable.

**Extra requirements for two notebooks.**

- **Notebook 09 (PySpark)** also needs Java 17 or 21. If `JAVA_HOME` isn't set, the code looks
  for a JDK in `~/.jdks/`.
- **Notebook 11** needs `neuralforecast==3.4.1` (also in `requirements.txt`). I ran it in a
  separate GPU environment. If `transformers` is installed in the same environment, you may need
  `huggingface-hub<1.0`.

Run the notebooks in order. Every notebook keeps its outputs, so you can also just read them
without running anything.

| Notebook | What it does | Run time |
| --- | --- | --- |
| `01_data_preparation` | Joins the six files into one table (store × family × day). Handles missing dates, oil price gaps, holidays, series with no sales, and checks that no feature looks into the future (including a leakage test that rebuilds the features from scrambled future data) | ~3 min |
| `02_eda` | 3.1 Exploratory analysis: trend, weekly and yearly patterns, promotions, holidays, the 2016 earthquake | ~30 s |
| `03_model_building` | 3.2 Baseline, the time series part, LightGBM, and the hybrid | ~7 min |
| `04_tuning` | 3.3 Time series cross-validation, Grid Search vs HyperOpt (random search and TPE) | ~55 min |
| `05_evaluation` | 3.4–3.5 Holdout comparison, error analysis, plots, SHAP feature importance | ~6 min |
| `06_mlflow_deployment` | 3.6 Packages the hybrid as an MLflow model, registers it, loads it back and forecasts from raw data | ~1.5 min |
| `07_deep_learning` | Bonus 2: a neural network in PyTorch, averaged over 5 training runs | ~11 min (GPU) |
| `08_ensemble_reconciliation` | Bonus 4: per-day LightGBM, ensemble weights, MinT reconciliation, final model and Kaggle submission | ~37 min |
| `09_pyspark` | Bonus 1: the same table, features and per-series fits in PySpark, checked against pandas | ~3 min |
| `10_advanced_evaluation` | Extra: backtest over 5 windows, Diebold–Mariano significance tests, bootstrap, prediction intervals | ~30 s |
| `11_sequence_models` | Bonus 2: LSTM, N-BEATS, N-BEATSx and TFT compared with the hybrid on the same windows | ~16 min (GPU) |
| `12_value_added_and_postmortem` | Extra: how much each modelling step added, accuracy by type of demand, and what went wrong with school supplies in the holdout | ~10 s |

All together it takes about 2 h 20 min on a 16-core laptop with a GPU: about 1 h 15 min for
01–06, 50 min for 07–10 and 16 min for 11. Without a GPU, notebook 07 takes about 5.5 hours and
notebook 08 about 1.6 hours.

## How the data is split

- **Training data:** 2013-01-01 to 2017-07-30. The models are fitted on 2015-08-01 onwards; two
  years are enough for the yearly pattern and for the 364-day lag.
- **CV:** three 16-day windows ending 2017-06-28, 07-14 and 07-30. Each one trains on everything
  before it.
- **Backtest for the ensemble and reconciliation:** five 16-day windows in a row, with cutoffs
  from 2017-05-27 to 07-30.
- **Holdout:** 2017-07-31 to 08-15, for the final scores only.
- **Kaggle test period:** 2017-08-16 to 08-31. For the submission, the models are retrained on
  all data up to 08-15.

**No future information.** No model ever reads sales, transactions or the oil price from after
its cutoff.

- In the LightGBM model and the hybrid, every feature built from them looks at least 16 days
  back, so one table works for every forecast day.
- The per-day LightGBM models and the neural network use more recent history, but still only up
  to the cutoff (notebooks 07 and 08).
- Promotions, the calendar and holidays are known in advance (Kaggle gives promotions for the
  test period), so they can be used for the forecast days themselves.

Notebook 01 has a table that goes through every feature, and a test that rebuilds the features
from scrambled future data to show that nothing before the cutoff changes.

## The MLflow model

The registered model is `store-sales-hybrid`. You give it raw rows in the format of Kaggle's
`test.csv` (`id`, `date`, `store_nbr`, `family`, `onpromotion`). It returns the same rows with a
`sales` forecast. All the feature building happens inside the model, which is why it carries the
last 540 days of raw sales history: the longest look-back (the family's sales compared with a
year earlier) reaches 491 days before a forecast day.

```python
import mlflow, pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pyfunc.load_model("models:/store-sales-hybrid@champion")
rows = pd.read_csv("data/test.csv")       # 28,512 rows: 1,782 series x 16 days
forecast = model.predict(rows)            # the same rows plus a `sales` column
forecast[["id", "sales"]].to_csv("submission.csv", index=False)
```

**Pass the whole 16-day batch, not part of it.** Some features are computed across the rows you
pass in:

- how many items the whole store, or the whole family across stores, has on promotion that day;
- promotions on earlier days of the same window;
- the rule for inactive series, which looks for the first promotion day in the window.

A partial batch still runs without an error, but some of its forecasts can be very different from
the full-batch ones. The model does not check for this.

What it's for, and what not:

- **For:** daily units 1 to 16 days ahead for each store × family, e.g. for stock planning.
- **Not for:**
  - single items, since the data is at family level;
  - dates outside the 16 days after its training date (other dates raise an error);
  - new stores or families (a series that never sold is forecast as 0);
  - prices or revenue.
- **Point forecasts only.** The prediction intervals in notebook 10 are not part of the
  registered model.

Versions in the registry:

| Version | Model | Trained up to | Alias |
| --- | --- | --- | --- |
| 1–6 | earlier runs, from before the current version of the model | | |
| 7 | hybrid | 2017-07-30 | (alias moved to 12) |
| 8 | hybrid | 2017-08-15 | first produced `submission_hybrid.csv` (Kaggle 0.39135) |
| 9 | ensemble, from a run that stopped early; replaced by 10 | 2017-07-30 | |
| 10 | final ensemble | 2017-07-30 | `ensemble-holdout-validated` |
| 11 | final ensemble | 2017-08-15 | `champion` (produced `submission.csv`, Kaggle 0.37754) |
| 12 | hybrid, from the last run of notebook 06 | 2017-07-30 | `holdout-validated` |
| 13 | hybrid, retrained to 08-15 in the same run | 2017-08-15 | `hybrid-refit` (same `submission_hybrid.csv` as version 8) |

The name says "hybrid", but the `champion` (version 11) is the ensemble. The hybrid is one of its
four members.

**Rolling back:** point the `champion` alias at another version. For example, version 13 is the
hybrid alone, trained on the same data.

**Where the evidence is:**

- The run behind version 10 holds the holdout metrics, including one score per product family.
- Version 11 is tagged with a link to that run.
- Versions 12 and 13 are tagged with links to the four evaluation runs of notebook 05.

### Opening the MLflow store

The MLflow store is too big for the Git repository. It comes in two zip archives:

- **`LHIND_hybrid_time_series.zip`** (the main archive) has `mlflow.db`: all experiments, runs,
  parameters, metrics and the registry. That's enough to browse the numbers.
- **`LHIND_hybrid_time_series_mlflow_store.zip`** (about 440 MB) has the `mlruns/` folder: the
  plots, CSV files and the saved models themselves. It also has a copy of `mlflow.db`.

To use both:

1. Extract both archives into the same parent folder. Both have the top folder
   `LHIND_hybrid_time_series/`, so `mlruns/` ends up next to this README. Overwriting `mlflow.db`
   and `relocate_mlflow.py` is fine; they are the same files. With a clone of the Git repository,
   copy `mlflow.db` and `mlruns/` from the store archive into the clone instead.
2. Run `python relocate_mlflow.py`. MLflow stores absolute paths, and this script points them to
   wherever you unzipped the project. It keeps a backup as `mlflow.db.bak`. Without this step the
   metrics show, but the plots and models don't open.
3. Run `python -m mlflow ui --backend-store-uri "sqlite:///mlflow.db"` and open
   <http://127.0.0.1:5000>.

Notebook 11 logs one run per sequence model to the experiment `store-sales/sequence-models`, but
registers no model.

The store also contains some extra evidence that `log_handoff_evidence.py` adds after the
notebooks have run:

- links from the registered hybrid to its evaluation runs;
- the per-family breakdown of the ensemble;
- the evidence for choosing the current feature set.

If you rerun all the notebooks, run that script once more afterwards. It doesn't train anything.

## Databricks (bonus 3)

The `databricks/` folder is a Databricks Asset Bundle: a job with two tasks.

1. **`prepare`** reads the raw CSV files from a Unity Catalog volume. It builds the table and
   all 65 features with Spark and writes them to a Delta table. Then it fits the 1,782 per-series
   time series models in parallel with `applyInPandas` and saves their forecasts.
2. **`train_register_forecast`** retrains the ensemble with the settings chosen locally. It
   registers the model in Unity Catalog as `store_sales_forecaster@champion`, loads it back and
   writes the 16-day forecast to a Delta table.

I deployed and ran it on a **Databricks Free Edition** workspace (serverless compute, which runs
on AWS). Preparing took 3.2 minutes and training 1 h 50 min, because serverless compute has no
GPU and the network trains on the CPU.

Compared with the local run:

- **Data and time series part:** the same row counts (3,036,528), and the per-series forecasts
  agree to 2.2e-7.
- **Final forecasts:** close, but not bit-identical. The total for the Kaggle period is 0.14%
  below the local champion, and the RMS difference on the log scale is 0.021. The models are
  retrained on different hardware, and in the cloud the network trains on the CPU. Both change
  the floating-point results a little.

**Azure.** Nothing in the bundle depends on AWS. The bundle also has an `azure_classic` target,
which would run the job on an Azure job cluster (`Standard_D16ds_v5`), but I haven't run it:
the workspace I had was Free Edition.

The job also has a weekly schedule (Mondays 06:00, Ecuador time) for retraining, but it is
paused. There is no monitoring or drift alerting yet.

To deploy it yourself:

```text
databricks auth login --host https://<workspace-url> --profile lhind
databricks schemas create store_sales workspace
databricks volumes create workspace store_sales raw MANAGED
databricks fs cp data/train.csv dbfs:/Volumes/workspace/store_sales/raw/train.csv
   (and the same for test, stores, oil, holidays_events and transactions)

cd databricks
databricks bundle deploy -t dev -p lhind
databricks bundle run    -t dev -p lhind store_sales_pipeline
```

Add `--var deep_seeds=42` to train one network instead of five, which is much faster.

## What's in the folder

```text
01_ ... 12_*.ipynb        the notebooks, with their outputs
SUMMARY.pdf               the two-page summary
handwritten_notes.pdf     my handwritten notes: WAPE, RMSLE and a worked example of the hybrid
src/store_sales/          the shared code (also packaged inside the MLflow model)
  config.py               dates, CV windows, paths, MLflow names
  data.py                 loading, the store x family x day table, holidays, oil, the zero-forecast rule
  features.py             the 65 features and the table showing that none of them sees the future
  models.py               seasonal naive, the time series part, LightGBM and the hybrid
  deep.py                 the neural network and the store/family hierarchy
  horizon.py              LightGBM with one model per forecast day
  ensemble.py             the weighted ensemble and its weight search
  reconcile.py            OLS / WLS / MinT reconciliation
  sequence.py             LSTM, N-BEATS, N-BEATSx and TFT (notebook 11 only)
  spark_pipeline.py       the PySpark version of data.py and features.py
  metrics.py              RMSLE, MAE, WAPE
  pyfunc_model.py         the MLflow model: raw rows in, forecast out
  tracking.py             MLflow experiment names and shared parameters
artifacts/                saved tables, plots, tuned settings and forecasts from the notebooks
databricks/               the Databricks job (databricks.yml and two job notebooks)
mlflow.db                 the MLflow database (mlruns/ is in the second archive)
relocate_mlflow.py        points the MLflow store to the folder it was unzipped to
log_handoff_evidence.py   adds the extra evidence to the MLflow store; trains nothing
requirements.txt          package versions
submission.csv            Kaggle forecast from the final ensemble
submission_hybrid.csv     Kaggle forecast from the hybrid alone
```

The Git repository has the same files except the two PDFs, `mlflow.db`, and a few generated
files under `artifacts/` (prediction tables and a zipped copy of `src/store_sales`). Those are in
the zip.
