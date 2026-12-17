"""Sequence deep learning models (LSTM, N-BEATS, N-BEATSx, Temporal Fusion Transformer) with
Nixtla's neuralforecast, for the comparison in notebook 11. They are not part of the ensemble or
the registered model.

Why they are in the project at all. Bonus 2 of the brief asks for a deep learning model, "for
example LSTM, Temporal Fusion Transformer or NBEATS". My own network (deep.py, notebook 07) is a
feed-forward MLP, so I also ran the model families the brief names, on exactly the same rows as
the other models. Most of this module is there to keep that comparison fair: the same fitting
window, the same training rows, the same zero rule and post-processing, and nothing from after
the cutoff.

How it came out. All four lost to the hybrid and to the feed-forward network in every window, and
all four beat the seasonal naive baseline in every window. CV / holdout RMSLE: TFT 0.3880 / 0.4598,
N-BEATS 0.3995 / 0.4861, N-BEATSx 0.4121 / 0.4328, LSTM 0.4230 / 0.5135, against 0.3793 / 0.4042
for the hybrid. So none of them went any further. They ran with one seed, library default sizes
and no tuning beyond the scaler, so this does not show that such models cannot do better here.
My reading of why they lose: LightGBM gets the signal ready-made as features (lags, last year,
promotion campaigns and responses, family aggregates over two years), while these models see 56
days per series and have to learn the rest.

Each model is one global network for all series, fitted at one cutoff c on log1p(sales) up to c and
forecasting the 16 days after c in one shot (multi-output), the same direct strategy as deep.py.
Inputs:

    * past log1p(sales) over an input window (all models);
    * known-in-advance inputs on the input window and on the 16 target days (LSTM, N-BEATSx, TFT):
      promotions, calendar and holiday flags, the "known in advance = yes" rows of
      features.LEAKAGE_TABLE. Never oil, transactions or sales after c;
    * static one-hot family and store type (TFT only; its API takes continuous static columns
      only).
N-BEATS sees past sales only, as in its original form, so next to N-BEATSx it shows what the
known-in-advance inputs add. They paid off on the holdout, where N-BEATSx is 0.0533 better because
of the national holiday in that window, and not on average over the CV folds.

Training targets follow data.trainable_mask, as for the other models: series forecast as 0 at the
cutoff (never sold, or inactive) are left out of training, and days before a series' first sale,
days with no sales record (25 December, a whole store closed) and the earthquake window get
available_mask = 0, which leaves them out of the loss and of the scaler statistics (they still
appear in input windows, as 0). Forecasts are made for every series; the zero-forecast rule then
sets the excluded series to 0, except from the first promotion day of an inactive series
(data.zero_forecast_mask).

Early stopping keeps the best weights: the weights at the validation check with the lowest loss are
restored before forecasting (as in notebook 07). Lightning's early stopping on its own only stops
the run, and the forecasts would then use the weights of the last check instead of the best one.
_best_weights_callback puts the best ones back, so these networks are treated like the one in
deep.py.
"""
from __future__ import annotations

import os
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import series_status, zero_forecast_mask

H = config.HORIZON
KEYS = ["store_nbr", "family", "date"]
MODELS = ["LSTM", "NBEATS", "NBEATSx", "TFT"]
SCALERS = ["robust", "standard", "identity"]

HOLIDAY_COLS = ["day_off", "hol_national", "hol_regional", "hol_local", "hol_bridge",
                "hol_additional", "event", "workday"]
# Known in advance on every day, including the 16 forecast days (see features.LEAKAGE_TABLE).
# Unlike deep.py, the weekday and month go in as sine/cosine pairs, and day_off is included.
FUTR_COLS = ["log_onpromotion", "dow_sin", "dow_cos", "dom", "payday", "month_sin", "month_cos"] + HOLIDAY_COLS

# Settings, all fixed before the holdout was scored. They are library defaults except where a
# comment says otherwise, and the scaler is the only setting I compared (see select_scaler). Nothing
# was chosen on the CV folds or the holdout.
SETTINGS = {
    "history_start": str(config.FIT_START.date()),   # same fitting window as the other models
    "input_size": 56,               # 8 weeks per window, as the network in deep.py
    "loss": "MSE on log1p(sales)",  # = RMSLE objective
    # The scaler needs a few words, because it is the one setting I compared. The library's scaler
    # normalises each input window of each series and scales the known-in-advance inputs with it:
    # a flag that is 1 on one day of a 56-day window becomes 11.2 under 'robust' and 7.4 under
    # 'standard'. That could hurt exactly the models that use those inputs. The scaler is
    # therefore chosen per model by select_scaler ('identity' = no scaling; y is already log1p).
    # These are starting values, not the final choice: notebook 11 reruns select_scaler and uses
    # its result. In the executed run it picked 'standard' for LSTM (0.2240 against 0.2304 for
    # 'identity'); the other three match the values here.
    "scaler_type": {"LSTM": "identity", "NBEATS": "identity", "NBEATSx": "identity", "TFT": "robust"},
    # deep.py validates on the same 16 days
    "val_size": H,                  # early stopping on the last 16 days up to the cutoff
    "val_check_steps": 50,          # validation every 50 steps ...
    "early_stop_patience": 5,       # ... stop after 5 checks with no gain; best weights restored
    # Step cap from the smoke test timing: 0.02-0.03 s per step for LSTM / N-BEATS(x), 0.18 s for
    # TFT alone, 0.47 s with three fits sharing the GPU. Early stopping normally ends a fit much
    # sooner (350 to 1,700 steps in notebook 11), so the cap is only a guard.
    "max_steps": 3000,
    # Windows per training step: library defaults, except TFT. Its default of 1024 needs 7.5 GB and
    # 1.7 s per step on the 8 GB GPU, which leaves no room for parallel fits.
    "windows_batch_size": {"LSTM": 128, "NBEATS": 1024, "NBEATSx": 1024, "TFT": 256},
    # one seed per model; deep.py averages five
    "seed": config.SEED,
}
# Lightning's working folder. Logger and checkpoints are switched off, so normally nothing is
# written; I keep it outside the project anyway. Workers started by run_parallel inherit it.
SCRATCH = Path(os.environ.get("STORE_SALES_LIGHTNING_DIR", Path(tempfile.gettempdir()) / "store_sales_lightning"))


# ------------------------------------------------------------------------------------------------
# Data in neuralforecast's long format
# ------------------------------------------------------------------------------------------------
def long_format(table: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """unique_id ("store_family"), ds, y = log1p(sales), available_mask and the known-in-advance
    inputs, one row per series and day in [start, end] (the table already has every day of every
    series). y is 0 on days with no sales record; available_mask is what tells the library to
    ignore them and the earthquake window."""
    d = table[table["date"].between(start, end)]
    out = pd.DataFrame({
        "unique_id": d["store_nbr"].astype(str) + "_" + d["family"],
        "ds": d["date"],
        "store_nbr": d["store_nbr"], "family": d["family"],
        "y": d["log_sales"].fillna(0).astype("float32"),
        "available_mask": (d["log_sales"].notna() & (d["quake_period"] == 0)).astype("float32"),
        "log_onpromotion": d["log_onpromotion"].astype("float32"),
        "dow_sin": np.sin(2 * np.pi * d["dow"] / 7), "dow_cos": np.cos(2 * np.pi * d["dow"] / 7),
        "dom": d["day"] / 31, "payday": d["payday"],
        "month_sin": np.sin(2 * np.pi * d["month"] / 12), "month_cos": np.cos(2 * np.pi * d["month"] / 12),
        **{c: d[c].astype("float32") for c in HOLIDAY_COLS},
    })
    return out.reset_index(drop=True)


def static_frame(table: pd.DataFrame) -> pd.DataFrame:
    """One row per series: one-hot family and store type (static metadata). Only TFT reads it
    (stat_exog_list in build_model)."""
    s = table[["store_nbr", "family", "type"]].drop_duplicates(["store_nbr", "family"])
    oh = pd.get_dummies(s[["family", "type"]], prefix=["fam", "type"], dtype="float32")
    oh.columns = [c.replace(" ", "_").replace("/", "_").replace(",", "") for c in oh.columns]
    return pd.concat([(s["store_nbr"].astype(str) + "_" + s["family"]).rename("unique_id"), oh], axis=1)


def training_frame(hist: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """The rows the models learn from, consistent with data.trainable_mask: drop the series forecast
    as 0 at the cutoff (status.predict_zero) and mask the days before each series' first sale. In
    notebook 11 this kept 1,667 to 1,679 of the 1,782 series, depending on the cutoff."""
    s = status.loc[~status["predict_zero"], ["store_nbr", "family", "series_start"]]
    t = hist.merge(s, on=["store_nbr", "family"], how="inner")
    t["available_mask"] = t["available_mask"] * (t["ds"] >= t["series_start"]).astype("float32")
    return t.drop(columns="series_start")


# ------------------------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------------------------
def _best_weights_callback():
    import pytorch_lightning as pl

    class BestWeights(pl.Callback):
        """Records the validation loss at each check, keeps a CPU copy of the weights at the best
        check and loads them back when training ends, so the forecasts use the best weights, not
        the last ones. In every fit of notebook 11 the last check had a higher validation loss than
        the best one (LSTM at cutoff 2017-06-12: 0.2443 against 0.2227)."""
        def __init__(self):
            self.steps, self.val, self.best, self.best_step, self.state = 0, [], np.inf, None, None

        def on_validation_end(self, trainer, pl_module):
            v = trainer.callback_metrics.get("ptl/val_loss")
            if v is None or trainer.sanity_checking:
                return
            self.val.append((trainer.global_step, float(v)))
            if float(v) < self.best:
                self.best, self.best_step = float(v), trainer.global_step
                self.state = {k: t.detach().cpu().clone() for k, t in pl_module.state_dict().items()}

        def on_train_end(self, trainer, pl_module):
            self.steps = trainer.global_step
            if self.state is not None:
                pl_module.load_state_dict(self.state)
    return BestWeights()


def build_model(name: str, scaler: str, settings: dict = SETTINGS, stat_cols=(), max_steps: int | None = None,
                early_stop: bool = True):
    """One neuralforecast model with the settings above; everything not passed here, layer sizes
    included, is the library default. N-BEATS gets no exogenous inputs, LSTM and N-BEATSx get the
    known-in-advance ones, TFT gets those and the static columns. early_stop=False (patience -1)
    is for select_scaler, which compares scalers over the same number of steps."""
    import torch
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast.models import LSTM, NBEATS, NBEATSx, TFT

    SCRATCH.mkdir(parents=True, exist_ok=True)
    kw = dict(
        h=H, input_size=settings["input_size"], loss=MSE(), valid_loss=MSE(), scaler_type=scaler,
        max_steps=max_steps or settings["max_steps"], val_check_steps=settings["val_check_steps"],
        early_stop_patience_steps=settings["early_stop_patience"] if early_stop else -1,
        random_seed=settings["seed"], alias=name, windows_batch_size=settings["windows_batch_size"][name],
        # trainer: GPU if there is one, no logger / checkpoints / progress bar, working folder
        # outside the project
        accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1, logger=False,
        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
        default_root_dir=str(SCRATCH), callbacks=[_best_weights_callback()])
    cls = {"LSTM": LSTM, "NBEATS": NBEATS, "NBEATSx": NBEATSx, "TFT": TFT}[name]
    extra = {"NBEATS": {}, "TFT": {"futr_exog_list": FUTR_COLS, "stat_exog_list": list(stat_cols)}}
    return cls(**kw, **extra.get(name, {"futr_exog_list": FUTR_COLS}))


def fit_predict(table: pd.DataFrame, cutoff: pd.Timestamp, name: str, scaler: str | None = None,
                settings: dict = SETTINGS, max_steps: int | None = None, early_stop: bool = True,
                verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Fit one model at `cutoff` on data up to the cutoff only; return the 16-day forecasts for all
    series (sales units: expm1, clipped at 0, then the zero-forecast rule) and fit info (time,
    steps, val losses).

    The model learns from `train` (training_frame: zero-ruled series dropped, days before the
    first sale masked) but forecasts from `hist`, which has every series. So every series gets a
    forecast, and the zero rule decides afterwards, as it does for the other models."""
    from neuralforecast import NeuralForecast

    scaler = scaler or settings["scaler_type"][name]
    hist = long_format(table, pd.Timestamp(settings["history_start"]), cutoff)   # y up to cutoff
    end = cutoff + pd.Timedelta(days=H)
    futr = long_format(table, cutoff + pd.Timedelta(days=1), end)[["unique_id", "ds"] + FUTR_COLS]
    static = static_frame(table)
    stat_cols = [c for c in static.columns if c != "unique_id"]
    cols = ["unique_id", "ds", "y", "available_mask"] + FUTR_COLS
    status = series_status(table, cutoff)
    train = training_frame(hist, status)

    rows = table[table["date"].between(cutoff + pd.Timedelta(days=1), end)][KEYS + ["onpromotion", "sales"]].reset_index(drop=True)
    rows["unique_id"] = rows["store_nbr"].astype(str) + "_" + rows["family"]

    nf = NeuralForecast(models=[build_model(name, scaler, settings, stat_cols, max_steps, early_stop)], freq="D")
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nf.fit(df=train[cols], static_df=static, val_size=settings["val_size"])
        fit_s = time.time() - t0
        fc = nf.predict(df=hist[cols], static_df=static, futr_df=futr).reset_index()   # all series
    pred = rows[["unique_id", "date"]].merge(fc.rename(columns={"ds": "date"})[["unique_id", "date", name]],
                                             on=["unique_id", "date"], how="left")[name].to_numpy(float)
    if np.isnan(pred).any():
        raise ValueError(f"{name}: {np.isnan(pred).sum()} missing forecasts at {cutoff.date()}")
    pred = np.clip(np.expm1(pred), 0, None)
    pred[zero_forecast_mask(rows, status)] = 0.0
    rows[name] = pred

    # neuralforecast fits a deep copy of the model, callbacks included, so the callback object built
    # in build_model never sees the training. Read the fitted copy's callback instead.
    cb = next(c for c in nf.models[0].trainer_kwargs["callbacks"] if hasattr(c, "best_step"))
    info = {"scaler": scaler, "fit_seconds": fit_s, "steps_run": cb.steps, "best_step": cb.best_step,
            "best_val_mse": cb.best, "final_val_mse": cb.val[-1][1] if cb.val else np.nan, "val_curve": cb.val,
            "n_train_series": int(train["unique_id"].nunique())}
    if verbose:
        print(f"  {name:8s} {scaler:8s} {fit_s / 60:5.1f} min, {cb.steps:5d} steps, best val MSE {cb.best:.4f} "
              f"at step {cb.best_step} (last check {info['final_val_mse']:.4f})", flush=True)
    del nf
    _free_gpu()
    return rows.drop(columns=["unique_id", "onpromotion"]).assign(cutoff=cutoff), info


def _free_gpu():
    """Give the GPU memory of a finished fit back, so the next fit in the process has room."""
    import gc

    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------
# Parallel fitting: one worker process per job, several at a time on the one GPU
# ------------------------------------------------------------------------------------------------
# The networks are small and do not fill the GPU, so I run fits side by side in separate processes
# (three at a time in notebook 11, where all 16 fits took 11.9 minutes of wall clock). Each worker
# is `python -m store_sales.sequence --model M --cutoff C --scaler S --out DIR`: it reads the model
# table, fits one model at one cutoff (fixed seed, so the order in which jobs run does not matter)
# and writes DIR/pred_<job>.parquet, DIR/info_<job>.json and its console output to
# DIR/log_<job>.txt. A refit of TFT at one cutoff reproduced its saved forecasts bit for bit. Some
# GPU operations are not deterministic, though, so other hardware or library versions may differ.
# The columns a worker reads from the model table:
TABLE_COLS = (["store_nbr", "family", "date", "type", "sales", "log_sales", "onpromotion", "log_onpromotion",
               "quake_period", "dow", "day", "month", "payday"] + HOLIDAY_COLS)


def _job_name(model: str, cutoff, scaler: str) -> str:
    return f"{model}_{pd.Timestamp(cutoff):%Y%m%d}_{scaler}"


def run_job(model: str, cutoff: pd.Timestamp, scaler: str, out_dir: Path, max_steps: int | None = None,
            early_stop: bool = True) -> None:
    """The work of one worker process: one model at one cutoff, results written to out_dir."""
    import json
    table = pd.read_parquet(config.ARTIFACTS_DIR / "model_table.parquet", columns=TABLE_COLS)
    rows, info = fit_predict(table, pd.Timestamp(cutoff), model, scaler, max_steps=max_steps, early_stop=early_stop)
    name = _job_name(model, cutoff, scaler)
    rows.to_parquet(Path(out_dir) / f"pred_{name}.parquet", index=False)
    (Path(out_dir) / f"info_{name}.json").write_text(json.dumps(info))


def run_parallel(jobs: list[tuple[str, pd.Timestamp, str]], out_dir: Path, max_workers: int = 3,
                 max_steps: int | None = None, early_stop: bool = True, timeout_min: float = 60,
                 verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the (model, cutoff, scaler) jobs in worker processes, at most `max_workers` at a time,
    in the order given (put the slowest first, so it does not end up running alone at the end). A
    worker that fails or runs longer than `timeout_min` stops the run: the other workers are
    terminated and its log is raised as the error. Returns the forecasts (one column per model,
    joined on series, date and cutoff) and a table of job info."""
    import json
    import subprocess
    import sys

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
           "STORE_SALES_LIGHTNING_DIR": str(SCRATCH),
           "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    pending, running, t0 = list(jobs), {}, time.time()

    def fail(name, msg):
        tail = (out_dir / f"log_{name}.txt").read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"worker {name} {msg}:\n{tail}")

    try:
        while pending or running:
            while pending and len(running) < max_workers:          # start jobs while slots are free
                m, c, s = pending.pop(0)
                name = _job_name(m, c, s)
                log = open(out_dir / f"log_{name}.txt", "w", encoding="utf-8")
                try:
                    p = subprocess.Popen([sys.executable, "-m", "store_sales.sequence", "--model", m,
                                          "--cutoff", str(pd.Timestamp(c).date()), "--scaler", s, "--out", str(out_dir)]
                                         + (["--max-steps", str(max_steps)] if max_steps else [])
                                         + ([] if early_stop else ["--no-early-stop"]),
                                         stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(config.ROOT))
                except BaseException:
                    log.close()
                    raise
                running[name] = (p, log, time.time())
            time.sleep(2)
            for name, (p, log, ts) in list(running.items()):       # collect finished jobs
                if p.poll() is None:
                    if time.time() - ts > timeout_min * 60:
                        fail(name, f"timed out after {timeout_min} min")
                    continue
                log.close()
                del running[name]
                if p.returncode != 0:
                    fail(name, f"failed (exit {p.returncode})")
                if verbose:
                    print(f"  done {name:28s} {(time.time() - ts) / 60:5.1f} min wall "
                          f"(elapsed {(time.time() - t0) / 60:5.1f} min)", flush=True)
    finally:
        for p, log, _ in running.values():                          # on error: stop the others
            p.kill()
            p.wait()
            log.close()

    preds, info = {}, []
    for m, c, s in jobs:
        name = _job_name(m, c, s)
        d = pd.read_parquet(out_dir / f"pred_{name}.parquet")
        cols = [m] if pd.Timestamp(c) in preds else ["sales", m]        # sales once per cutoff
        preds.setdefault(pd.Timestamp(c), []).append(d.set_index(KEYS + ["cutoff"])[cols])
        info.append({"model": m, "cutoff": pd.Timestamp(c), **json.loads((out_dir / f"info_{name}.json").read_text())})
    pred = pd.concat([pd.concat(v, axis=1) for v in preds.values()]).reset_index()
    return pred, pd.DataFrame(info)


def select_scaler(out_dir: Path, cutoff: pd.Timestamp = pd.Timestamp("2017-06-12"), steps: int = 300,
                  max_workers: int = 3) -> pd.DataFrame:
    """Choose each model's scaler: fit every model with every scaler at `cutoff` for a fixed number
    of steps (no early stopping) and take the scaler with the lowest validation MSE (best check) on
    the 16 days up to the cutoff.

    With the default cutoff that block is 2017-05-28 .. 2017-06-12, which is in none of the windows
    notebook 11 scores; the training targets end on 2017-05-27. That is the reason for the block:
    a scaler picked on a scored window would be picked with the answer in view. It is the same 16
    days as the extra backtest window of config.BACKTEST_CUTOFFS (cutoff 2017-05-27). With 300 steps
    and a check every 50, every model gets the same 6 checks. TFT goes first because it is the
    slowest."""
    jobs = [(m, cutoff, s) for m in ["TFT"] + [m for m in MODELS if m != "TFT"] for s in SCALERS]
    _, info = run_parallel(jobs, out_dir, max_workers=max_workers, max_steps=steps, early_stop=False)
    sel = info.pivot(index="model", columns="scaler", values="best_val_mse").reindex(index=MODELS, columns=SCALERS)
    sel["chosen"] = sel.idxmin(axis=1)
    sel["checks"] = info.groupby("model")["val_curve"].first().map(len).reindex(MODELS)
    return sel


if __name__ == "__main__":
    import argparse
    import logging
    ap = argparse.ArgumentParser(description="Fit one sequence model at one cutoff (worker of run_parallel).")
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--scaler", required=True, choices=SCALERS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=None, help="override the step cap")
    ap.add_argument("--no-early-stop", action="store_true", help="run all steps (scaler selection)")
    a = ap.parse_args()
    # keep Lightning's info messages out of the worker log
    for lg in ["pytorch_lightning", "lightning.pytorch", "lightning_fabric"]:
        logging.getLogger(lg).setLevel(logging.ERROR)
    import torch
    # notebook 11 reads this line back from the log to show where the fits ran
    print("device:", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU", flush=True)
    run_job(a.model, pd.Timestamp(a.cutoff), a.scaler, Path(a.out), a.max_steps, not a.no_early_stop)
