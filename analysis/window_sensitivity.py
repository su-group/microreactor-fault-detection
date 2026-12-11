# -*- coding: utf-8 -*-
"""
Window-length sensitivity (SI Tables S6/S7, Figures S3A/S3B): evaluate every model
at every window length on DS1 and DS2 with the batch-baseline-corrected pipeline.

For each (model, window) a checkpoint models_dir/<model>_W<window>.pth is loaded
(or trained first with --train, using training/train_models.py), then evaluated:

  * additive baseline offset on process_temp1/2/3, pump2_pressure estimated from
    the first 600 samples of the file, subtracted from the whole file
  * alarm = first run of 3 consecutive windows above the DS0-calibrated threshold;
    its timestamp is the first window of the run
  * outcome: MISSED (no alarm), FALSE_ALARM (alarm before the fault onset),
    CORRECT (alarm at/after onset; delay = alarm - onset, in samples = seconds)
  * accuracy / precision / recall / F1 are computed over all windows, a window being
    predicted faulty when its reconstruction error exceeds the threshold, and truly
    faulty when its end sample lies in the fault phase

Output columns match results/window_sensitivity/complete_window_sensitivity_W30_100_ALL.csv.

IMPORTANT: This script requires 72 trained models (9 models × 8 windows).
Pre-computed results are available at:
  results/window_sensitivity/complete_window_sensitivity_W30_100_ALL.csv

To regenerate from scratch:
  # Step 1: Train all models (requires GPU, several hours)
  python training/train_models.py \\
    --models AE VAE CNN-AE CNN-VAE LSTM-AE LSTM-VAE T-Transformer V-Transformer HybridTransformer \\
    --windows 30 40 50 60 70 80 90 100 \\
    --out models_sweep

  # Step 2: Run this script
  python analysis/window_sensitivity.py --models-dir models_sweep

Usage (with pre-trained models):
  python analysis/window_sensitivity.py --models-dir models_sweep               # evaluate existing checkpoints
  python analysis/window_sensitivity.py --models-dir models_sweep --train      # train missing, then evaluate
"""
import argparse, os, sys, glob, re
import numpy as np, pandas as pd, torch
from torch.utils.data import TensorDataset, DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_csv, Standardizer, make_windows
from src.models import MODELS
from src.main import find_alarm_window

BATCH, PERSISTENCE, CALIB_ROWS = 64, 3, 600
ENV_VARS = ["process_temp1", "process_temp2", "process_temp3", "pump2_pressure"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calibrate(df, train_mean):
    out = df.copy()
    for v in ENV_VARS:
        out[v] = df[v] - (df[v].iloc[:CALIB_ROWS].mean() - train_mean[v])
    return out


def reconstruction_errors(model, win):
    errs = []
    with torch.no_grad():
        for (xb,) in DataLoader(TensorDataset(torch.from_numpy(win)), batch_size=BATCH):
            xb = xb.to(device); errs.extend(((xb - model(xb)) ** 2).mean(dim=(1, 2)).cpu().numpy())
    return np.array(errs)


def evaluate(err, end_idx, fault_phase, onset, thr):
    alarm = find_alarm_window(err, end_idx, thr, persistence=PERSISTENCE, arm_after=0)
    if alarm is None:
        outcome, delay = "MISSED", np.nan
    elif alarm < onset:
        outcome, delay = "FALSE_ALARM", np.nan
    else:
        outcome, delay = "CORRECT", alarm - onset
    truth, pred = fault_phase[end_idx] == 1, err > thr
    tp, fp = int((pred & truth).sum()), int((pred & ~truth).sum())
    tn, fn = int((~pred & ~truth).sum()), int((~pred & truth).sum())
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return dict(outcome=outcome, alarm_row=alarm, onset_row=onset, delay=delay,
                accuracy=(tp + tn) / max(1, tp + fp + tn + fn), precision=prec, recall=rec,
                f1=2 * prec * rec / max(1e-9, prec + rec), tp=tp, fp=fp, tn=tn, fn=fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=os.path.join(ROOT, "models_sweep"))
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--windows", nargs="+", type=int, default=[30, 40, 50, 60, 70, 80, 90, 100])
    ap.add_argument("--train", action="store_true", help="train missing checkpoints first")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "window_sensitivity", "window_sensitivity_recomputed.csv"))
    a = ap.parse_args()
    if a.train:
        from subprocess import check_call
        check_call([sys.executable, os.path.join(ROOT, "training", "train_models.py"), "--models", *a.models,
                    "--windows", *map(str, a.windows), "--out", a.models_dir])
    ds0 = load_csv(os.path.join(ROOT, "data", "normal", "DS0.csv"))
    ds = {k: load_csv(os.path.join(ROOT, "data", "fault", f"{k}.csv")) for k in ("DS1", "DS2")}
    rows = []
    for name in a.models:
        for w in a.windows:
            p = os.path.join(a.models_dir, f"{name}_W{w}.pth")
            if not os.path.exists(p):
                continue
            ck = torch.load(p, map_location=device, weights_only=False)
            vs = ck["variables"]
            model = MODELS[name](n_vars=len(vs), seq_len=w).to(device); model.load_state_dict(ck["model_state_dict"]); model.eval()
            sc = Standardizer(); sc.vars_ = vs; sc.mean_ = np.asarray(ck["scaler_mean"]); sc.std_ = np.asarray(ck["scaler_std"])
            tmean = dict(zip(vs, sc.mean_))
            thr = ck.get("threshold")
            if thr is None:   # some checkpoints store no threshold: P99.99 over all DS0 windows
                thr = float(np.percentile(reconstruction_errors(model, make_windows(sc.transform(ds0), w, 1)[0]), 99.99))
            for label, df in ds.items():
                onset = int(np.argmax(df["fault_phase"].values == 1))
                win, end = make_windows(sc.transform(calibrate(df, tmean)), w, 1)
                r = evaluate(reconstruction_errors(model, win), end, df["fault_phase"].values, onset, thr)
                rows.append(dict(Window=w, Model=name, Dataset=label, Train_Time=ck.get("train_time"),
                                 Threshold=thr, N_Params=ck.get("n_params"), Seed=ck.get("seed", 42),
                                 Batch=BATCH, **r))
                print(f"{name:18s} W{w:3d} {label} {r['outcome']:11s} F1={r['f1']:.4f} delay={r['delay']}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
