# -*- coding: utf-8 -*-
"""
Recompute Table 6 (main text): effect of batch-specific baseline correction on
pre-onset false-alarm rate, detection delay and F1, for all nine models, each at
its own optimal window (checkpoints in models/).

Both columns of Table 6 come from the SAME frozen weights and threshold; only the
input differs (with / without the additive baseline offset on process_temp1/2/3
and pump2_pressure, estimated from the first 600 samples of the normal segment).
The alarm rule is the 3-consecutive-window persistence rule of Section 2.8; an
alarm satisfying it anywhere before the fault onset makes the delay "n/a" (SI
Section 7.5).

Sanity check printed at the end: the "with correction" columns must reproduce
Tables 4 and 5 of the main text.

Run:  python analysis/recompute_table6.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

from src.models import MODELS
from src.data import load_csv, Standardizer, make_windows
from src.main import reconstruction_error
from src.metrics_decoupled import pre_onset_false_alarm, post_onset_alarm_delay

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "models")
HYBRID_CKPT = os.path.join(ROOT, "models", "HybridTransformer_W70.pth")
DS1_CSV = os.path.join(ROOT, "data", "fault", "DS1.csv")
DS2_CSV = os.path.join(ROOT, "data", "fault", "DS2.csv")
OUT_DIR = os.path.join(ROOT, "results", "table6")
os.makedirs(OUT_DIR, exist_ok=True)

STRIDE = 1
BATCH = 64
CALIB_ROWS = 600
PERSISTENCE = 3
ENV_VARS = ["process_temp1", "process_temp2", "process_temp3", "pump2_pressure"]

OPTIMAL_WINDOW = {
    "T-Transformer": 70,
    "HybridTransformer": 70,
    "CNN-AE": 80,
    "V-Transformer": 100,
    "LSTM-AE": 80,
    "VAE": 100,
    "CNN-VAE": 100,
    "AE": 100,
    "LSTM-VAE": 100,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")


def to_loader(arr):
    return DataLoader(TensorDataset(torch.from_numpy(arr)), batch_size=BATCH, shuffle=False)


def load_checkpoint(name, window):
    path = os.path.join(CKPT_DIR, f"{name}_W{window}.pth")
    if name == "HybridTransformer" and not os.path.exists(path):
        path = HYBRID_CKPT
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt, path


def build_model_and_scaler(name, ckpt, window):
    variables = ckpt["variables"]
    model = MODELS[name](n_vars=len(variables), seq_len=window).to(device)
    state_key = "model_state_dict" if "model_state_dict" in ckpt else "model_state"
    model.load_state_dict(ckpt[state_key])
    model.eval()
    scaler = Standardizer()
    scaler.vars_ = variables
    mean_key = "scaler_mean" if "scaler_mean" in ckpt else "mean"
    std_key = "scaler_std" if "scaler_std" in ckpt else "std"
    scaler.mean_ = np.asarray(ckpt[mean_key])
    scaler.std_ = np.asarray(ckpt[std_key])
    if "threshold" in ckpt:
        threshold = ckpt["threshold"]
    else:
        # HybridTransformer_W70.pth checkpoints were saved without "threshold".
        # Fall back to the published value (complete_window_sensitivity_W30_100_ALL.csv
        # / SI Table S5), same fallback already used in run_full_variable_attribution.py.
        known_thresholds = {("HybridTransformer", 70): 0.3977}
        key = (name, window)
        if key not in known_thresholds:
            raise KeyError(f"no 'threshold' in checkpoint for {name} (W{window})")
        threshold = known_thresholds[key]
    return model, scaler, variables, threshold


def compute_offsets(df, variables, train_mean_map):
    fault_phase = df["fault_phase"].values
    normal_seg = df[fault_phase == 0].reset_index(drop=True)
    n_calib = min(CALIB_ROWS, len(normal_seg) // 2)
    calib_rows = normal_seg.iloc[:n_calib]
    offsets = {}
    for v in ENV_VARS:
        if v not in df.columns or v not in variables:
            continue
        offsets[v] = float(calib_rows[v].mean() - train_mean_map[v])
    return offsets


def apply_offset(df, offsets):
    out = df.copy()
    for v, off in offsets.items():
        out[v] = out[v] - off
    return out


def score(model, scaler, window, df_variant):
    std = scaler.transform(df_variant)
    win, end_idx = make_windows(std, window, STRIDE)
    err, _ = reconstruction_error(model, to_loader(win), device)
    return err, end_idx


def any_pre_onset_persistence_run(err, end_idx, onset_row, threshold, persistence=PERSISTENCE):
    """True if ANY run of >= `persistence` consecutive above-threshold windows
    occurs before the fault onset -- i.e. a pre-onset alarm satisfying the
    alarm-persistence rule, which per SI Section 7.5 classifies the run as
    FALSE_ALARM and makes the detection delay N/A.

    This is deliberately broader than metrics_decoupled.pre_onset_alarm_state,
    which only checks whether the model is already alarming in the last
    `persistence` windows immediately before onset. SI Section 7.5 says an
    alarm raised ANYWHERE before the intervention moment counts as a pre-onset
    false alarm, so a persistence run ending well before onset (as happens for
    LSTM-VAE on DS2, a 154-window run ending ~300 samples before onset) still
    makes the delay meaningless.
    """
    mask = end_idx < onset_row
    if not mask.any():
        return False
    pre = err[mask] > threshold
    run = 0
    for e in pre:
        run = run + 1 if e else 0
        if run >= persistence:
            return True
    return False


def confusion_f1(err, end_idx, fault_phase, threshold, persistence=PERSISTENCE):
    """3-consecutive-window alarm-persistence rule applied before TP/FP/FN/TN
    counting, matching main-text Section 2.8 / SI Section 7.4: a prediction
    is "positive" only for windows that are part of an alarm run of length
    >= persistence; isolated violations are not counted as positive."""
    exceeds = err > threshold
    n = len(exceeds)
    pred = np.zeros(n, dtype=bool)
    run = 0
    for i in range(n):
        if exceeds[i]:
            run += 1
            if run >= persistence:
                pred[i - persistence + 1:i + 1] = True
        else:
            run = 0
    true_fault = fault_phase[end_idx] == 1
    tp = int((pred & true_fault).sum())
    fp = int((pred & ~true_fault).sum())
    tn = int((~pred & ~true_fault).sum())
    fn = int((~pred & true_fault).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return f1, precision, recall, tp, fp, tn, fn


def run_dataset(fault_csv, dataset_label):
    print(f"\n{'='*70}\n{dataset_label}\n{'='*70}")
    df_raw = load_csv(fault_csv)
    fault_phase = df_raw["fault_phase"].values
    onset_row = int(np.argmax(fault_phase == 1))

    rows = []
    for name, window in OPTIMAL_WINDOW.items():
        ckpt, path = load_checkpoint(name, window)
        model, scaler, variables, threshold = build_model_and_scaler(name, ckpt, window)
        train_mean_map = dict(zip(variables, scaler.mean_))
        offsets = compute_offsets(df_raw, variables, train_mean_map)

        result = {"dataset": dataset_label, "model": name, "window": window}
        for variant, offs in (("uncorrected", {}), ("corrected", offsets)):
            df_variant = apply_offset(df_raw, offs) if offs else df_raw
            err, end_idx = score(model, scaler, window, df_variant)

            fa, fa_total, fa_rate = pre_onset_false_alarm(err, end_idx, onset_row, threshold)
            alarm_row, delay, contaminated = post_onset_alarm_delay(
                err, end_idx, onset_row, threshold, persistence=PERSISTENCE)
            # SI 7.5: ANY persistence-rule alarm before onset => FALSE_ALARM => delay N/A
            pre_alarm = any_pre_onset_persistence_run(
                err, end_idx, onset_row, threshold, persistence=PERSISTENCE)
            contaminated = contaminated or pre_alarm
            f1, prec, rec, tp, fp, tn, fn = confusion_f1(
                err, end_idx, fault_phase, threshold, persistence=PERSISTENCE)

            result[f"{variant}_pre_onset_fa_rate"] = round(fa_rate, 4)
            result[f"{variant}_delay_s"] = (None if (delay is None or contaminated) else round(delay, 1))
            result[f"{variant}_contaminated"] = contaminated
            result[f"{variant}_f1"] = round(f1, 4)
            result[f"{variant}_precision"] = round(prec, 4)
            result[f"{variant}_recall"] = round(rec, 4)

        print(f"  {name:18s} W={window:3d}  "
              f"uncal(FA={result['uncorrected_pre_onset_fa_rate']:.3f}, "
              f"delay={result['uncorrected_delay_s']}, F1={result['uncorrected_f1']:.4f})  "
              f"cal(FA={result['corrected_pre_onset_fa_rate']:.3f}, "
              f"delay={result['corrected_delay_s']}, F1={result['corrected_f1']:.4f})")
        rows.append(result)
    return rows


all_rows = []
for csv_path, label in [(DS1_CSV, "DS1"), (DS2_CSV, "DS2")]:
    all_rows.extend(run_dataset(csv_path, label))

df_out = pd.DataFrame(all_rows)
out_path = os.path.join(OUT_DIR, "table6_recomputed.csv")
df_out.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

# ---- Sanity check: "corrected" column should match Table 4/5 exactly ----
print("\n" + "="*70)
print("SANITY CHECK: corrected-pipeline F1/delay vs. main-text Table 4/5")
print("="*70)
TABLE45_REFERENCE = {
    ("DS1", "AE"): (1109, 0.5983), ("DS1", "VAE"): (1051, 0.6272),
    ("DS1", "CNN-AE"): (44, 0.9885), ("DS1", "CNN-VAE"): (1045, 0.6301),
    ("DS1", "LSTM-AE"): (524, 0.8434), ("DS1", "LSTM-VAE"): (552, 0.8336),
    ("DS1", "T-Transformer"): (18, 0.9953), ("DS1", "V-Transformer"): (486, 0.8564),
    ("DS1", "HybridTransformer"): (56, 0.9853),
    ("DS2", "AE"): (85, 0.9685), ("DS2", "VAE"): (69, 0.9746),
    ("DS2", "CNN-AE"): (77, 0.9715), ("DS2", "CNN-VAE"): (107, 0.9600),
    ("DS2", "LSTM-AE"): (55, 0.9798), ("DS2", "LSTM-VAE"): (None, 0.9297),
    ("DS2", "T-Transformer"): (41, 0.9850), ("DS2", "V-Transformer"): (54, 0.9802),
    ("DS2", "HybridTransformer"): (57, 0.9791),
}
mismatches = 0
for _, row in df_out.iterrows():
    key = (row["dataset"], row["model"])
    ref_delay, ref_f1 = TABLE45_REFERENCE[key]
    got_delay, got_f1 = row["corrected_delay_s"], row["corrected_f1"]
    f1_ok = abs(got_f1 - ref_f1) < 0.001
    got_delay_none = got_delay is None or (isinstance(got_delay, float) and np.isnan(got_delay))
    delay_ok = (ref_delay is None and got_delay_none) or \
               (ref_delay is not None and not got_delay_none and abs(got_delay - ref_delay) < 1.5)
    status = "OK" if (f1_ok and delay_ok) else "MISMATCH"
    if status == "MISMATCH":
        mismatches += 1
    print(f"  {key[0]:4s} {key[1]:18s} F1: got={got_f1:.4f} ref={ref_f1:.4f}  "
          f"delay: got={got_delay} ref={ref_delay}  [{status}]")
print(f"\n{mismatches} mismatch(es) out of {len(df_out)} rows")
