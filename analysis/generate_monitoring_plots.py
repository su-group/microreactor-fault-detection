# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

from src.models import MODELS
from src.data import load_csv, Standardizer, make_windows
from src.main import reconstruction_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "models")
DS1_CSV = os.path.join(ROOT, "data", "fault", "DS1.csv")
DS2_CSV = os.path.join(ROOT, "data", "fault", "DS2.csv")
OUT_DIR = os.path.join(ROOT, "supplementary", "figures", "monitoring_plots")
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
print(f"Device: {device}")
print(f"Output: {OUT_DIR}")


def to_loader(arr):
    return DataLoader(TensorDataset(torch.from_numpy(arr)), batch_size=BATCH, shuffle=False)


def load_checkpoint(name, window):
    path = os.path.join(CKPT_DIR, f"{name}_W{window}.pth")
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
        # Fallback for HybridTransformer
        known_thresholds = {("HybridTransformer", 70): 0.3977}
        key = (name, window)
        if key not in known_thresholds:
            raise KeyError(f"no 'threshold' in checkpoint for {name} (W{window})")
        threshold = known_thresholds[key]

    return model, scaler, variables, threshold


def compute_offsets(df, variables, scaler):
    """Compute batch-specific baseline offsets from normal segment."""
    fault_phase = df["fault_phase"].values
    normal_seg = df[fault_phase == 0].reset_index(drop=True)
    n_calib = min(CALIB_ROWS, len(normal_seg) // 2)
    calib_rows = normal_seg.iloc[:n_calib]

    # Train mean from scaler
    train_mean_map = {v: scaler.mean_[i] for i, v in enumerate(variables)}

    offsets = {}
    for v in ENV_VARS:
        if v not in df.columns or v not in variables:
            continue
        offsets[v] = float(calib_rows[v].mean() - train_mean_map[v])
    return offsets


def apply_offset(df, offsets):
    """Apply batch-specific baseline correction."""
    out = df.copy()
    for v, off in offsets.items():
        out[v] = out[v] - off
    return out


def find_alarm_window(err, end_idx, threshold, persistence=PERSISTENCE):
    """Find first persistent alarm (3 consecutive windows above threshold)."""
    run = 0
    for i in range(len(err)):
        run = run + 1 if err[i] > threshold else 0
        if run >= persistence:
            return i - persistence + 1  # Return first window of the run
    return None


def find_fault_onset(df):
    """Find actual fault injection sample from fault_phase column."""
    fault_phase = df["fault_phase"].values
    onset_idx = np.where(fault_phase == 1)[0]
    return onset_idx[0] if len(onset_idx) > 0 else None


def select_display_vars(df, min_std=1e-6):
    """Select variables with meaningful variation (std > min_std)."""
    vars_to_check = ['process_temp1', 'process_temp2', 'process_temp3',
                     'pump1_flow_rate', 'pump2_flow_rate', 'pump3_flow_rate',
                     'pump1_pressure', 'pump2_pressure', 'pump3_pressure', 'bath_temp']
    varying = []
    for v in vars_to_check:
        if v in df.columns:
            std = df[v].std()
            if std > min_std:
                varying.append((v, std))
    # Sort by std descending, return top variables
    varying.sort(key=lambda x: x[1], reverse=True)
    return [v for v, _ in varying]


def plot_monitoring(df, err, end_idx, onset_sample, alarm_idx, threshold,
                   model_name, window, dataset_name, key_vars, save_path):
    """
    Generate monitoring plot with two panels:
      Top: Key process variables (original scale, not standardized)
      Bottom: Reconstruction error with threshold and alarm markers
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[1, 1])

    # Time axis (sample indices, can be converted to seconds at 1 Hz)
    time_full = np.arange(len(df))
    time_windows = end_idx  # End index of each window

    # Top panel: Key process variables (original values)
    # Use up to 5 variables with most variation
    display_vars = key_vars[:5] if len(key_vars) <= 5 else key_vars[:5]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    for i, var in enumerate(display_vars):
        if var in df.columns:
            ax1.plot(time_full, df[var].values, label=var, linewidth=1.5,
                    color=colors[i % len(colors)], alpha=0.9)

    # Mark fault onset
    if onset_sample is not None:
        ax1.axvline(x=onset_sample, color='red', linestyle='--', linewidth=2,
                   label='Fault Injection', alpha=0.7)

    # Mark alarm detection
    if alarm_idx is not None:
        alarm_sample = time_windows[alarm_idx]
        ax1.axvline(x=alarm_sample, color='green', linestyle='--', linewidth=2,
                   label='Alarm Detected', alpha=0.7)

    ax1.set_xlabel('Sample Index (1 Hz)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Process Variables (Original Scale)', fontsize=11, fontweight='bold')
    ax1.set_title(f'{model_name} (W{window}) - {dataset_name}',
                 fontsize=13, fontweight='bold', pad=10)
    ax1.legend(loc='best', fontsize=9, ncol=2)
    ax1.grid(True, alpha=0.3, linestyle='--')

    # Bottom panel: Reconstruction error
    normal_mask = err <= threshold
    ax2.fill_between(time_windows, 0, err, where=normal_mask,
                     color='green', alpha=0.3, label='Normal (≤ threshold)')

    abnormal_mask = err > threshold
    ax2.fill_between(time_windows, 0, err, where=abnormal_mask,
                     color='red', alpha=0.3, label='Abnormal (> threshold)')

    ax2.plot(time_windows, err, 'b-', linewidth=1.5, label='Reconstruction Error', alpha=0.8)
    ax2.axhline(y=threshold, color='orange', linestyle='-', linewidth=2,
               label=f'Threshold (p99.99)', alpha=0.9)

    # Mark fault onset
    if onset_sample is not None:
        ax2.axvline(x=onset_sample, color='red', linestyle='--', linewidth=2, alpha=0.7)

    # Mark alarm and show delay
    if alarm_idx is not None:
        alarm_sample = time_windows[alarm_idx]
        ax2.axvline(x=alarm_sample, color='green', linestyle='--', linewidth=2, alpha=0.7)

        if onset_sample is not None:
            delay = alarm_sample - onset_sample
            ax2.text(alarm_sample + 50, threshold * 1.5,
                    f'Delay: {delay}s',
                    fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

    ax2.set_xlabel('Sample Index (1 Hz)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Reconstruction Error (MSE)', fontsize=11, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_yscale('log')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {os.path.basename(save_path)}")


# Main loop
print(f"\n{'='*80}")
print("Generating monitoring plots for all models")
print(f"{'='*80}\n")

results = []

for idx, (model_name, window) in enumerate(OPTIMAL_WINDOW.items(), 1):
    print(f"[{idx}/{len(OPTIMAL_WINDOW)}] {model_name} @ W{window}")

    try:
        ckpt, ckpt_path = load_checkpoint(model_name, window)
        model, scaler, variables, threshold = build_model_and_scaler(model_name, ckpt, window)
        print(f"  Loaded: {os.path.basename(ckpt_path)}")
        print(f"  Threshold: {threshold:.6f}")

        # === DS1 (Pump Fault) ===
        print("  Processing DS1 (Pump Fault)...")
        df1 = load_csv(DS1_CSV)
        onset1 = find_fault_onset(df1)

        # DS1: No batch correction needed (same batch as DS0)
        std1 = scaler.transform(df1)
        win1, end1 = make_windows(std1, window, STRIDE)
        err1, _ = reconstruction_error(model, to_loader(win1), device)
        alarm1 = find_alarm_window(err1, end1, threshold)

        # Select variables with meaningful variation
        ds1_varying = select_display_vars(df1)

        plot_monitoring(
            df=df1, err=err1, end_idx=end1, onset_sample=onset1, alarm_idx=alarm1,
            threshold=threshold, model_name=model_name, window=window,
            dataset_name="DS1 (Pump Fault)",
            key_vars=ds1_varying,
            save_path=os.path.join(OUT_DIR, f"{model_name}_W{window}_DS1_monitoring.png")
        )

        # === DS2 (Heating Fault) ===
        print("  Processing DS2 (Heating Fault)...")
        df2 = load_csv(DS2_CSV)
        onset2 = find_fault_onset(df2)

        # DS2: Apply batch correction (critical!)
        offsets2 = compute_offsets(df2, variables, scaler)
        df2_corrected = apply_offset(df2, offsets2)

        std2 = scaler.transform(df2_corrected)
        win2, end2 = make_windows(std2, window, STRIDE)
        err2, _ = reconstruction_error(model, to_loader(win2), device)
        alarm2 = find_alarm_window(err2, end2, threshold)

        # Select variables with meaningful variation
        ds2_varying = select_display_vars(df2)

        plot_monitoring(
            df=df2, err=err2, end_idx=end2, onset_sample=onset2, alarm_idx=alarm2,
            threshold=threshold, model_name=model_name, window=window,
            dataset_name="DS2 (Heating Fault)",
            key_vars=ds2_varying,
            save_path=os.path.join(OUT_DIR, f"{model_name}_W{window}_DS2_monitoring.png")
        )

        results.append({
            "model": model_name,
            "window": window,
            "DS1_onset": onset1,
            "DS1_alarm": end1[alarm1] if alarm1 is not None else None,
            "DS1_delay": end1[alarm1] - onset1 if alarm1 is not None and onset1 is not None else None,
            "DS2_onset": onset2,
            "DS2_alarm": end2[alarm2] if alarm2 is not None else None,
            "DS2_delay": end2[alarm2] - onset2 if alarm2 is not None and onset2 is not None else None,
        })

    except Exception as e:
        print(f"  ERROR: {e}")
        continue

# Save summary
summary_df = pd.DataFrame(results)
summary_path = os.path.join(OUT_DIR, "monitoring_results_summary.csv")
summary_df.to_csv(summary_path, index=False)
print(f"\n{'='*80}")
print(f"Summary saved: {summary_path}")
print(f"Total plots generated: {len(results) * 2}")
print(f"{'='*80}")
