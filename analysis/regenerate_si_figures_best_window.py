# -*- coding: utf-8 -*-
"""
Regenerate the Supplementary Information figures S2A-I, S4 and S5 with every
model at its paper-reported optimal window (checkpoints in models/).

Figures regenerated:
  - S2A-I  fault-detection timelines, one two-panel figure per model
           (top: DS1 pump failure, bottom: DS2 heating failure), corrected
           (batch-baseline-aligned) pipeline matching the paper's main results.
  - S4     process_temp1 reconstruction-error time series on DS1, calibrated
           vs uncalibrated, for three representative models (CNN-AE,
           T-Transformer, AE), each at its optimal window.
  - S5     same for DS2.

Outputs: results/si_figures/ (S2*.png rendered at the pixel size used in the SI,
S4/S5 as 1400 x 1344).

Run:  python analysis/regenerate_si_figures_best_window.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import TensorDataset, DataLoader

from src.models import MODELS
from src.data import load_csv, Standardizer, make_windows
from src.main import reconstruction_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "models")
DS1_CSV = os.path.join(ROOT, "data", "fault", "DS1.csv")
DS2_CSV = os.path.join(ROOT, "data", "fault", "DS2.csv")
OUT_DIR = os.path.join(ROOT, "results", "si_figures")
os.makedirs(OUT_DIR, exist_ok=True)

STRIDE = 1
BATCH = 64
CALIB_ROWS = 600
PERSISTENCE = 3
ENV_VARS = ["process_temp1", "process_temp2", "process_temp3", "pump2_pressure"]

MODEL_ORDER = ["T-Transformer", "HybridTransformer", "V-Transformer",
               "CNN-AE", "CNN-VAE", "LSTM-AE", "LSTM-VAE", "AE", "VAE"]
OPTIMAL_WINDOW = {
    "T-Transformer": 70, "HybridTransformer": 70, "CNN-AE": 80,
    "V-Transformer": 100, "LSTM-AE": 80, "VAE": 100,
    "CNN-VAE": 100, "AE": 100, "LSTM-VAE": 100,
}
S2_LETTERS = dict(zip(MODEL_ORDER, "ABCDEFGHI"))

# ---- style (mirrors beautify_plots.py so the regenerated figures match the
#      rest of the SI visually) ----
C_MAIN = "#1565C0"
C_NAVY = "#0D47A1"
C_FAULT = "#E65100"
C_ONSET = "#FF8F00"
C_ALARM = "#1B5E20"
plt.rcParams.update({
    "figure.facecolor": "#F5F9FF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#BBCCE8",
    "axes.linewidth": 1.2,
    "axes.grid": True,
    "grid.color": "#D4E3F7",
    "grid.linewidth": 0.7,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#2C4A7C",
    "ytick.color": "#2C4A7C",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#1A3560",
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#BBCCE8",
    "legend.fontsize": 9,
    "font.size": 10,
    "savefig.facecolor": "#F5F9FF",
    "savefig.dpi": 150,
})

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_loader(arr):
    return DataLoader(TensorDataset(torch.from_numpy(arr)), batch_size=BATCH, shuffle=False)


def build_model_and_scaler(name, window):
    ckpt = torch.load(os.path.join(CKPT_DIR, f"{name}_W{window}.pth"),
                      map_location=device, weights_only=False)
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
        threshold = float(ckpt["threshold"])
    else:
        known = {("HybridTransformer", 70): 0.3977}
        threshold = known[(name, window)]
    return model, scaler, variables, threshold


def compute_offsets(df, variables, train_mean_map):
    fault_phase = df["fault_phase"].values
    normal_seg = df[fault_phase == 0].reset_index(drop=True)
    n_calib = min(CALIB_ROWS, len(normal_seg) // 2)
    calib = normal_seg.iloc[:n_calib]
    return {v: float(calib[v].mean() - train_mean_map[v])
            for v in ENV_VARS if v in df.columns and v in variables}


def apply_offset(df, offsets):
    out = df.copy()
    for v, off in offsets.items():
        out[v] = out[v] - off
    return out


def first_persistence_alarm(err, end_idx, onset_row, threshold):
    mask = end_idx >= onset_row
    post = err[mask] > threshold
    run = 0
    for i, e in enumerate(post):
        run = run + 1 if e else 0
        if run >= PERSISTENCE:
            return int(end_idx[mask][i - PERSISTENCE + 1])
    return None


def plot_timeline_panel(ax, end_idx, err, threshold, onset, alarm, title):
    ax.fill_between(end_idx, err, threshold, where=(err > threshold),
                    color=C_FAULT, alpha=0.18, label="Above threshold")
    ax.plot(end_idx, err, color=C_MAIN, lw=0.9, label="Reconstruction error", zorder=3)
    ax.axhline(threshold, color=C_NAVY, ls="--", lw=1.4, label="Threshold (P99.99)")
    ax.axvline(onset, color=C_ONSET, ls=":", lw=1.6, label="Fault onset")
    if alarm is not None:
        ax.axvline(alarm, color=C_ALARM, ls="-.", lw=1.6, label="Alarm triggered")
    ax.set_ylabel("Reconstruction error (MSE)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(loc="upper left", fontsize=8)


datasets = {}
for label, path in (("DS1", DS1_CSV), ("DS2", DS2_CSV)):
    df = load_csv(path)
    datasets[label] = (df, int(np.argmax(df["fault_phase"].values == 1)))

# =====================================================================
# S2A-I: two-panel (DS1 top, DS2 bottom) timeline per model
# =====================================================================
print("=== S2A-I ===")
for name in MODEL_ORDER:
    window = OPTIMAL_WINDOW[name]
    model, scaler, variables, threshold = build_model_and_scaler(name, window)
    train_mean_map = dict(zip(variables, scaler.mean_))

    streams = {}
    for label, (df, onset) in datasets.items():
        offsets = compute_offsets(df, variables, train_mean_map)
        df_c = apply_offset(df, offsets)
        std = scaler.transform(df_c)
        win, end_idx = make_windows(std, window, STRIDE)
        err, _ = reconstruction_error(model, to_loader(win), device)
        alarm = first_persistence_alarm(err, end_idx, onset, threshold)
        streams[label] = (end_idx, err, onset, alarm)

    fig, axes = plt.subplots(2, 1, figsize=(10, 9))
    plot_timeline_panel(axes[0], *streams["DS1"][:2], threshold,
                        streams["DS1"][2], streams["DS1"][3],
                        "DS1 (pump failure)")
    plot_timeline_panel(axes[1], *streams["DS2"][:2], threshold,
                        streams["DS2"][2], streams["DS2"][3],
                        "DS2 (heating failure)")
    axes[1].set_xlabel("Sample index")
    fig.suptitle(f"{name} (W={window}): Fault Detection Timeline",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT_DIR, f"S2{S2_LETTERS[name]}_{name}_W{window}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    # resize to exact replacement dimensions
    Image.open(out).resize((1483, 1320), Image.LANCZOS).save(out)
    print(f"  saved {os.path.basename(out)}  "
          f"(DS1 alarm={streams['DS1'][3]}, DS2 alarm={streams['DS2'][3]})")

# =====================================================================
# S4 / S5: process_temp1 error curves, calibrated vs uncalibrated
# =====================================================================
SHOW_MODELS = ["CNN-AE", "T-Transformer", "AE"]
print("=== S4 / S5 ===")
for label in ("DS1", "DS2"):
    df, onset = datasets[label]
    fig, axes = plt.subplots(len(SHOW_MODELS), 1, figsize=(10, 9.6), sharex=True)
    for ax, name in zip(axes, SHOW_MODELS):
        window = OPTIMAL_WINDOW[name]
        model, scaler, variables, threshold = build_model_and_scaler(name, window)
        train_mean_map = dict(zip(variables, scaler.mean_))
        idx = variables.index("process_temp1")

        # uncorrected
        std_u = scaler.transform(df)
        win_u, end_u = make_windows(std_u, window, STRIDE)
        _, var_u = reconstruction_error(model, to_loader(win_u), device)
        # corrected
        offs = compute_offsets(df, variables, train_mean_map)
        std_c = scaler.transform(apply_offset(df, offs))
        win_c, end_c = make_windows(std_c, window, STRIDE)
        _, var_c = reconstruction_error(model, to_loader(win_c), device)

        ax.plot(end_u, var_u[:, idx], lw=0.8, alpha=0.55, color="#86B6EF",
                label="Uncorrected")
        ax.plot(end_c, var_c[:, idx], lw=1.3, color=C_MAIN,
                label="Corrected")
        ax.axhline(threshold, color=C_NAVY, ls="--", lw=1.0, alpha=0.8,
                   label="Threshold (P99.99)")
        ax.axvline(onset, color=C_ONSET, ls=":", lw=1.5, label="Fault onset")
        ax.set_ylabel("process_temp1\nrecon. MSE")
        ax.set_title(f"{name} (W={window})", fontsize=10, loc="left")
        ax.legend(loc="upper left", fontsize=8)
    axes[-1].set_xlabel("Sample index")
    fig.suptitle(f"process_temp1 reconstruction error: calibrated vs. uncalibrated\n"
                 f"{label} ({'pump failure' if label == 'DS1' else 'heating failure'})",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    tag = "S4" if label == "DS1" else "S5"
    out = os.path.join(OUT_DIR, f"{tag}_process_temp1_{label}.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    Image.open(out).resize((1400, 1344), Image.LANCZOS).save(out)
    print(f"  saved {os.path.basename(out)}")

print("\nAll regenerated figures in:", OUT_DIR)
