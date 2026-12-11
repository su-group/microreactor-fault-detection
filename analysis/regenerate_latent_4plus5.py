# -*- coding: utf-8 -*-
"""
Regenerate latent space analysis using BEST WINDOW for each model.
Based on the paper (Table 2 / SI Table S5), uses optimal window per model.
Produces publication-quality figures with unified color scheme.

Model configurations (from the paper (Table 2 / SI Table S5)):
  T-Transformer: W70
  HybridTransformer: W70
  CNN-AE: W80
  V-Transformer: W100
  LSTM-AE: W80
  VAE: W100
  CNN-VAE: W100
  AE: W100
  LSTM-VAE: W100
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import csv
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from src.models import MODELS
from src.data import load_csv, Standardizer, make_windows
from src.main import reconstruction_error
from src.latent_vis import LATENT_FN, extract_latent
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
TRAIN_CSV = os.path.join(ROOT, "data", "normal", "DS0.csv")
DS1_CSV = os.path.join(ROOT, "data", "fault", "DS1.csv")
DS2_CSV = os.path.join(ROOT, "data", "fault", "DS2.csv")
OUT_DIR = os.path.join(ROOT, "results", "latent_space")
os.makedirs(OUT_DIR, exist_ok=True)

STRIDE = 1
BATCH = 64
CALIB_ROWS = 600
ENV_VARS = ["process_temp1", "process_temp2", "process_temp3", "pump2_pressure"]

# Best window per model (from the paper (Table 2 / SI Table S5))
BEST_WINDOW = {
    "T-Transformer": 70,
    "HybridTransformer": 70,
    "CNN-AE": 80,
    "V-Transformer": 100,
    "LSTM-AE": 80,
    "VAE": 100,
    "CNN-VAE": 100,
    "AE": 100,
    "LSTM-VAE": 100
}

# F1 scores from paper Table 4 & 5 (using best windows)
F1_PAPER = {
    "DS1": {
        "T-Transformer": 0.9953, "CNN-AE": 0.9885, "HybridTransformer": 0.9853,
        "V-Transformer": 0.8564, "LSTM-AE": 0.8434, "LSTM-VAE": 0.8336,
        "CNN-VAE": 0.6301, "VAE": 0.6272, "AE": 0.5983
    },
    "DS2": {
        "HybridTransformer": 0.9791, "T-Transformer": 0.9850, "V-Transformer": 0.9802,
        "LSTM-AE": 0.9798, "VAE": 0.9746, "CNN-AE": 0.9715,
        "CNN-VAE": 0.9600, "AE": 0.9685, "LSTM-VAE": 0.9297
    },
}

# Unified publication color scheme (matching paper's blue theme)
C_TRAIN = "#D4E3F7"    # Very pale blue - training data background
C_TN = "#1565C0"       # Deep blue - test normal (matches paper main color)
C_TP = "#2E7D32"       # Dark green - detected fault (semantic: success)
C_FP = "#B71C1C"       # Dark red - false alarm (semantic: error)
C_FN = "#FF8F00"       # Amber - missed fault (semantic: warning)

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",     # 纯白背景
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#BBCCE8",
    "axes.linewidth": 1.2,
    "axes.grid": True,
    "grid.color": "#E8E8E8",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelcolor": "#333333",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "legend.fontsize": 10,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#CCCCCC",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
    "font.size": 10,
})

device = torch.device("cpu")


def to_loader(arr):
    return DataLoader(TensorDataset(torch.from_numpy(arr)), batch_size=BATCH, shuffle=False)


def apply_offset(df, offsets):
    out = df.copy()
    for v, off in offsets.items():
        out[v] = out[v] - off
    return out


def load_fault_file(csv_path):
    df = load_csv(csv_path)
    normal_seg = df[df["fault_phase"] == 0].reset_index(drop=True)
    fault_seg = df[df["fault_phase"] == 1].reset_index(drop=True)
    return normal_seg, fault_seg


all_rows = []

# Load training data once (used for all datasets)
train_df = load_csv(TRAIN_CSV)

for dataset_label, csv_path in [("DS1", DS1_CSV), ("DS2", DS2_CSV)]:
    normal_seg, fault_seg = load_fault_file(csv_path)
    n_calib = min(CALIB_ROWS, len(normal_seg) // 2)
    calib_rows = normal_seg.iloc[:n_calib]
    normal_rest = normal_seg.iloc[n_calib:].reset_index(drop=True)

    stats = {}
    pca_data = {}
    f1_map = F1_PAPER[dataset_label]

    for name, ctor in MODELS.items():
        # Use best window for this model
        window = BEST_WINDOW[name]
        model_file = f"{name}_W{window}.pth"
        ckpt_path = os.path.join(MODELS_DIR, model_file)

        if not os.path.exists(ckpt_path):
            print(f"WARNING: {ckpt_path} not found, skipping {name} W={window}")
            continue

        ckpt = torch.load(ckpt_path, weights_only=False)
        variables = ckpt["variables"]

        # Some checkpoints don't have threshold - use a placeholder
        # (threshold is only needed for TN/TP/FP/FN classification, not for PCA visualization)
        if "threshold" in ckpt:
            threshold = ckpt["threshold"]
        else:
            # Calculate threshold on the fly if missing
            print(f"  WARNING: No threshold in checkpoint for {name}, will calculate from data")
            threshold = None

        scaler = Standardizer()
        scaler.vars_ = variables
        scaler.mean_, scaler.std_ = ckpt["scaler_mean"], ckpt["scaler_std"]
        train_mean_map = dict(zip(variables, scaler.mean_))

        model = ctor(n_vars=len(variables), seq_len=window)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        latent_fn = LATENT_FN[name]

        # Apply session-specific baseline correction to test data
        offsets = {v: calib_rows[v].mean() - train_mean_map[v] for v in ENV_VARS if v in calib_rows.columns}
        normal_adj = apply_offset(normal_rest, offsets)
        fault_adj = apply_offset(fault_seg, offsets)

        # Process training data (no offset needed, already in training distribution)
        train_std = scaler.transform(train_df)
        train_win, _ = make_windows(train_std, window, STRIDE)
        train_win_sub = train_win[::10]  # Subsample more aggressively for training

        # Process test data
        norm_std = scaler.transform(normal_adj)
        norm_win, _ = make_windows(norm_std, window, STRIDE)
        fault_std = scaler.transform(fault_adj)
        fault_win, _ = make_windows(fault_std, window, STRIDE)

        # Subsample for visualization
        norm_win_sub = norm_win[::3]
        fault_win_sub = fault_win[::3]

        # Extract latent representations
        z_train = extract_latent(model, to_loader(train_win_sub), latent_fn, device)
        z_norm = extract_latent(model, to_loader(norm_win_sub), latent_fn, device)
        z_flt = extract_latent(model, to_loader(fault_win_sub), latent_fn, device)

        # Reconstruction error for confusion matrix labels
        err_norm, _ = reconstruction_error(model, to_loader(norm_win_sub), device)
        err_flt, _ = reconstruction_error(model, to_loader(fault_win_sub), device)

        # If threshold was missing, calculate it from training data (95th percentile)
        if threshold is None:
            threshold = np.percentile(err_norm, 95)
            print(f"  Calculated threshold: {threshold:.4f}")

        # PCA projection - fit on all data
        Z = np.vstack([z_train, z_norm, z_flt])
        pca = PCA(n_components=2).fit(Z)
        var_exp = pca.explained_variance_ratio_[:2].sum()
        p_train = pca.transform(z_train)
        pn = pca.transform(z_norm)
        pf = pca.transform(z_flt)

        # Separation metrics
        between = np.linalg.norm(pn.mean(0) - pf.mean(0))
        within_n = np.mean(np.linalg.norm(pn - pn.mean(0), axis=1))
        within_f = np.mean(np.linalg.norm(pf - pf.mean(0), axis=1))
        within_train = np.mean(np.linalg.norm(p_train - p_train.mean(0), axis=1))
        sep = between / ((within_n + within_f) / 2 + 1e-9)

        # Calculate compactness and separation for visualization
        # Compactness: average distance within training-normal cluster (lower = tighter)
        # This reflects threshold calibration reliability since threshold is derived from training data
        compactness = within_train
        # Inter-class separation: distance between test-normal and fault clusters
        # This reflects discriminative power during actual detection
        inter_sep = between

        # Confusion matrix masks
        mask_tn = err_norm <= threshold
        mask_fp = err_norm > threshold
        mask_tp = err_flt > threshold
        mask_fn = err_flt <= threshold

        n_tn, n_fp, n_tp, n_fn = mask_tn.sum(), mask_fp.sum(), mask_tp.sum(), mask_fn.sum()

        stats[name] = dict(
            between=between, within_n=within_n, within_f=within_f, within_train=within_train,
            sep=sep, compactness=compactness, inter_sep=inter_sep,
            var_exp=var_exp, window=window
        )
        pca_data[name] = dict(
            p_train=p_train, pn=pn, pf=pf, mask_tn=mask_tn, mask_fp=mask_fp,
            mask_tp=mask_tp, mask_fn=mask_fn
        )

        print(f"{dataset_label} {name:18s} W={window:3d}  F1={f1_map[name]:.4f}  "
              f"Sep={sep:.3f}  TN={n_tn:4d} FP={n_fp:3d} TP={n_tp:4d} FN={n_fn:3d}")

        all_rows.append(dict(
            dataset=dataset_label, model=name, window=window,
            F1_score=round(f1_map[name], 4),
            separation_ratio=round(sep, 4),
            between_class_dist=round(between, 4),
            within_class_normal=round(within_n, 4),
            within_class_fault=round(within_f, 4),
            within_train=round(within_train, 4),  # 添加这个，用于论文
            compactness=round(compactness, 4),    # 添加这个，用于论文
            inter_sep=round(inter_sep, 4),        # 添加这个，用于论文
            pca_var_explained=round(var_exp, 4),
            TN=int(n_tn), FP=int(n_fp), TP=int(n_tp), FN=int(n_fn)
        ))

    # Order models by F1 score
    names = list(stats.keys())
    order = sorted(names, key=lambda x: f1_map[x], reverse=True)
    rank_map = {n: i for i, n in enumerate(order)}

    # Calculate global axis limits - only for DS1, DS2 uses auto-scaling per subplot
    use_unified_scale = (dataset_label == "DS1")

    if use_unified_scale:
        all_pca_points = []
        for name in names:
            d = pca_data[name]
            all_pca_points.append(d["p_train"])
            all_pca_points.append(d["pn"])
            all_pca_points.append(d["pf"])

        all_pca_points = np.vstack(all_pca_points)

        # DS1 uses 1%-99% percentile for unified scale
        pc1_min, pc1_max = np.percentile(all_pca_points[:, 0], [1, 99])
        pc2_min, pc2_max = np.percentile(all_pca_points[:, 1], [1, 99])

        pc1_range = pc1_max - pc1_min
        pc2_range = pc2_max - pc2_min

        pc1_lim = [pc1_min - 0.15 * pc1_range, pc1_max + 0.15 * pc1_range]
        pc2_lim = [pc2_min - 0.15 * pc2_range, pc2_max + 0.15 * pc2_range]

        print(f"\n{dataset_label} 全局坐标范围 (统一尺度, 1%-99%百分位数):")
        print(f"  PC1: [{pc1_lim[0]:.2f}, {pc1_lim[1]:.2f}]")
        print(f"  PC2: [{pc2_lim[0]:.2f}, {pc2_lim[1]:.2f}]")
    else:
        print(f"\n{dataset_label} 使用自适应坐标范围（每个子图独立缩放）")
    print()

    # ========== Figure 1: First 4 models (2x2 grid) ==========
    fig1 = plt.figure(figsize=(12, 10))

    for idx in range(min(4, len(order))):
        name = order[idx]
        ax = fig1.add_subplot(2, 2, idx + 1)
        d = pca_data[name]
        p_train, pn, pf = d["p_train"], d["pn"], d["pf"]

        # Plot training data first (pale blue background points - increased visibility)
        ax.scatter(p_train[:, 0], p_train[:, 1], s=8, alpha=0.45,
                   c=C_TRAIN, edgecolors="none", zorder=1, rasterized=True)

        # Plot test points by confusion matrix category
        ax.scatter(pn[d["mask_tn"], 0], pn[d["mask_tn"], 1], s=14, alpha=0.65,
                   c=C_TN, edgecolors="none", zorder=2)
        if d["mask_fp"].sum() > 0:
            ax.scatter(pn[d["mask_fp"], 0], pn[d["mask_fp"], 1], s=28, alpha=0.90,
                       c=C_FP, marker="^", edgecolors="#FFFFFF", linewidths=0.6, zorder=4)
        ax.scatter(pf[d["mask_tp"], 0], pf[d["mask_tp"], 1], s=20, alpha=0.80,
                   c=C_TP, marker="x", linewidths=1.5, zorder=3)
        if d["mask_fn"].sum() > 0:
            ax.scatter(pf[d["mask_fn"], 0], pf[d["mask_fn"], 1], s=30, alpha=0.95,
                       c=C_FN, marker="D", edgecolors="#FFFFFF", linewidths=0.6, zorder=5)

        # No colored borders - use uniform gray
        rank = rank_map[name] + 1
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(1.5)
            sp.set_color("#999999")  # 统一灰色边框

        # NO TITLE - will be in figure caption

        # Info box - now with 4 metrics
        info_text = (f"F1: {f1_map[name]:.4f}\n"
                     f"Sep Ratio: {stats[name]['sep']:.2f}\n"
                     f"Compactness: {stats[name]['compactness']:.2f}\n"
                     f"Inter-Sep: {stats[name]['inter_sep']:.2f}")
        ax.text(0.03, 0.97, info_text, transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#CCCCCC", alpha=0.95, lw=1),
                color="#333333", fontweight="medium")

        # Rank badge - 统一蓝色
        ax.text(0.97, 0.03, f"#{rank}", transform=ax.transAxes, fontsize=11,
                ha="right", va="bottom", color="#1565C0", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#1565C0", lw=1.5, alpha=0.95))

        # Set axis limits: unified scale for DS1, auto-scale for DS2
        if use_unified_scale:
            ax.set_xlim(pc1_lim)
            ax.set_ylim(pc2_lim)
        # else: matplotlib auto-scales each subplot independently

        ax.set_xlabel("PC1", fontsize=10, color="#333333", fontweight="medium")
        ax.set_ylabel("PC2", fontsize=10, color="#333333", fontweight="medium")
        ax.grid(True, alpha=0.4)

        # Subplot label (a, b, c, ...)
        ax.text(-0.12, 1.05, f"({chr(97+idx)})", transform=ax.transAxes,
                fontsize=12, fontweight="bold", va="bottom")

    # Legend - matching paper style
    handles = [
        Line2D([], [], marker="o", color=C_TRAIN, ls="", ms=7, markeredgewidth=0, alpha=0.4,
               label="Training Normal"),
        Line2D([], [], marker="o", color=C_TN, ls="", ms=9, markeredgewidth=0,
               label="Test Normal (TN)"),
        Line2D([], [], marker="x", color=C_TP, ls="", ms=10, markeredgewidth=1.5,
               label="Fault Detected (TP)"),
        Line2D([], [], marker="^", color=C_FP, ls="", ms=9, markeredgewidth=0.6, markeredgecolor="white",
               label="False Alarm (FP)"),
        Line2D([], [], marker="D", color=C_FN, ls="", ms=9, markeredgewidth=0.6, markeredgecolor="white",
               label="Missed Fault (FN)"),
    ]
    fig1.legend(handles=handles, loc="lower center", ncol=5, fontsize=10, frameon=True,
                fancybox=True, shadow=False, edgecolor="#BBCCE8",
                bbox_to_anchor=(0.5, 0.01))

    # NO SUPTITLE for paper format
    fig1.tight_layout(rect=[0, 0.04, 1, 0.98])

    out1_part1 = os.path.join(OUT_DIR, f"{dataset_label}_latent_pca_part1.png")
    out1_part1_pdf = os.path.join(OUT_DIR, f"{dataset_label}_latent_pca_part1.pdf")
    fig1.savefig(out1_part1, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig1.savefig(out1_part1_pdf, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig1)
    print(f"[OK] Saved Part 1: {out1_part1}")
    print(f"[OK] Saved Part 1: {out1_part1_pdf}")

    # ========== Figure 2: Last 5 models (3x2 grid, bottom right empty) ==========
    fig2 = plt.figure(figsize=(12, 15))

    for idx in range(4, len(order)):
        name = order[idx]
        # Position: idx 4,5,6,7,8 -> subplot positions 1,2,3,4,5 (leaving position 6 empty)
        ax = fig2.add_subplot(3, 2, idx - 4 + 1)
        d = pca_data[name]
        p_train, pn, pf = d["p_train"], d["pn"], d["pf"]

        # Plot training data first (pale blue background points - increased visibility)
        ax.scatter(p_train[:, 0], p_train[:, 1], s=8, alpha=0.45,
                   c=C_TRAIN, edgecolors="none", zorder=1, rasterized=True)

        # Plot test points by confusion matrix category
        ax.scatter(pn[d["mask_tn"], 0], pn[d["mask_tn"], 1], s=14, alpha=0.65,
                   c=C_TN, edgecolors="none", zorder=2)
        if d["mask_fp"].sum() > 0:
            ax.scatter(pn[d["mask_fp"], 0], pn[d["mask_fp"], 1], s=28, alpha=0.90,
                       c=C_FP, marker="^", edgecolors="#FFFFFF", linewidths=0.6, zorder=4)
        ax.scatter(pf[d["mask_tp"], 0], pf[d["mask_tp"], 1], s=20, alpha=0.80,
                   c=C_TP, marker="x", linewidths=1.5, zorder=3)
        if d["mask_fn"].sum() > 0:
            ax.scatter(pf[d["mask_fn"], 0], pf[d["mask_fn"], 1], s=30, alpha=0.95,
                       c=C_FN, marker="D", edgecolors="#FFFFFF", linewidths=0.6, zorder=5)

        # No colored borders - use uniform gray
        rank = rank_map[name] + 1
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(1.5)
            sp.set_color("#999999")

        # Info box
        info_text = (f"F1: {f1_map[name]:.4f}\n"
                     f"Sep Ratio: {stats[name]['sep']:.2f}\n"
                     f"Compactness: {stats[name]['compactness']:.2f}\n"
                     f"Inter-Sep: {stats[name]['inter_sep']:.2f}")
        ax.text(0.03, 0.97, info_text, transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#CCCCCC", alpha=0.95, lw=1),
                color="#333333", fontweight="medium")

        # Rank badge
        ax.text(0.97, 0.03, f"#{rank}", transform=ax.transAxes, fontsize=11,
                ha="right", va="bottom", color="#1565C0", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#1565C0", lw=1.5, alpha=0.95))

        # Set axis limits
        if use_unified_scale:
            ax.set_xlim(pc1_lim)
            ax.set_ylim(pc2_lim)

        ax.set_xlabel("PC1", fontsize=10, color="#333333", fontweight="medium")
        ax.set_ylabel("PC2", fontsize=10, color="#333333", fontweight="medium")
        ax.grid(True, alpha=0.4)

        # Subplot label (e, f, g, h, i)
        ax.text(-0.12, 1.05, f"({chr(97+idx)})", transform=ax.transAxes,
                fontsize=12, fontweight="bold", va="bottom")

    # Legend for part 2
    fig2.legend(handles=handles, loc="lower center", ncol=5, fontsize=10, frameon=True,
                fancybox=True, shadow=False, edgecolor="#BBCCE8",
                bbox_to_anchor=(0.5, 0.01))

    fig2.tight_layout(rect=[0, 0.04, 1, 0.98])

    out1_part2 = os.path.join(OUT_DIR, f"{dataset_label}_latent_pca_part2.png")
    out1_part2_pdf = os.path.join(OUT_DIR, f"{dataset_label}_latent_pca_part2.pdf")
    fig2.savefig(out1_part2, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig2.savefig(out1_part2_pdf, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig2)
    print(f"[OK] Saved Part 2: {out1_part2}")
    print(f"[OK] Saved Part 2: {out1_part2_pdf}")

    # ========== Figure 2: Separation Ratio Bar Chart ==========
    fig2, ax2 = plt.subplots(figsize=(12, 6.5))
    xs = np.arange(len(order))

    # Use uniform blue color for all bars
    bars = ax2.bar(xs, [stats[n]["sep"] for n in order], color="#1565C0",
                   edgecolor="#333333", linewidth=1.2, alpha=0.85)

    # X-axis labels with F1 and window info
    labels = [f"{n}\n(W={stats[n]['window']}, F1={f1_map[n]:.3f})" for n in order]
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, rotation=40, ha="right", fontsize=9.5)

    ax2.set_ylabel("Latent Space Separation Ratio", fontsize=12, fontweight="bold")
    ax2.set_title(
        f"Latent Separation vs. Detection Performance - {dataset_label}\n"
        f"Models Ordered by F1 Score (Using Best Window per Model)",
        fontsize=13, fontweight="bold", pad=15
    )

    # Value labels on bars
    for bar, n in zip(bars, order):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, height + 0.05,
                f"{stats[n]['sep']:.2f}", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color="#1A3560")

    ax2.set_ylim(0, max(stats[n]["sep"] for n in order) * 1.22)
    ax2.grid(axis="y", alpha=0.6)
    fig2.tight_layout()

    out2 = os.path.join(OUT_DIR, f"{dataset_label}_separation_bar_optimized.png")
    fig2.savefig(out2, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig2)
    print(f"[OK] Saved: {out2}")

# Save summary CSV
csv_out = os.path.join(OUT_DIR, "latent_analysis_summary.csv")
with open(csv_out, "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
    w.writeheader()
    w.writerows(all_rows)
print(f"\n[OK] Summary saved: {csv_out}")
print("\n" + "="*80)
print("Latent space analysis complete using BEST WINDOW per model!")
print(f"Output directory: {OUT_DIR}")
print(f"Models source: {MODELS_DIR}")
print("="*80)
