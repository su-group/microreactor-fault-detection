# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "variable_attribution")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

MODEL_ORDER = ["T-Transformer", "HybridTransformer", "V-Transformer",
               "CNN-AE", "CNN-VAE", "LSTM-AE", "LSTM-VAE", "AE", "VAE"]
VAR_ORDER = ["process_temp1", "process_temp2", "process_temp3", "bath_temp",
             "pump1_flow_rate", "pump2_flow_rate", "pump3_flow_rate",
             "pump1_pressure", "pump2_pressure", "pump3_pressure"]
ENV_VARS = ["process_temp1", "process_temp2", "process_temp3", "pump2_pressure"]

# Read data
df_attr = pd.read_csv(os.path.join(OUT_DIR, "variable_attribution_full.csv"))

# Generate two separate figures
for ds in ["DS1", "DS2"]:
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    sub = df_attr[df_attr.dataset == ds].copy()
    mat = np.full((len(MODEL_ORDER), len(VAR_ORDER)), np.nan)
    for i, m in enumerate(MODEL_ORDER):
        for j, v in enumerate(VAR_ORDER):
            row = sub[(sub.model == m) & (sub.variable == v)]
            if len(row):
                mat[i, j] = max(row.contrast.values[0], 1e-6)  # guard log(0)

    im = ax.imshow(np.log10(mat), cmap="YlOrRd", aspect="auto",
                    vmin=np.log10(1e-3), vmax=np.log10(np.nanmax(mat)))
    ax.set_xticks(range(len(VAR_ORDER)))
    ax.set_xticklabels(VAR_ORDER, rotation=45, ha="right")
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels(MODEL_ORDER)

    # NO TITLE - will be in figure caption

    # annotate cells with the real (non-log) value
    for i in range(len(MODEL_ORDER)):
        for j in range(len(VAR_ORDER)):
            val = mat[i, j]
            if np.isnan(val):
                continue
            txt = f"{val:.2g}"
            color = "white" if np.log10(val) > (np.log10(1e-3) + np.log10(np.nanmax(mat))) / 2 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=color)

    # highlight the 4 corrected (ENV_VARS) columns with a box
    for j, v in enumerate(VAR_ORDER):
        if v in ENV_VARS:
            ax.add_patch(plt.Rectangle((j - 0.5, -0.5), 1, len(MODEL_ORDER),
                                        fill=False, edgecolor="blue", lw=1.5))

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log$_{10}$(contrast)")

    plt.tight_layout()
    heatmap_path = os.path.join(OUT_DIR, f"fig_variable_attribution_{ds}.png")
    heatmap_pdf = os.path.join(OUT_DIR, f"fig_variable_attribution_{ds}.pdf")
    plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    plt.savefig(heatmap_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved: {heatmap_path}")
    print(f"Saved: {heatmap_pdf}")


