"""
Latent space visualization for all trained models.

For each model, extract the latent/encoded representation of:
    - normal data (training distribution)
    - fault pre-fault segment (steady state before fault)
    - fault segment (after pump 3 stops)

Then reduce to 2D via PCA (fast, preserves global structure) and t-SNE
(reveals clusters), and plot them colour-coded.

Latent extraction strategy per model type:
    AE/CNN-AE/LSTM-AE     : output of the encoder
    VAE/CNN-VAE/LSTM-VAE   : mu (mean of the variational posterior)
    T-/V-/Our Transformer  : mean-pooled output of the encoder layers
                             (before the projection back to input dims)

Output:
    outputs/latent_space/<name>/  pca.png, tsne.png
    outputs/latent_space/combined_pca.png   all models side-by-side

Run:  python -m src.latent_vis
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .main import (ROOT, NORMAL_CSV, FAULT_CSV, WINDOW, STRIDE, BATCH, SEED,
                   set_seed)
from .data import load_csv, Standardizer, make_windows
from .models import MODELS

COMP_DIR = os.path.join(ROOT, "outputs", "comparison")
OUT_DIR = os.path.join(ROOT, "outputs", "latent_space")


# ---- latent extraction hooks per model type ----

def get_latent_ae(model, x):
    """AE: encoder output (flattened window -> latent vector)."""
    b = x.size(0)
    return model.encoder(x.reshape(b, -1))

def get_latent_vae(model, x):
    """VAE: mu vector (mean of variational posterior)."""
    b = x.size(0)
    h = model.enc(x.reshape(b, -1))
    return model.fc_mu(h)

def get_latent_cnn_ae(model, x):
    """CNN-AE: encoder output, global-avg-pooled over time."""
    h = model.encoder(x.transpose(1, 2))   # (b, channels, t')
    return h.mean(dim=2)                    # (b, channels)

def get_latent_cnn_vae(model, x):
    """CNN-VAE: mu vector."""
    b = x.size(0)
    h = model.enc(x.transpose(1, 2))
    return model.fc_mu(h.reshape(b, -1))

def get_latent_lstm_ae(model, x):
    """LSTM-AE: final hidden state of encoder."""
    _, (h, _) = model.encoder(x)
    return h[-1]                            # (b, hidden)

def get_latent_lstm_vae(model, x):
    """LSTM-VAE: mu vector."""
    _, (h, _) = model.encoder(x)
    ctx = h[-1]
    return model.fc_mu(ctx)

def get_latent_t_transformer(model, x):
    """T-Transformer: mean-pool the encoder output over time axis."""
    h = model.embed(x) + model.pos.unsqueeze(0)
    for layer in model.layers:
        h = layer(h)
    return h.mean(dim=1)                    # (b, d_model)

def get_latent_v_transformer(model, x):
    """V-Transformer: mean-pool the encoder output over variable axis."""
    v = x.transpose(1, 2)
    v = model.embed(v) + model.pos.unsqueeze(0)
    for layer in model.layers:
        v = layer(v)
    return v.mean(dim=1)                    # (b, d_model)

def get_latent_hybrid(model, x):
    """Our model (hybrid): mean-pool after cross-variate layers."""
    h = model.time_embed(x) + model.time_pos.unsqueeze(0)
    for layer in model.time_layers:
        h = layer(h)
    h = model.time_proj(h)
    v = h.transpose(1, 2)
    v = model.var_embed(v) + model.var_pos.unsqueeze(0)
    for layer in model.var_layers:
        v = layer(v)
    return v.mean(dim=1)                    # (b, d_model)


LATENT_FN = {
    "AE": get_latent_ae,
    "VAE": get_latent_vae,
    "CNN-AE": get_latent_cnn_ae,
    "CNN-VAE": get_latent_cnn_vae,
    "LSTM-AE": get_latent_lstm_ae,
    "LSTM-VAE": get_latent_lstm_vae,
    "T-Transformer": get_latent_t_transformer,
    "V-Transformer": get_latent_v_transformer,
    "HybridTransformer": get_latent_hybrid,
}


def extract_latent(model, loader, latent_fn, device):
    """Run all windows through the model's encoder and collect latent vectors."""
    model.eval()
    zs = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            z = latent_fn(model, xb)
            zs.append(z.cpu().numpy())
    return np.concatenate(zs, axis=0)


def main():
    set_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cpu")

    # Load & prepare data (same as training)
    any_ckpt = torch.load(os.path.join(COMP_DIR, "AE", "model.pt"),
                          weights_only=False)
    variables = any_ckpt["variables"]
    scaler = Standardizer()
    scaler.vars_ = variables
    scaler.mean_, scaler.std_ = any_ckpt["mean"], any_ckpt["std"]

    normal_df = load_csv(NORMAL_CSV)
    fault_df = load_csv(FAULT_CSV)
    fault_phase = fault_df["fault_phase"].values

    normal_std = scaler.transform(normal_df)
    fault_std = scaler.transform(fault_df)
    norm_win, _ = make_windows(normal_std, WINDOW, STRIDE)
    fault_win, fault_end = make_windows(fault_std, WINDOW, STRIDE)

    # subsample normal for speed/visibility (every 10th window)
    norm_sub = norm_win[::10]
    # split fault into pre-fault and fault segment
    fp = fault_phase[fault_end]
    fault_pre_win = fault_win[fp == 0][::5]
    fault_seg_win = fault_win[fp == 1][::5]

    to_loader = lambda a: DataLoader(TensorDataset(torch.from_numpy(a)),
                                     batch_size=BATCH, shuffle=False)
    print(f"samples: normal={len(norm_sub)}  fault_pre={len(fault_pre_win)}  "
          f"fault_seg={len(fault_seg_win)}")

    fig_pca, axes_pca = plt.subplots(3, 3, figsize=(15, 14))

    for idx, (name, ctor) in enumerate(MODELS.items()):
        ckpt_path = os.path.join(COMP_DIR, name, "model.pt")
        if not os.path.exists(ckpt_path):
            continue
        model_dir = os.path.join(OUT_DIR, name)
        os.makedirs(model_dir, exist_ok=True)

        ckpt = torch.load(ckpt_path, weights_only=False)
        model = ctor(n_vars=len(variables), seq_len=WINDOW)
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()
        latent_fn = LATENT_FN[name]

        z_norm = extract_latent(model, to_loader(norm_sub), latent_fn, device)
        z_pre = extract_latent(model, to_loader(fault_pre_win), latent_fn, device)
        z_flt = extract_latent(model, to_loader(fault_seg_win), latent_fn, device)
        print(f"{name:14s} latent dim={z_norm.shape[1]}")

        # PCA on all combined
        Z = np.vstack([z_norm, z_pre, z_flt])
        pca = PCA(n_components=2).fit(Z)
        pn, pp, pf = pca.transform(z_norm), pca.transform(z_pre), pca.transform(z_flt)

        # per-model PCA plot
        plt.figure(figsize=(7, 6))
        plt.scatter(pn[:, 0], pn[:, 1], s=10, alpha=0.5, label="normal", c="tab:blue")
        plt.scatter(pp[:, 0], pp[:, 1], s=10, alpha=0.5, label="fault pre-fault", c="tab:green")
        plt.scatter(pf[:, 0], pf[:, 1], s=14, alpha=0.7, label="fault segment", c="tab:red", marker="x")
        plt.xlabel("PC1"); plt.ylabel("PC2"); plt.legend()
        plt.title(f"{name}: latent space PCA")
        plt.tight_layout(); plt.savefig(os.path.join(model_dir, "pca.png"), dpi=120)
        plt.close()

        # t-SNE plot
        tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca")
        T = tsne.fit_transform(Z)
        tn, tp_, tf_ = T[:len(z_norm)], T[len(z_norm):len(z_norm)+len(z_pre)], T[-len(z_flt):]
        plt.figure(figsize=(7, 6))
        plt.scatter(tn[:, 0], tn[:, 1], s=10, alpha=0.5, label="normal", c="tab:blue")
        plt.scatter(tp_[:, 0], tp_[:, 1], s=10, alpha=0.5, label="fault pre-fault", c="tab:green")
        plt.scatter(tf_[:, 0], tf_[:, 1], s=14, alpha=0.7, label="fault segment", c="tab:red", marker="x")
        plt.xlabel("t-SNE 1"); plt.ylabel("t-SNE 2"); plt.legend()
        plt.title(f"{name}: latent space t-SNE")
        plt.tight_layout(); plt.savefig(os.path.join(model_dir, "tsne.png"), dpi=120)
        plt.close()

        # add to combined figure
        ax = axes_pca.flat[idx]
        ax.scatter(pn[:, 0], pn[:, 1], s=4, alpha=0.4, c="tab:blue")
        ax.scatter(pp[:, 0], pp[:, 1], s=4, alpha=0.4, c="tab:green")
        ax.scatter(pf[:, 0], pf[:, 1], s=8, alpha=0.6, c="tab:red", marker="x")
        ax.set_title(name, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    # combined legend
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', color='tab:blue', ls='', ms=5, label='normal'),
               Line2D([], [], marker='o', color='tab:green', ls='', ms=5, label='fault pre-fault'),
               Line2D([], [], marker='x', color='tab:red', ls='', ms=6, label='fault segment')]
    fig_pca.legend(handles=handles, loc="lower center", ncol=3, fontsize=10)
    fig_pca.suptitle("Latent space PCA — all models", fontsize=13)
    fig_pca.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig_pca.savefig(os.path.join(OUT_DIR, "combined_pca.png"), dpi=120)
    plt.close(fig_pca)
    print(f"\nsaved latent visualizations to {OUT_DIR}")


if __name__ == "__main__":
    main()
