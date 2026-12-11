# -*- coding: utf-8 -*-
"""
Train the reconstruction models on the normal dataset DS0 and save
self-contained checkpoints (weights, scaler, variable list, alarm threshold).

Protocol (paper Sections 2.4, 2.7-2.8):
  * windows (stride 1) are built from the whole standardised DS0 sequence and
    split chronologically 60% / 10% / 30% (train / validation / test windows);
    only the first two are used for fitting and early stopping
  * Adam, lr 1e-4, batch 64, <= 100 epochs, early stopping with patience 5 on
    validation loss, weights of the best validation epoch are restored
  * fixed seed 42, one run per model
  * the scaler is fitted on ALL of DS0; the alarm threshold is the 99.99th
    percentile of the reconstruction error over ALL DS0 windows

Usage
  python training/train_models.py --out models                      # 9 models at their paper windows
  python training/train_models.py --models AE VAE --windows 70 80 100 --out my_models
"""
import argparse, os, sys, time, gc
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_csv, select_variables, Standardizer, make_windows
from src.models import MODELS

PAPER_WINDOW = {"T-Transformer": 70, "HybridTransformer": 70, "CNN-AE": 80,
                "V-Transformer": 100, "LSTM-AE": 80, "VAE": 100,
                "CNN-VAE": 100, "AE": 100, "LSTM-VAE": 100}
SEED, BATCH, EPOCHS, LR, PATIENCE, CONFIDENCE = 42, 64, 100, 1e-4, 5, 99.99
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit(model, tr, va, verbose=True):
    """Train model with early stopping and return model, best val loss, epochs, and history.

    Args:
        model: PyTorch model
        tr: training DataLoader
        va: validation DataLoader
        verbose: if True, print loss every epoch

    Returns:
        model: trained model (weights restored to best validation epoch)
        best: best validation loss
        n_ep: number of epochs trained
        history: list of dicts with epoch, train_loss, val_loss
    """
    opt, lossf = torch.optim.Adam(model.parameters(), lr=LR), nn.MSELoss()
    best, best_state, wait, n_ep = float("inf"), None, 0, 0
    history = []

    for _ in range(EPOCHS):
        n_ep += 1

        # Training phase
        model.train()
        train_loss = 0.0
        for (xb,) in tr:
            xb = xb.to(device)
            opt.zero_grad()
            lossf(model(xb), xb).backward()
            opt.step()
            train_loss += lossf(model(xb), xb).item() * xb.size(0)
        train_loss /= len(tr.dataset)

        # Validation phase
        model.eval()
        v = 0.0
        with torch.no_grad():
            for (xb,) in va:
                xb = xb.to(device)
                v += lossf(model(xb), xb).item() * xb.size(0)
        v /= len(va.dataset)

        # Record history
        history.append({"epoch": n_ep, "train_loss": train_loss, "val_loss": v})

        if verbose:
            print(f"    Epoch {n_ep:3d} | Train: {train_loss:.6f} | Val: {v:.6f}", end="")

        # Early stopping check
        if v < best - 1e-7:
            best, wait = v, 0
            # clone: state_dict() returns live references that keep changing
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            if verbose:
                print(" *")  # Mark best epoch
        else:
            wait += 1
            if verbose:
                print()
            if wait >= PATIENCE:
                if verbose:
                    print(f"    Early stopping at epoch {n_ep} (best val: {best:.6f})")
                break

    model.load_state_dict(best_state)
    return model, best, n_ep, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(PAPER_WINDOW))
    ap.add_argument("--windows", nargs="+", type=int, default=None,
                    help="default: each model's paper window")
    ap.add_argument("--out", default=os.path.join(ROOT, "models"))
    ap.add_argument("--force", action="store_true", help="retrain even if the file exists")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = load_csv(os.path.join(ROOT, "data", "normal", "DS0.csv"))
    variables, _ = select_variables(df)
    scaler = Standardizer().fit(df, variables)
    std = scaler.transform(df)
    summary = []
    for name in a.models:
        for w in (a.windows or [PAPER_WINDOW[name]]):
            path = os.path.join(a.out, f"{name}_W{w}.pth")
            if os.path.exists(path) and not a.force:
                print(f"skip existing {path}"); continue
            torch.manual_seed(SEED); np.random.seed(SEED)
            if torch.cuda.is_available(): torch.cuda.manual_seed(SEED)
            win, _ = make_windows(std, w, stride=1)
            n = len(win); i_tr, i_va = int(n * .6), int(n * .7)
            mk = lambda x, sh: DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32)),
                                          batch_size=BATCH, shuffle=sh)
            model = MODELS[name](n_vars=len(variables), seq_len=w).to(device)
            n_par = sum(p.numel() for p in model.parameters())
            print(f"\n{name} @ W{w} ({n_par:,} parameters)")
            print(f"{'='*70}")
            t0 = time.time()
            model, best_val, n_ep, history = fit(model, mk(win[:i_tr], True), mk(win[i_tr:i_va], False), verbose=True)
            dt = time.time() - t0
            print(f"{'='*70}")
            print(f"Training completed in {dt:.1f}s ({n_ep} epochs)")
            model.eval(); errs = []
            with torch.no_grad():
                for (xb,) in mk(win, False):
                    xb = xb.to(device); errs.extend(((xb - model(xb)) ** 2).mean(dim=(1, 2)).cpu().numpy())
            thr = float(np.percentile(np.array(errs), CONFIDENCE))
            # Save checkpoint with training history
            torch.save({"model_state_dict": model.state_dict(), "model_name": name, "window": w,
                        "n_params": n_par, "train_time": dt, "threshold": thr, "seed": SEED,
                        "variables": variables, "scaler_mean": scaler.mean_.tolist(),
                        "scaler_std": scaler.std_.tolist(), "confidence": CONFIDENCE,
                        "epochs_trained": n_ep, "best_val_loss": best_val,
                        "training_history": history}, path)

            # Save training history as CSV
            hist_path = path.replace(".pth", "_history.csv")
            pd.DataFrame(history).to_csv(hist_path, index=False)

            print(f"Saved checkpoint: {path}")
            print(f"Saved history:    {hist_path}")
            print(f"Threshold (p99.99): {thr:.6f}\n")
            summary.append(dict(model=name, window=w, n_params=n_par, epochs=n_ep,
                                train_time_s=round(dt, 1), threshold=thr))
            del model; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
    if summary:
        pd.DataFrame(summary).to_csv(os.path.join(a.out, "training_summary.csv"), index=False)


if __name__ == "__main__":
    main()
