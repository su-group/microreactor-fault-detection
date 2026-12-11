"""
End-to-end fault detection for the microreactor dataset, following the
method of Chen et al. (Chem. Eng. Sci. 312, 2025, 121712).

Pipeline (paper Section 2.5):
  Step 1  collect normal data                          -> normal CSV
  Step 2  standardize + fixed-length windowing         -> Standardizer, make_windows
  Step 3  train on normal (6:1:3 train/val/test split) with early stopping
  Step 4  compute percentile threshold on all normal reconstruction errors
  Step 5  load + standardize fault data
  Step 6  window fault data in chronological order
  Step 7  reconstruct, compare error vs threshold, raise alarm; attribute
          the fault to the variable(s) with the largest reconstruction loss.

Run:  python -m src.main         (from project root)
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from .data import (load_csv, select_variables, Standardizer, make_windows)
from .model import HybridTransformer

# ----------------------------- configuration -----------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NORMAL_CSV = os.path.join(ROOT, "data", "normal", "DS0.csv")
FAULT_CSV = os.path.join(ROOT, "data", "fault", "DS1.csv")
OUT_DIR = os.path.join(ROOT, "outputs")

WINDOW = 60          # window length l (60 s at 1 Hz ~ 1 min span)
STRIDE = 1
BATCH = 64
EPOCHS = 100
LR = 1e-4            # paper: 0.0001, Adam
PATIENCE = 5         # early stopping (paper: 5 epochs)
CONFIDENCE = 99.99   # percentile threshold confidence (paper)
SEED = 42

# Since we now use the cropped fault file that starts from steady state
# (no cold start transient), no arming delay is needed.
ARM_SETTLE = 0


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def reconstruction_error(model, loader, device):
    """Per-sample MSE error and per-variable MSE error."""
    model.eval()
    errs, var_errs = [], []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            rec = model(xb)
            se = (rec - xb) ** 2                 # (b, seq, vars)
            errs.append(se.mean(dim=(1, 2)).cpu().numpy())
            var_errs.append(se.mean(dim=1).cpu().numpy())   # (b, vars)
    return np.concatenate(errs), np.concatenate(var_errs)


def train(model, train_loader, val_loader, device, beta=1e-3):
    """Train on normal data with MSE loss, Adam, early stopping (paper 2.5).

    For variational models (`model.is_vae`), the loss is MSE + beta * KL.
    """
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    is_vae = getattr(model, "is_vae", False)
    best_val, best_state, wait = float("inf"), None, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for (xb,) in train_loader:
            xb = xb.to(device)
            opt.zero_grad()
            rec = model(xb)
            loss = loss_fn(rec, xb)
            if is_vae and model.last_kl is not None:
                loss = loss + beta * model.last_kl
            loss.backward()
            opt.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(train_loader.dataset)

        # validation (reconstruction MSE only, for fair comparison/early stop)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(device)
                val_loss += loss_fn(model(xb), xb).item() * xb.size(0)
        val_loss /= len(val_loader.dataset)
        history.append({"epoch": epoch, "train": tr_loss, "val": val_loss})
        print(f"  epoch {epoch:3d}  train {tr_loss:.5f}  val {val_loss:.5f}")

        if val_loss < best_val - 1e-7:
            best_val, best_state, wait = val_loss, {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  early stopping at epoch {epoch} (best val {best_val:.5f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def find_alarm_window(errors, end_idx, threshold, persistence=1, arm_after=0):
    """Index of the first window whose error exceeds the threshold, after arming.

    `arm_after` requires the error to first settle (stay below threshold) for
    that many consecutive windows before alarms are considered — this skips a
    start-up transient and matches how an FDD monitor is armed once the process
    reaches its normal operating regime. `persistence` consecutive
    over-threshold windows are then required to declare an alarm (rejects
    single-sample spikes). Returns the end index in the original series, or None.
    """
    below = errors <= threshold
    armed = (arm_after == 0)
    settle = 0
    run = 0
    for i in range(len(errors)):
        if not armed:
            settle = settle + 1 if below[i] else 0
            if settle >= arm_after:
                armed = True
            continue
        run = run + 1 if errors[i] > threshold else 0
        if run >= persistence:
            return end_idx[i - persistence + 1]
    return None


def evaluate_and_report(variables, normal_err, test_err, fault_err, fault_var_err,
                        fault_end, fault_phase, onset, alarm_row, threshold,
                        history, scaler, model, out_dir, model_name):
    """Compute detection metrics, attribute the fault variable, save plots.

    All artifacts are written under `out_dir`; `model_name` is used in titles.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)

    # ---- detection outcome (paper Section 2.5 definitions) ----
    sample_rate = 1.0  # ~1 Hz acquisition
    report = {"model": model_name, "threshold": threshold,
              "confidence": CONFIDENCE, "window": WINDOW}

    if alarm_row is None:
        outcome = "FALSE NEGATIVE (missed detection)"
        delay = None
    elif onset is not None and alarm_row < onset:
        outcome = "FALSE ALARM (alarm before fault onset)"
        delay = None
    else:
        outcome = "CORRECT DETECTION"
        delay = (alarm_row - onset) / sample_rate if onset is not None else None

    report["outcome"] = outcome
    report["alarm_row"] = None if alarm_row is None else int(alarm_row)
    report["onset_row"] = None if onset is None else int(onset)
    report["detection_delay_s"] = None if delay is None else float(delay)

    print("\n" + "=" * 60)
    print("DETECTION RESULT")
    print("=" * 60)
    print(f"  outcome           : {outcome}")
    print(f"  fault onset row   : {onset}")
    print(f"  alarm at row      : {alarm_row}")
    if delay is not None:
        print(f"  detection delay   : {delay:.1f} s")

    # ---- variable attribution (paper Section 3.4): biggest loss = source ----
    # average per-variable reconstruction loss over the alarmed/fault region
    if alarm_row is not None:
        mask = fault_end >= alarm_row
    else:
        mask = fault_end >= (onset if onset else 0)
    if mask.any():
        contrib = fault_var_err[mask].mean(axis=0)
    else:
        contrib = fault_var_err.mean(axis=0)
    order = np.argsort(contrib)[::-1]
    print("\n  variable attribution (mean reconstruction loss, fault region):")
    attribution = {}
    for r in order:
        attribution[variables[r]] = float(contrib[r])
        print(f"    {variables[r]:18s} {contrib[r]:.4f}")
    report["top_fault_variable"] = variables[order[0]]
    report["attribution"] = attribution

    # ---- window-level confusion on the fault file ----
    # a window is "truly faulty" if its end index is in the fault phase
    true_fault = fault_phase[fault_end] == 1
    pred_fault = fault_err > threshold
    tp = int((pred_fault & true_fault).sum())
    fp = int((pred_fault & ~true_fault).sum())
    tn = int((~pred_fault & ~true_fault).sum())
    fn = int((~pred_fault & true_fault).sum())
    acc = (tp + tn) / max(1, len(true_fault))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    report["window_metrics"] = {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
                                "accuracy": acc, "precision": prec,
                                "recall": rec, "f1": f1}
    report["heldout_normal_false_alarm"] = int((test_err > threshold).sum())
    report["heldout_normal_windows"] = int(len(test_err))
    print(f"\n  window-level: TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"  accuracy={acc:.3f}  precision={prec:.3f}  recall={rec:.3f}  f1={f1:.3f}")

    # ---- plots ----
    # 1) training loss curves
    if history:
        ep = [h["epoch"] for h in history]
        plt.figure(figsize=(6, 4))
        plt.plot(ep, [h["train"] for h in history], label="train")
        plt.plot(ep, [h["val"] for h in history], label="val")
        plt.xlabel("epoch"); plt.ylabel("MSE loss"); plt.legend()
        plt.title(f"{model_name}: training loss"); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=120)
        plt.close()

    # 2) reconstruction error timeline on fault data
    plt.figure(figsize=(10, 4))
    t = fault_end
    plt.plot(t, fault_err, lw=0.8, label="reconstruction error")
    plt.axhline(threshold, color="r", ls="--", label=f"threshold (P{CONFIDENCE})")
    if onset is not None:
        plt.axvline(onset, color="orange", ls=":", label="fault onset")
    if alarm_row is not None:
        plt.axvline(alarm_row, color="g", ls="-.", label="alarm")
    plt.xlabel("sample (row index)"); plt.ylabel("reconstruction error (MSE)")
    plt.title(f"{model_name}: reconstruction error vs threshold")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fault_detection.png"), dpi=120)
    plt.close()

    # 3) per-variable contribution bar
    plt.figure(figsize=(8, 4))
    plt.bar([variables[r] for r in order], [contrib[r] for r in order])
    plt.xticks(rotation=45, ha="right"); plt.ylabel("mean recon loss")
    plt.title(f"{model_name}: variable attribution (fault region)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "variable_attribution.png"), dpi=120)
    plt.close()

    # ---- save model + report ----
    torch.save({"model_state": model.state_dict(),
                "variables": variables,
                "mean": scaler.mean_, "std": scaler.std_,
                "window": WINDOW, "threshold": threshold},
               os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"\nsaved model, report.json and 3 plots to {out_dir}")
    return report


def prepare_data():
    """Load, standardize and window the normal+fault data once.

    Returns a dict reused across all models so the comparison is fair
    (identical variables, splits, scaler, windows).
    """
    normal_df = load_csv(NORMAL_CSV)
    variables, dropped = select_variables(normal_df)
    print(f"selected {len(variables)} variables: {variables}")
    print(f"dropped: {dropped}")

    scaler = Standardizer().fit(normal_df, variables)
    normal_std = scaler.transform(normal_df)
    norm_win, norm_end = make_windows(normal_std, WINDOW, STRIDE)

    n = len(norm_win)
    i_tr, i_va = int(n * 0.6), int(n * 0.7)
    X_tr, X_va, X_te = norm_win[:i_tr], norm_win[i_tr:i_va], norm_win[i_va:]
    print(f"normal windows {norm_win.shape}  split train {len(X_tr)} "
          f"val {len(X_va)} test {len(X_te)}")

    fault_df = load_csv(FAULT_CSV)
    fault_std = scaler.transform(fault_df)
    fault_win, fault_end = make_windows(fault_std, WINDOW, STRIDE)
    fault_phase = fault_df["fault_phase"].values
    onset = int(np.argmax(fault_phase == 1)) if (fault_phase == 1).any() else None
    print(f"fault windows {fault_win.shape}  fault onset row {onset}")

    return dict(variables=variables, scaler=scaler,
                norm_win=norm_win, X_tr=X_tr, X_va=X_va, X_te=X_te,
                fault_win=fault_win, fault_end=fault_end,
                fault_phase=fault_phase, onset=onset)


def run_one(model_ctor, name, out_dir, data, device):
    """Train one model on the shared data and run detection; save to out_dir."""
    set_seed(SEED)   # reset so each model starts from the same init/regime
    variables = data["variables"]

    to_loader = lambda a, sh: DataLoader(
        TensorDataset(torch.from_numpy(a)), batch_size=BATCH, shuffle=sh)
    train_loader = to_loader(data["X_tr"], True)
    val_loader = to_loader(data["X_va"], False)

    model = model_ctor(n_vars=len(variables), seq_len=WINDOW).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== {name} === params={n_params:,}")
    history = train(model, train_loader, val_loader, device)

    # threshold from ALL normal reconstruction errors
    normal_err, _ = reconstruction_error(model, to_loader(data["norm_win"], False), device)
    threshold = float(np.percentile(normal_err, CONFIDENCE))
    test_err, _ = reconstruction_error(model, to_loader(data["X_te"], False), device)

    fault_err, fault_var_err = reconstruction_error(
        model, to_loader(data["fault_win"], False), device)
    alarm_row = find_alarm_window(fault_err, data["fault_end"], threshold,
                                  persistence=3, arm_after=ARM_SETTLE)

    report = evaluate_and_report(
        variables, normal_err, test_err, fault_err, fault_var_err,
        data["fault_end"], data["fault_phase"], data["onset"], alarm_row,
        threshold, history, data["scaler"], model, out_dir, name)
    report["n_params"] = int(n_params)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    return report


def main():
    """Run only the hybrid 'Our model' (single-model entry point)."""
    from .model import HybridTransformer
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    data = prepare_data()
    run_one(HybridTransformer, "HybridTransformer", OUT_DIR, data, device)


if __name__ == "__main__":
    main()

