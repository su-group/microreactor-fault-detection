# Model checkpoints

Nine models, each saved at the window length used for the results in the paper (Tables 2, 4, 5; SI Table S5).
All were trained on DS0 only (`training/train_models.py`, seed 42, one run per model).

| Model | Window | Parameters | Alarm threshold (P99.99 on DS0) | DS1 F1 | DS1 delay (s) | DS2 F1 | DS2 delay (s) | File | Size |
|---|---|---|---|---|---|---|---|---|---|
| T-Transformer | 70 | 952,990 | 0.0916 | 0.9953 | 18 | 0.9850 | 41 | `T-Transformer_W70.pth` | 3786 KB |
| HybridTransformer | 70 | 972,800 | 0.3977 | 0.9853 | 56 | 0.9791 | 57 | `HybridTransformer_W70.pth` | 3870 KB |
| V-Transformer | 100 | 1,973,500 | 0.1955 | 0.8564 | 486 | 0.9802 | 54 | `V-Transformer_W100.pth` | 7743 KB |
| CNN-AE | 80 | 14,346 | 0.2178 | 0.9885 | 44 | 0.9715 | 77 | `CNN-AE_W80.pth` | 60 KB |
| CNN-VAE | 100 | 256,046 | 1.0279 | 0.6301 | 1045 | 0.9600 | 107 | `CNN-VAE_W100.pth` | 1006 KB |
| LSTM-AE | 80 | 119,946 | 1.6166 | 0.8434 | 524 | 0.9798 | 55 | `LSTM-AE_W80.pth` | 472 KB |
| LSTM-VAE | 100 | 128,266 | 1.4644 | 0.8336 | 552 | 0.9297 | n/a | `LSTM-VAE_W100.pth` | 506 KB |
| AE | 100 | 451,650 | 1.1284 | 0.5983 | 1109 | 0.9685 | 85 | `AE_W100.pth` | 1769 KB |
| VAE | 100 | 456,700 | 1.0188 | 0.6272 | 1051 | 0.9746 | 69 | `VAE_W100.pth` | 1789 KB |

F1 and delay are for the batch-baseline-corrected pipeline with the 3-consecutive-window alarm rule
(`analysis/recompute_table6.py` reproduces them). `n/a`: a persistence-rule alarm occurred before the fault onset
(SI Section 7.5), so no valid delay exists.

## Checkpoint contents

`torch.load(path, weights_only=False)` returns a dict with
`model_state_dict`, `model_name`, `window`, `n_params`, `variables` (the 10 variable names, in model order),
`scaler_mean`, `scaler_std` (fitted on all of DS0), `threshold`, `confidence` (99.99), `seed`, `train_time`
(seconds; the shipped T-Transformer value of 972 s is from the original run), and `epochs_trained` / `best_val_loss`
for the HybridTransformer file.

## Loading and scoring

```python
import numpy as np, torch
from src.models import MODELS
from src.data import load_csv, Standardizer, make_windows

ck = torch.load("models/T-Transformer_W70.pth", weights_only=False)
model = MODELS["T-Transformer"](n_vars=len(ck["variables"]), seq_len=ck["window"])
model.load_state_dict(ck["model_state_dict"]); model.eval()

sc = Standardizer(); sc.vars_ = ck["variables"]
sc.mean_, sc.std_ = np.asarray(ck["scaler_mean"]), np.asarray(ck["scaler_std"])
windows, end_idx = make_windows(sc.transform(load_csv("data/fault/DS1.csv")), ck["window"], 1)
with torch.no_grad():
    x = torch.from_numpy(windows)
    err = ((model(x) - x) ** 2).mean(dim=(1, 2)).numpy()      # per-window reconstruction error
alarm = err > ck["threshold"]                                  # then apply the 3-window persistence rule
```

For a new batch, apply the baseline correction of Section 2.4 before standardising
(`analysis/recompute_table6.py`, functions `compute_offsets` / `apply_offset`).

## Variable order

`process_temp1, process_temp2, process_temp3, pump1_flow_rate, pump1_pressure, pump2_flow_rate, pump2_pressure,
pump3_flow_rate, pump3_pressure, bath_temp`. `pump1_pressure` and `pump3_pressure` are constant 0 in all datasets
(no functioning pressure signal on those channels) but are kept as inputs.

## Notes

* The HybridTransformer checkpoint was re-trained with `training/train_models.py` (72 epochs, 162 s) and reproduces
  the reported F1 and delay (DS1 0.9853 / 56 s, DS2 0.9791 / 57 s). The model-dependent numbers computed from it in the
  paper (Tables S8, S10, Figure 7/8, Figure S6) are the ones produced by the scripts in `analysis/` with this file.
* The 8 other checkpoints are the original ones; `training/train_models.py` re-creates them (thresholds agree to 6 digits
  for the models checked, AE and CNN-AE; training is not bit-wise deterministic across GPUs).
