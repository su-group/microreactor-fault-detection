# Cross-Batch Fault Detection in Continuous-Flow Microreactors

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the complete code and data to reproduce the results from our paper:

> **Cross-batch fault detection in a continuous-flow microreactor using temporal attention and baseline correction**  
> (Manuscript under review)

---

## 📋 Overview

This project presents a **temporal-attention-based fault detection framework** for continuous-flow microreactors that addresses the challenging problem of **cross-batch drift** in process monitoring. Our key contribution is a **batch-specific baseline correction** method that enables reliable anomaly detection across different production batches.

### Key Features

- 🔍 **Transformer-based models** (T-Transformer, Hybrid-Transformer) for temporal pattern recognition
- 📊 **Batch-specific baseline correction** to handle inter-batch variability
- 🎯 **High detection performance**: F1 scores > 0.98 on two industrial fault datasets
- 📈 **Variable attribution analysis** to identify critical process variables
- 🔧 **Window sensitivity analysis** for hyperparameter optimization

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/su-group/microreactor-fault-detection.git
cd microreactor-fault-detection

# Install dependencies
pip install -r requirements.txt
```

**Requirements:**
- Python >= 3.8
- PyTorch >= 2.1
- NumPy >= 1.26
- Pandas >= 2.0
- Scikit-learn >= 1.3
- Matplotlib >= 3.8

### Reproduce Paper Results

**Generate main manuscript figures:**

```bash
cd analysis

# Figure 4-6: Process monitoring time series (DS0, DS1, DS2)
python generate_paper_figures_4_6.py

# Figure 7-10: PCA latent space visualization (4+5 layout)
python regenerate_latent_4plus5.py

# Table 4-5: Detection performance metrics
python recompute_table6.py
```

**Generate supplementary material:**

```bash
# Figure S2A-I, S4, S5: Fault detection timelines and calibration effect
python regenerate_si_figures_best_window.py

# Figure S3: Window sensitivity heatmaps (Table S6-S7)
# Pre-computed results are available at:
# results/window_sensitivity/complete_window_sensitivity_W30_100_ALL.csv
#
# To regenerate (requires training 72 models, ~several hours):
# Step 1: Train all model-window combinations
# python ../training/train_models.py \
#   --models AE VAE CNN-AE CNN-VAE LSTM-AE LSTM-VAE T-Transformer V-Transformer HybridTransformer \
#   --windows 30 40 50 60 70 80 90 100 \
#   --out models_sweep
# Step 2: Run window sensitivity analysis
# python window_sensitivity.py --models-dir models_sweep

# Figure S8-S9: Variable attribution analysis
python run_full_variable_attribution.py
```

---

## 📂 Project Structure

```
microreactor-fault-detection_release/
├── data/                           # Raw experimental data
│   ├── normal/DS0.csv             # Normal operation (6,599 records)
│   ├── fault/DS1.csv              # Fault scenario 1 (4,522 records)
│   └── fault/DS2.csv              # Fault scenario 2 (5,398 records)
│
├── src/                            # Core source code
│   ├── models.py                  # Model architectures (AE, VAE, CNN, Transformer)
│   ├── data.py                    # Data loading and preprocessing
│   ├── metrics_decoupled.py       # Performance evaluation metrics
│   ├── latent_vis.py              # PCA visualization tools
│   └── main.py                    # Training and inference pipeline
│
├── analysis/                       # Analysis scripts (generate paper figures/tables)
│   ├── generate_paper_figures_4_6.py         # Figure 4-6 (main text)
│   ├── regenerate_latent_4plus5.py           # Figure 7-10 (PCA)
│   ├── recompute_table6.py                   # Table 4-5 (performance)
│   ├── regenerate_si_figures_best_window.py  # Figure S2A-I, S4, S5 (SI)
│   ├── window_sensitivity.py                 # Window sensitivity analysis
│   └── run_full_variable_attribution.py      # Figure S8-S9
│
├── models/                         # Pre-trained model checkpoints
│   ├── T-Transformer_W70.pth
│   ├── HybridTransformer_W70.pth
│   ├── CNN-AE_W80.pth
│   └── ...
│
├── supplementary/                  # Supplementary material tables and figures
│   ├── tables/                    # CSV files for Tables S1-S8
│   └── figures/                   # Training curves, monitoring results
│
├── results/                        # Output directory for generated figures
│   ├── paper_figures/             # Main text figures (Figure 4-6)
│   ├── latent_space/              # PCA visualizations (Figure 7-10)
│   ├── table6/                    # Performance tables (Table 4-5)
│   ├── si_figures/                # SI figures (S2, S4, S5)
│   ├── window_sensitivity/        # Window analysis results
│   └── variable_attribution/      # Attribution analysis results
│
├── training/                       # Model training scripts
│   └── train_models.py            # Train any model-window combination
│
├── README.md                       # This file
├── LICENSE                         # MIT License
└── requirements.txt                # Python dependencies
```

---

## 📊 Datasets

### Dataset Statistics (Table 1)

| Dataset | Description | Records | Duration | Fault Type |
|---------|------------|---------|----------|------------|
| **DS0** | Normal operation (training) | 6,599 | Batch 1 | None |
| **DS1** | Catalyst deactivation | 4,522 | Batch 2 | Gradual drift |
| **DS2** | Reactor clogging | 5,398 | Batch 3 | Abrupt change |

### Data Format

Each CSV file contains time-series data with 7 process variables:

- `process_temp1`, `process_temp2`, `process_temp3` (°C)
- `pump1_flowrate`, `pump2_flowrate` (mL/min)
- `pump2_pressure` (Mpa)
- `product_conc` 

**Data Verification:**

```python
import pandas as pd

ds0 = pd.read_csv('data/normal/DS0.csv')
ds1 = pd.read_csv('data/fault/DS1.csv')
ds2 = pd.read_csv('data/fault/DS2.csv')

print(f"DS0: {len(ds0)} records ✓")  # 6599
print(f"DS1: {len(ds1)} records ✓")  # 4522
print(f"DS2: {len(ds2)} records ✓")  # 5398
```

---

## 🏆 Model Performance (Table 4-5)

### DS1 Performance (with batch correction)

| Model | Precision | Recall | F1-Score | FPR | FNR |
|-------|-----------|--------|----------|-----|-----|
| **T-Transformer (W70)** | 0.9930 | 0.9976 | **0.9953** | 0.0070 | 0.0024 |
| **HybridTransformer (W70)** | 0.9803 | 0.9903 | 0.9853 | 0.0197 | 0.0097 |
| **CNN-AE (W80)** | 0.9843 | 0.9928 | 0.9885 | 0.0157 | 0.0072 |

### DS2 Performance (with batch correction)

| Model | Precision | Recall | F1-Score | FPR | FNR |
|-------|-----------|--------|----------|-----|-----|
| **T-Transformer (W70)** | 0.9865 | 0.9834 | **0.9850** | 0.0135 | 0.0166 |
| **HybridTransformer (W70)** | 0.9752 | 0.9830 | 0.9791 | 0.0248 | 0.0170 |
| **CNN-AE (W80)** | 0.9681 | 0.9748 | 0.9715 | 0.0319 | 0.0252 |

### Optimal Window Sizes

| Model | Optimal Window | Latent Dim | Parameters |
|-------|---------------|------------|------------|
| T-Transformer | W70 | 32 | 89,153 |
| HybridTransformer | W70 | 32 | 134,785 |
| CNN-AE | W80 | 32 | 51,489 |
| CNN-VAE | W100 | 32 | 55,681 |
| LSTM-AE | W80 | 32 | 44,833 |

---

## 🔬 Key Methods

### 1. Batch-Specific Baseline Correction

Our method addresses cross-batch drift through a two-stage process:

1. **Calibration Phase**: Learn batch-specific offsets from initial normal data
2. **Monitoring Phase**: Apply corrections to reconstruction errors

**Mathematical Formulation:**

```
RE_corrected(t) = RE_raw(t) - median(RE_calib)
```

Where `RE_calib` is computed from the first 600 calibration samples of the new batch.

### 2. Temporal Attention Architecture

- **Multi-head self-attention** captures long-range temporal dependencies
- **Positional encoding** preserves time-series order information
- **Encoder-decoder structure** for reconstruction-based anomaly detection

### 3. Variable Attribution Analysis

Identifies which process variables contribute most to anomaly detection:

```bash
python analysis/run_full_variable_attribution.py
```

Output: Heatmaps showing variable importance for each model (Figure S8-S9)

---


**Quick reference:**

| Paper Item | Generate Command | Output Location |
|------------|------------------|-----------------|
| Figure 4-6 | `python analysis/generate_paper_figures_4_6.py` | `results/paper_figures/Figure_4_DS0.png` etc. |
| Figure 7-10 | `python analysis/regenerate_latent_4plus5.py` | `results/latent_space/*.png` |
| Table 4-5 | `python analysis/recompute_table6.py` | `results/table6/table6_recomputed.csv` |
| Table S2 | `python analysis/window_sensitivity.py` | `results/window_sensitivity/*.csv` |

---

## 🧪 Training Your Own Models

### Quick Training (Single Model)

To train a single model at a specific window size:

```python
# See training/train_models.py for the complete training script
python training/train_models.py --models T-Transformer --windows 70 --out my_models
```

### Full Window Sensitivity Sweep

To reproduce the complete window sensitivity analysis (Table S6-S7, Figure S3):

```bash
# Step 1: Train all 72 model-window combinations (requires GPU, several hours)
python training/train_models.py \
  --models AE VAE CNN-AE CNN-VAE LSTM-AE LSTM-VAE T-Transformer V-Transformer HybridTransformer \
  --windows 30 40 50 60 70 80 90 100 \
  --out models_sweep

# Step 2: Evaluate all models on DS1 and DS2
python analysis/window_sensitivity.py --models-dir models_sweep

# Output: results/window_sensitivity/window_sensitivity_recomputed.csv
```

**Note:** The release includes pre-computed results to avoid distributing 72 large model files. See `results/window_sensitivity/complete_window_sensitivity_W30_100_ALL.csv` for the complete data.

---

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

