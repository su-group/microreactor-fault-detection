# Supplementary Materials

This directory contains supplementary tables and figures referenced in the paper.

## Directory Structure

```
supplementary/
├── tables/              Supplementary Tables S3-S10 (CSV format)
├── figures/
│   ├── training_curves/     Training loss curves and convergence plots
│   └── monitoring_plots/    Real-time monitoring plots for all models
└── README.md           This file
```

## Tables

### Dataset and Methodology Tables

- **Table S7** (`Table_S7_Dataset_Statistics.csv`): Complete statistics for DS0 (normal), DS1 (pump failure), and DS2 (heating malfunction) datasets
- **Table S8** (`Table_S8_Variable_Descriptions.csv`): Descriptions of 18 process variables, sensor specifications, and fault relevance
- **Table S9** (`Table_S9_Reagents_Sensors_Specifications.csv`): Reagent grades, suppliers, and equipment specifications
- **Table S10** (`Table_S10_Fault_Scenario_Details.csv`): Detailed description of the two fault scenarios and their safety implications

### Training and Model Configuration Tables

- **Table S3** (`Table_S3_Training_Thresholds.csv`): Training configuration, threshold values (99.99th percentile), and early stopping criteria for all 9 models

### Ablation Study Tables

- **Table S4** (`Table_S4_Batch_Correction_Ablation.csv`): Impact of batch-specific baseline correction on DS2 detection performance
  - **Key finding**: Without correction, all 9 models completely fail on DS2 (F1=0.41, Pre-FA=1.0); with correction, all achieve F1 > 0.92
  
- **Table S5** (`Table_S5_Attention_Mechanism_Ablation.csv`): Comparison of three attention variants (T-Transformer, V-Transformer, HybridTransformer)
  - **Key finding**: Temporal attention is essential for abrupt faults (DS1); variable attention improves gradual fault detection (DS2)

- **Table S6** (`Table_S6_Batch_Offset_Statistics.csv`): Batch-to-batch offset statistics that justify the correction strategy
  - Variables corrected: process_temp1/2/3 (offset 1.5-1.6°C, CV 2.9-3.2%)
  - Variables not corrected: pump2_pressure, bath_temp (no systematic offset)

## Figures

### Training Curves (`figures/training_curves/`)

Training loss curves for all 9 models, referenced as **SI Figure S1** in the paper:

- Individual model curves: `{ModelName}_W{window}_training_curve.png`
- Training history data: `{ModelName}_W{window}_history.csv`
- Comparison across all models: `all_models_comparison.png`
- Summary table: `training_summary_complete.csv`

**Key observations**:
- All models converged within 20-50 epochs
- Early stopping (patience=5) prevented overfitting
- T-Transformer, HybridTransformer, and CNN-AE achieved lowest validation loss

### Monitoring Plots (`figures/monitoring_plots/`)

Real-time fault detection monitoring plots for all 9 models on both datasets:

- File naming: `{ModelName}_W{window}_{DS1|DS2}_monitoring.png`
- Summary statistics: `monitoring_results_summary.csv`

Each plot shows:
1. **Top panel**: Top 5 process variables with most variation (automatically selected, original scale)
   - DS1: process_temp1, process_temp3, process_temp2, pump3_flow_rate, bath_temp
   - DS2: bath_temp, process_temp3, process_temp1, process_temp2, pump2_pressure
2. **Bottom panel**: Reconstruction error (MSE) on log scale with threshold line
   - Green fill: normal region (≤ threshold)
   - Red fill: abnormal region (> threshold)
   - Vertical lines: red (fault injection from `fault_phase` column), green (alarm detected)

**Alarm logic**: 3 consecutive windows above threshold (99.99th percentile of DS0)

**Critical**: DS2 plots use batch-specific baseline correction on process_temp1/2/3 and pump2_pressure (Section 2.4), matching the paper's corrected pipeline. DS1 uses no correction (same batch as DS0).

## Usage

### Citing Supplementary Tables in the Paper

```
The impact of batch-specific baseline correction was evaluated by comparing
all nine models on DS2 with and without correction (Supplementary Table S4).
Without correction, all models completely failed to detect the heating fault,
while correction restored detection capability (F1 > 0.92).

To assess the contribution of attention mechanisms, we compared three
Transformer variants (Supplementary Table S5): temporal-only (T-Transformer),
variable-only (V-Transformer), and dual attention (HybridTransformer).
Temporal attention proved essential for abrupt fault detection.
```

### Reproducing the Figures

Training curves and monitoring plots can be regenerated using scripts in the `analysis/` directory:

```bash
# Training curves (SI Figure S1)
python training/train_models.py --out models  # generates history CSVs
# (plotting script not included in this release)

# Monitoring plots
python analysis/generate_monitoring_plots.py
```

## Notes

- All CSV tables use UTF-8 encoding with headers
- Figure resolution: 300 DPI for publication quality
- Monitoring plots use a consistent color scheme: blue (normal), red (fault), green (alarm)

## Data Sources

These supplementary materials complement:
- **Main results**: `results/table6/table6_recomputed.csv` (Tables 4, 5, 6)
- **Window sensitivity**: `results/window_sensitivity/` (Tables S6, S7; Figures S3A/B)
- **Latent space analysis**: `results/latent_space/` (Figures 7, 8; Table S8)
- **Variable attribution**: `results/variable_attribution/` (Figure S6; Table S10)
