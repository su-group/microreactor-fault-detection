# Dataset Documentation

This directory contains the experimental datasets used in the paper.

## Dataset Overview

| Dataset | Description | Samples | Duration | File |
|---------|-------------|---------|----------|------|
| **DS0** | Normal operation baseline | 6,599 | ~110 min | `normal/DS0.csv` |
| **DS1** | Pump 3 shutdown fault | 4,522 | ~75 min | `fault/DS1.csv` |
| **DS2** | Water bath heating failure | 5,398 | ~90 min | `fault/DS2.csv` |

**Total**: 16,519 samples (~4.6 hours of operation data)

## Process Variables (10 total)

All datasets contain the following 10 process variables:

### Temperature Variables (4)
1. **process_temp1** - Process temperature sensor 1 (°C)
2. **process_temp2** - Process temperature sensor 2 (°C)
3. **process_temp3** - Process temperature sensor 3 (°C)
4. **bath_temp** - Water bath temperature (°C)

### Flow Rate Variables (3)
5. **pump1_flow_rate** - Pump 1 flow rate, delivers hydrogen peroxide (H₂O₂) (mL/min)
6. **pump2_flow_rate** - Pump 2 flow rate, delivers sulfuric acid (H₂SO₄) (mL/min)
7. **pump3_flow_rate** - Pump 3 flow rate, delivers tert-butanol (TBA) (mL/min)

### Pressure Variables (3)
8. **pump1_pressure** - Pump 1 pressure (Mpa)
9. **pump2_pressure** - Pump 2 pressure (Mpa)
10. **pump3_pressure** - Pump 3 pressure (Mpa)

## Dataset Details

### DS0: Normal Operation Baseline

**File**: `normal/DS0.csv`

**Description**: Steady-state normal operation data collected from a continuous-flow microreactor running a chemical synthesis process.

**Key Statistics**:
- Samples: 6,599
- Duration: ~110 minutes
- Sampling rate: ~1 Hz
- All process variables within normal operating ranges
- Used for training all autoencoder models

**Variable Statistics** (mean ± std):
- process_temp1: 39.7 ± 1.7°C
- process_temp2: 29.5 ± 0.5°C
- process_temp3: 43.9 ± 1.7°C
- bath_temp: 68.8 ± 0.2°C
- pump1_flow_rate: 1.78 ± 0.00 mL/min (constant at set-point)
- pump2_flow_rate: 0.42 ± 0.00 mL/min (constant at set-point)
- pump3_flow_rate: 1.80 ± 0.00 mL/min (constant at set-point)
- pump1_pressure: 0.00 
- pump2_pressure: 0.09 ± 0.00 Mpa
- pump3_pressure: 0.00 

**Note**: Several variables exhibit constant values during normal operation:
- Pump flow rates are held at controller set-points
- pump1_pressure and pump3_pressure read 0 across all datasets (gauge sensor configuration); pump2_pressure instead varies meaningfully and shows batch-to-batch drift (see "Known Limitations" below)
- **These constant-valued variables are intentionally retained** because their deviations indicate actuator faults (see DS1 pump failure example)

### DS1: Pump 3 Shutdown Fault

**File**: `fault/DS1.csv`

**Description**: Abrupt fault caused by pump 3 (tert-butanol feed) shutdown, leading to flow cessation and downstream temperature changes.

**Fault Characteristics**:
- **Type**: Abrupt fault (step change)
- **Root cause**: pump 3 was deliberately stopped (physically injected fault)
- **Primary indicator**: pump3_flow_rate drops from 1.8 → 0 mL/min
- **Propagation**: Immediate flow cessation → downstream temperature fluctuations
- **Fault trigger index**: 2587 (marked by `fault_phase` column)

**Key Statistics**:
- Total samples: 4,522
- Normal segment: Samples 0-2586 (~43 min)
- Fault segment: Samples 2587-4521 (~32 min)
- Detection delay (T-Transformer): 18 seconds
- F1 score (T-Transformer): 0.9953

**Fault Signature**:
- pump3_flow_rate: 1.8 → **0.0 mL/min** (100% drop, instant)
- process_temp1/2/3 and pump2_pressure: changes through the downstream mixing, reaction and heat-transfer response (see main text Section 3.2)
- Other variables: Minimal change

### DS2: Water Bath Heating Failure

**File**: `fault/DS2.csv`

**Description**: Gradual fault caused by switching off the water-bath heating, resulting in slow temperature drift.

**Fault Characteristics**:
- **Type**: Gradual fault (slow drift)
- **Root cause**: the water-bath heating function was deliberately switched off (physically injected fault)
- **Primary indicator**: bath_temp drifts from ~68.7°C down to ~55°C
- **Propagation**: Slow bath cooling → gradual downstream temperature changes
- **Fault trigger index**: 4007 (marked by `fault_phase` column)

**Key Statistics**:
- Total samples: 5,398
- Normal segment: Samples 0-4006 (~67 min)
- Fault segment: Samples 4007-5397 (~23 min)
- Detection delay (T-Transformer): 41 seconds
- F1 score (T-Transformer): 0.9850

**Fault Signature**:
- bath_temp: ~68.7°C → **~55°C** (~14°C decrease, gradual)
- process_temp1/2/3: Gradual temperature changes
- Pressure variables: Minor changes

## Data Collection

**System**: Continuous-flow microreactor for organic synthesis

**Sampling**:
- Sampling rate: ~1 Hz (one sample per second)
- Data logging: custom data-logging program written in Python
- Sensors: PT100 temperature probes and pump pressure readouts; pump "flow rates" are the pumps' own calibrated rotation-speed set-points (no separate flow meter)

**Preprocessing**:
- Raw sensor readings (no filtering applied in CSV files)
- Timestamp synchronization across all sensors
- Missing values: None (all sensors operational)

**Quality**: laboratory-scale experimental data from a continuous-flow microreactor platform (not simulated)

## Data Format

**File Structure**: CSV files with comma-separated values

**Columns**:
- **DS0 (normal)**: 10 process variables + `timestamp`
- **DS1, DS2 (fault)**: 10 process variables + `timestamp` + `fault_phase`
  - `timestamp`: Time of day in `HH:MM:SS.mmm` format (calendar date removed for anonymization)
  - `fault_phase`: 0 = normal segment, 1 = fault active segment

**Note on data cleaning**: The original lab export additionally contained database-internal columns (`created_at`, `ir_linked`, `NAVICAT_ROWID`) and an always-empty `pressure` column. These were removed from the public release files since they are not used anywhere in the modeling pipeline or the paper's analysis.

## Usage Example

```python
import pandas as pd
from src.data import load_csv, select_variables, Standardizer

# Load data
normal_df = load_csv('data/normal/DS0.csv')
fault_df = load_csv('data/fault/DS1.csv')

# Select process variables
variables, info = select_variables(normal_df)
print(f"Selected {len(variables)} variables: {variables}")

# Standardize
scaler = Standardizer()
scaler.fit(normal_df, variables)
normal_normalized = scaler.transform(normal_df)
fault_normalized = scaler.transform(fault_df)

# Create sliding windows
from src.data import make_windows
X_normal = make_windows(normal_normalized, window=70, stride=70)
X_fault = make_windows(fault_normalized, window=70, stride=1)

print(f"Normal data shape: {X_normal.shape}")  # (n_windows, 70, 10)
print(f"Fault data shape: {X_fault.shape}")
```

## Data Characteristics

### Normal Operation (DS0)
- **Stability**: High stability in temperature control
- **Set-points**: Pump flow rates held constant by controllers
- **Noise level**: Low sensor noise (<1% relative)
- **Stationarity**: Stationary over the 110-minute window

### Fault Behavior
- **DS1 (Abrupt)**: Step-change fault, immediate detection possible
- **DS2 (Gradual)**: Slow drift, requires trend detection
- **Real-world**: Authentic faults from production environment (not simulated)

## Data Privacy

- No proprietary chemical information is disclosed
- Process parameters are generic (temperature, flow, pressure)
- Data is anonymized and time-shifted for publication

## License

See `../LICENSE` for data licensing terms.
