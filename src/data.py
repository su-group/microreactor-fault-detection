"""
Data pipeline for microreactor fault detection.

Responsibilities (paper Section 2.5, steps 1-6):
  - load normal / fault CSVs
  - select usable numeric variables (drop all-NaN and constant columns,
    which carry no reconstruction information and break standardization)
  - standardize using statistics fitted on NORMAL training data only
  - slice into fixed-length sliding-window samples (multivariate matrices)

The fault file carries a `fault_phase` column (0 = normal segment,
1 = fault active). We use it only for evaluation, never for training.
"""

import numpy as np
import pandas as pd

# Candidate numeric process variables (exclude bookkeeping columns).
# `ir_linked` is excluded on purpose: it is only a flag indicating whether
# infrared data is linked, not a physical process measurement, so it carries
# no fault-relevant information for reconstruction.
# `pressure` was removed because it contains only NaN values across all datasets.
CANDIDATE_VARS = [
    "process_temp1", "process_temp2", "process_temp3",
    "pump1_flow_rate", "pump1_pressure", "pump2_flow_rate", "pump2_pressure",
    "pump3_flow_rate", "pump3_pressure", "bath_temp",
]


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.lstrip("﻿") for c in df.columns]   # strip BOM
    return df


def select_variables(normal_df: pd.DataFrame, min_std: float = 1e-6):
    """Pick variables to monitor from the NORMAL data.

    We keep every candidate process channel that is present and not entirely
    missing. Crucially we KEEP channels that are constant under normal
    operation (e.g. pump flow rates): a constant actuator is exactly the kind
    of signal whose departure from its set-point defines a fault (here pump 3
    flow drops 1.8 -> 0 when the pump stops). Such columns standardize to 0
    under normal data and produce a large reconstruction error when they move,
    making the fault signature explicit. Only all-NaN columns (no information)
    are dropped. `constant` columns are reported but retained.
    """
    keep, dropped, constant = [], {}, []
    for c in CANDIDATE_VARS:
        if c not in normal_df.columns:
            dropped[c] = "absent"
            continue
        col = normal_df[c]
        if col.isna().all():
            dropped[c] = "all-NaN"
            continue
        if float(col.std(skipna=True)) < min_std:
            constant.append(c)            # keep, but note it is constant
        keep.append(c)
    return keep, {"dropped": dropped, "constant_kept": constant}



class Standardizer:
    """Z-score standardizer fitted on normal training data only."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None
        self.vars_ = None

    def fit(self, df: pd.DataFrame, variables):
        self.vars_ = list(variables)
        x = df[self.vars_].astype(float).values
        self.mean_ = np.nanmean(x, axis=0)
        self.std_ = np.nanstd(x, axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.vars_].astype(float).values
        # forward/backward fill any sporadic NaN then standardize
        x = pd.DataFrame(x).ffill().bfill().values
        return (x - self.mean_) / self.std_


def make_windows(series: np.ndarray, window: int, stride: int = 1):
    """Slice a (T, m) standardized array into (N, window, m) samples.

    Returns the windows and the end-index (inclusive) of each window in the
    original series, so detections can be mapped back to real time.
    """
    T = series.shape[0]
    if T < window:
        return (np.empty((0, window, series.shape[1]), dtype=np.float32),
                np.empty((0,), dtype=int))
    idx = np.arange(0, T - window + 1, stride)
    windows = np.stack([series[i:i + window] for i in idx]).astype(np.float32)
    end_idx = idx + window - 1
    return windows, end_idx
