"""
Statistical drift detectors: Population Stability Index (PSI), Kolmogorov-Smirnov (KS) test,
and monitoring performance metrics (detection delay, false alarm rate).
"""
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(reference: np.ndarray, current: np.ndarray, num_buckets: int = 10) -> float:
    """
    Compute Population Stability Index (PSI) between baseline and monitored distributions.
    Standard rule of thumb:
      PSI < 0.10: Insignificant shift
      0.10 <= PSI < 0.20: Moderate shift
      PSI >= 0.20: Significant drift (triggers alarm)
    """
    ref = reference[~np.isnan(reference)]
    curr = current[~np.isnan(current)]
    if len(ref) < 10 or len(curr) < 10:
        return 0.0

    # Determine quantile bins from reference
    percentiles = np.linspace(0, 100, num_buckets + 1)
    bins = np.percentile(ref, percentiles)
    bins[0] -= 1e-5
    bins[-1] += 1e-5

    ref_counts, _ = np.histogram(ref, bins=bins)
    curr_counts, _ = np.histogram(curr, bins=bins)

    ref_pct = (ref_counts + 1e-4) / (len(ref) + 1e-4 * num_buckets)
    curr_pct = (curr_counts + 1e-4) / (len(curr) + 1e-4 * num_buckets)

    psi_val = np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct))
    return float(np.clip(psi_val, 0.0, 10.0))

def compute_ks_test(reference: np.ndarray, current: np.ndarray) -> Tuple[float, float]:
    """
    Two-sample Kolmogorov-Smirnov test.
    Returns: (ks_statistic, p_value).
    """
    ref = reference[~np.isnan(reference)]
    curr = current[~np.isnan(current)]
    if len(ref) < 5 or len(curr) < 5:
        return 0.0, 1.0
    res = ks_2samp(ref, curr)
    return float(res.statistic), float(res.pvalue)

def evaluate_monitor_performance(
    ground_truth_fault: np.ndarray,
    alarm_signal: np.ndarray,
    hours_per_month: int = 720
) -> Dict[str, Any]:
    """
    Calculate detection delay (hours to first true alarm) and false alarm rate per month.
    """
    assert len(ground_truth_fault) == len(alarm_signal)
    fault_indices = np.where(ground_truth_fault == 1)[0]
    normal_indices = np.where(ground_truth_fault == 0)[0]

    # False alarms during clean operation
    false_alarms = int(np.sum(alarm_signal[normal_indices] == 1))
    clean_hours = max(len(normal_indices), 1)
    false_alarms_per_month = round((false_alarms / clean_hours) * hours_per_month, 2)

    # Detection delay
    if len(fault_indices) > 0:
        first_fault_step = fault_indices[0]
        alarms_during_fault = np.where((alarm_signal == 1) & (np.arange(len(alarm_signal)) >= first_fault_step))[0]
        if len(alarms_during_fault) > 0:
            delay = int(alarms_during_fault[0] - first_fault_step)
        else:
            delay = -1  # Missed detection
    else:
        delay = 0

    return {
        "false_alarm_count": false_alarms,
        "false_alarms_per_month": false_alarms_per_month,
        "detection_delay_hours": delay,
        "fault_detected": delay >= 0 and len(fault_indices) > 0
    }
