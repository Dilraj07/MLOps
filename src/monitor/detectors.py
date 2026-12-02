"""
Data quality and distribution drift monitoring using Evidently.
Legacy compute_psi and compute_ks_test functions preserved for backward compatibility.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

try:
    from evidently import ColumnMapping
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    from evidently.report import Report
    HAS_EVIDENTLY = True
except (ImportError, Exception):
    HAS_EVIDENTLY = False
    ColumnMapping = None


class DriftMonitor:
    """Monitor data drift using Evidently reports."""

    def __init__(self, reference_data: pd.DataFrame, column_mapping: Optional[ColumnMapping] = None):
        self.reference_data = reference_data
        self.column_mapping = column_mapping or ColumnMapping()

    def check_drift(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        """Run Evidently data drift report on current vs reference data."""
        if not HAS_EVIDENTLY:
            raise ImportError("evidently is required for drift monitoring: pip install evidently")
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=self.reference_data, current_data=current_data, column_mapping=self.column_mapping)
        result = report.as_dict()
        drift_results = {}
        metrics = result.get("metrics", [])
        for metric in metrics:
            metric_result = metric.get("result", {})
            if "drift_by_columns" in metric_result:
                for col, col_result in metric_result["drift_by_columns"].items():
                    drift_results[col] = {
                        "drift_detected": col_result.get("drift_detected", False),
                        "drift_score": col_result.get("drift_score", 0.0),
                        "stattest_name": col_result.get("stattest_name", ""),
                    }
        dataset_drift = any(d["drift_detected"] for d in drift_results.values())
        return {
            "dataset_drift_detected": dataset_drift,
            "n_drifted_columns": sum(1 for d in drift_results.values() if d["drift_detected"]),
            "n_columns": len(drift_results),
            "column_drift": drift_results,
        }

    def check_data_quality(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        """Run Evidently data quality report."""
        if not HAS_EVIDENTLY:
            raise ImportError("evidently is required")
        report = Report(metrics=[DataQualityPreset()])
        report.run(reference_data=self.reference_data, current_data=current_data, column_mapping=self.column_mapping)
        return report.as_dict()

    def save_html_report(self, current_data: pd.DataFrame, output_path: str):
        """Generate and save an HTML drift report."""
        report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
        report.run(reference_data=self.reference_data, current_data=current_data, column_mapping=self.column_mapping)
        report.save_html(output_path)


# ── Legacy functions preserved for backward compatibility ──

def compute_psi(reference: np.ndarray, current: np.ndarray, num_buckets: int = 10) -> float:
    """Compute Population Stability Index (PSI) between baseline and monitored distributions."""
    ref = reference[~np.isnan(reference)]
    curr = current[~np.isnan(current)]
    if len(ref) < 10 or len(curr) < 10:
        return 0.0
    percentiles = np.linspace(0, 100, num_buckets + 1)
    bins = np.unique(np.percentile(ref, percentiles))
    if len(bins) < 2:
        return 0.0
    bins[0] -= 1e-5
    bins[-1] += 1e-5
    ref_counts, _ = np.histogram(ref, bins=bins)
    curr_counts, _ = np.histogram(curr, bins=bins)
    n_bins = len(bins) - 1
    ref_pct = (ref_counts + 1e-4) / (len(ref) + 1e-4 * n_bins)
    curr_pct = (curr_counts + 1e-4) / (len(curr) + 1e-4 * n_bins)
    psi_val = np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct))
    return float(np.clip(psi_val, 0.0, 10.0))


def compute_ks_test(reference: np.ndarray, current: np.ndarray) -> Tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov test. Returns (ks_statistic, p_value)."""
    ref = reference[~np.isnan(reference)]
    curr = current[~np.isnan(current)]
    if len(ref) < 5 or len(curr) < 5:
        return 0.0, 1.0
    res = ks_2samp(ref, curr)
    return float(res.statistic), float(res.pvalue)


def evaluate_monitor_performance(ground_truth_fault: np.ndarray, alarm_signal: np.ndarray,
                                  hours_per_month: int = 720) -> Dict[str, Any]:
    """Calculate detection delay and false alarm rate."""
    assert len(ground_truth_fault) == len(alarm_signal)
    fault_indices = np.where(ground_truth_fault == 1)[0]
    normal_indices = np.where(ground_truth_fault == 0)[0]
    false_alarms = int(np.sum(alarm_signal[normal_indices] == 1))
    clean_hours = max(len(normal_indices), 1)
    false_alarms_per_month = round((false_alarms / clean_hours) * hours_per_month, 2)
    if len(fault_indices) > 0:
        first_fault_step = fault_indices[0]
        alarms_during_fault = np.where((alarm_signal == 1) & (np.arange(len(alarm_signal)) >= first_fault_step))[0]
        if len(alarms_during_fault) > 0:
            delay = int(alarms_during_fault[0] - first_fault_step)
        else:
            delay = -1
    else:
        delay = 0
    return {
        "false_alarm_count": false_alarms,
        "false_alarms_per_month": false_alarms_per_month,
        "detection_delay_hours": delay,
        "fault_detected": delay >= 0 and len(fault_indices) > 0,
    }
