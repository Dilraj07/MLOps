import numpy as np
import pandas as pd
import pytest

from src.monitor.detectors import compute_ks_test, compute_psi, evaluate_monitor_performance
from src.monitor.injectors import inject_sensor_drift, inject_sensor_stuck, inject_tariff_shock


def test_psi_identical_distributions():
    arr = np.random.normal(20.0, 5.0, 500)
    psi = compute_psi(arr, arr)
    assert psi < 0.05

def test_psi_drift_detection():
    ref = np.random.normal(20.0, 2.0, 500)
    drifted = np.random.normal(30.0, 2.0, 500)
    psi = compute_psi(ref, drifted)
    assert psi > 0.50

def test_ks_test():
    ref = np.random.normal(0, 1, 500)
    shifted = np.random.normal(2, 1, 500)
    stat, pval = compute_ks_test(ref, shifted)
    assert stat > 0.3
    assert pval < 0.01

def test_inject_sensor_drift():
    df = pd.DataFrame({"outdoor_dry_bulb_temperature": [20.0] * 500})
    injected = inject_sensor_drift(df, start_step=200, offset_celsius=5.0)
    assert injected.loc[100, "outdoor_dry_bulb_temperature"] == 20.0
    assert injected.loc[300, "outdoor_dry_bulb_temperature"] == 25.0
    assert injected.loc[300, "ground_truth_fault"] == 1

def test_monitor_performance_metrics():
    gt = np.zeros(100)
    gt[50:] = 1
    alarms = np.zeros(100)
    alarms[55:] = 1
    metrics = evaluate_monitor_performance(gt, alarms)
    assert metrics["fault_detected"] is True
    assert metrics["detection_delay_hours"] == 5
    assert metrics["false_alarm_count"] == 0
