"""
Run drift and fault injection benchmark on feature streams.
Uses Evidently for primary drift detection, with legacy PSI as fallback.
"""
import os

import numpy as np
import pandas as pd

from src.monitor.detectors import (
    HAS_EVIDENTLY,
    DriftMonitor,
    compute_ks_test,
    compute_psi,
    evaluate_monitor_performance,
)
from src.monitor.injectors import (
    inject_sensor_drift,
    inject_sensor_stuck,
    inject_tariff_shock,
)
from src.rle.common import resolve_dataset_path


def run_drift_benchmark() -> pd.DataFrame:
    print("Running drift and fault monitoring benchmark...")
    cz1_dir = resolve_dataset_path("hvac_cz1")
    b1_path = os.path.join(cz1_dir, "Building_1.csv")
    w_path = os.path.join(cz1_dir, "weather.csv")
    p_path = os.path.join(cz1_dir, "pricing.csv")

    df_b = pd.read_csv(b1_path)
    df_w = pd.read_csv(w_path) if os.path.exists(w_path) else pd.DataFrame()
    df_p = pd.read_csv(p_path) if os.path.exists(p_path) else pd.DataFrame()

    df = df_b.copy()
    if not df_w.empty:
        for c in df_w.columns:
            if c not in df.columns:
                df[c] = df_w[c].values[:len(df)]
    if not df_p.empty:
        for c in df_p.columns:
            if c not in df.columns:
                df[c] = df_p[c].values[:len(df)]

    baseline_slice = df.iloc[:720]
    test_slice = df.iloc[720:1440].reset_index(drop=True)

    experiments = [
        ("Clean (Benign Season)", test_slice.copy(), "outdoor_dry_bulb_temperature"),
        ("Sensor Drift (+5C Bias)", inject_sensor_drift(test_slice.copy(), start_step=200, offset_celsius=5.0), "outdoor_dry_bulb_temperature"),
        ("Sensor Stuck (Frozen Temp)", inject_sensor_stuck(test_slice.copy(), start_step=200, end_step=400), "indoor_dry_bulb_temperature"),
        ("Tariff Shock (2.5x Spike)", inject_tariff_shock(test_slice.copy(), start_step=200, end_step=400, multiplier=2.5),
         "electricity_pricing" if "electricity_pricing" in test_slice.columns else "pricing"),
    ]

    records = []
    for exp_name, exp_df, target_col in experiments:
        if target_col not in exp_df.columns:
            continue
        ref_vals = baseline_slice[target_col].dropna().values
        curr_vals = exp_df[target_col].dropna().values

        psi = compute_psi(ref_vals, curr_vals)
        ks_stat, p_val = compute_ks_test(ref_vals, curr_vals)

        evidently_drift = False
        if HAS_EVIDENTLY:
            try:
                monitor = DriftMonitor(baseline_slice[[target_col]].dropna().reset_index(drop=True))
                ev_result = monitor.check_drift(exp_df[[target_col]].dropna().reset_index(drop=True))
                evidently_drift = ev_result["dataset_drift_detected"]
            except Exception:
                evidently_drift = psi >= 0.20

        alarms = np.zeros(len(exp_df), dtype=int)
        for i in range(48, len(exp_df)):
            w_vals = exp_df.loc[i - 24:i, target_col].dropna().values
            w_psi = compute_psi(ref_vals, w_vals)
            if w_psi >= 0.20:
                alarms[i] = 1

        gt_fault = exp_df.get("ground_truth_fault", pd.Series(0, index=exp_df.index)).values
        metrics = evaluate_monitor_performance(gt_fault, alarms)

        records.append({
            "experiment": exp_name,
            "feature": target_col,
            "overall_PSI": round(psi, 3),
            "KS_statistic": round(ks_stat, 3),
            "p_value": round(p_val, 4),
            "evidently_drift": evidently_drift,
            "detection_delay_hours": metrics["detection_delay_hours"],
            "false_alarms_per_month": metrics["false_alarms_per_month"],
            "alarm_triggered": bool(psi >= 0.20 or metrics["fault_detected"] or evidently_drift),
        })

    res_df = pd.DataFrame(records)
    os.makedirs("reports", exist_ok=True)
    res_df.to_csv("reports/drift_benchmark.csv", index=False)
    print("Drift benchmark completed. Saved to reports/drift_benchmark.csv")
    return res_df


if __name__ == "__main__":
    df_res = run_drift_benchmark()
    print(df_res.to_string())
