"""
Drift and fault injection harness for testing MLOps monitoring baselines.
Injects labeled perturbations: tariff shifts, sensor bias/stuck, and hardware degradation.
"""
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def inject_tariff_shock(
    df: pd.DataFrame,
    start_step: int = 300,
    end_step: int = 500,
    multiplier: float = 2.5
) -> pd.DataFrame:
    """Inject unexpected peak electricity tariff spike (regulatory/market shift)."""
    out = df.copy()
    target_col = "electricity_pricing" if "electricity_pricing" in out.columns else "pricing"
    if target_col in out.columns:
        out["ground_truth_fault"] = 0
        mask = (out.index >= start_step) & (out.index < end_step)
        out.loc[mask, target_col] = out.loc[mask, target_col] * multiplier
        out.loc[mask, "ground_truth_fault"] = 1
        out.loc[mask, "fault_type"] = "tariff_shock"
    return out

def inject_sensor_drift(
    df: pd.DataFrame,
    sensor_col: str = "outdoor_dry_bulb_temperature",
    start_step: int = 300,
    offset_celsius: float = 5.0
) -> pd.DataFrame:
    """Inject systematic positive temperature bias (sensor miscalibration)."""
    out = df.copy()
    if sensor_col in out.columns:
        out["ground_truth_fault"] = 0
        mask = out.index >= start_step
        out.loc[mask, sensor_col] = out.loc[mask, sensor_col] + offset_celsius
        out.loc[mask, "ground_truth_fault"] = 1
        out.loc[mask, "fault_type"] = "sensor_bias"
    return out

def inject_sensor_stuck(
    df: pd.DataFrame,
    sensor_col: str = "indoor_dry_bulb_temperature",
    start_step: int = 300,
    end_step: int = 450
) -> pd.DataFrame:
    """Inject frozen/stuck sensor reading (hardware telemetry failure)."""
    out = df.copy()
    if sensor_col in out.columns and len(out) > start_step:
        out["ground_truth_fault"] = 0
        stuck_val = float(out.loc[start_step, sensor_col])
        mask = (out.index >= start_step) & (out.index < end_step)
        out.loc[mask, sensor_col] = stuck_val
        out.loc[mask, "ground_truth_fault"] = 1
        out.loc[mask, "fault_type"] = "sensor_stuck"
    return out

def inject_battery_fade(
    df: pd.DataFrame,
    fade_factor: float = 0.70,
    start_step: int = 400
) -> pd.DataFrame:
    """Simulate severe battery capacity degradation (State-of-Health fade)."""
    out = df.copy()
    out["ground_truth_fault"] = 0
    mask = out.index >= start_step
    out.loc[mask, "ground_truth_fault"] = 1
    out.loc[mask, "fault_type"] = "battery_fade"
    out["battery_effective_capacity_ratio"] = 1.0
    out.loc[mask, "battery_effective_capacity_ratio"] = fade_factor
    return out
