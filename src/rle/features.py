"""
Feature engineering and leakage-free observation processing for CityLearn environments.
"""
import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical sine/cosine encodings for hour and month, plus weekend flag."""
    out = df.copy()
    if "hour" in out.columns:
        h = out["hour"].astype(float)
        out["hour_sin"] = np.sin(2.0 * np.pi * h / 24.0)
        out["hour_cos"] = np.cos(2.0 * np.pi * h / 24.0)

    if "month" in out.columns:
        m = out["month"].astype(float) - 1.0  # 0..11
        out["month_sin"] = np.sin(2.0 * np.pi * m / 12.0)
        out["month_cos"] = np.cos(2.0 * np.pi * m / 12.0)

    if "day_type" in out.columns:
        # CityLearn day_type: 1=weekday, 2=weekend, 3=holiday
        out["is_weekend"] = (out["day_type"] >= 2).astype(float)

    return out

def compute_net_load(df: pd.DataFrame, pv_nominal: Optional[float] = None) -> pd.Series:
    """
    Compute building net electrical load: (non_shiftable + cooling + dhw) - pv_generation.
    In CityLearn, raw CSV 'solar_generation' is inverter power in [W/kW].
    When pv_nominal (kW) is supplied, converts to actual physical [kWh]:
        pv_generation_kwh = solar_generation * (pv_nominal / 1000.0)
    """
    gross = pd.Series(0.0, index=df.index)
    if "non_shiftable_load" in df.columns:
        gross += df["non_shiftable_load"].fillna(0.0)
    if "cooling_demand" in df.columns:
        gross += df["cooling_demand"].fillna(0.0)
    if "dhw_demand" in df.columns:
        gross += df["dhw_demand"].fillna(0.0)

    pv = pd.Series(0.0, index=df.index)
    if "solar_generation" in df.columns:
        raw_solar = df["solar_generation"].fillna(0.0)
        if pv_nominal is not None and pv_nominal > 0.0:
            pv = raw_solar * (pv_nominal / 1000.0)
        elif raw_solar.mean() > 50.0:
            # Heuristic fallback if schema is missing: raw CSV is in W/kW, normalize to typical 2.5 kW array
            pv = raw_solar * 0.0025
        else:
            pv = raw_solar

    return gross - pv

def add_lag_features(df: pd.DataFrame, target_col: str = "net_load", lags: List[int] = [1, 2, 24]) -> pd.DataFrame:
    """Add backward-looking lag features strictly without future leakage."""
    out = df.copy()
    for lag in lags:
        out[f"{target_col}_lag_{lag}"] = out[target_col].shift(lag)
    # Trailing 24h rolling max
    out[f"{target_col}_rolling_peak_24h"] = out[target_col].rolling(window=24, min_periods=1).max()
    return out

class StrictStandardScaler:
    """
    StandardScaler that enforces strict separation between training fit
    and testing transform to avoid test-set data leakage.
    """
    def __init__(self, clip_val: float = 5.0):
        self.clip_val = clip_val
        self.means_: Dict[str, float] = {}
        self.stds_: Dict[str, float] = {}
        self.columns_: List[str] = []
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> "StrictStandardScaler":
        if columns is None:
            self.columns_ = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
        else:
            self.columns_ = [c for c in columns if c in df.columns]

        for col in self.columns_:
            valid = df[col].dropna()
            if len(valid) > 0:
                m = float(valid.mean())
                s = float(valid.std(ddof=0))
                self.means_[col] = m
                self.stds_[col] = s if s > 1e-6 else 1.0
            else:
                self.means_[col] = 0.0
                self.stds_[col] = 1.0

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before transforming data.")
        out = df.copy()
        for col in self.columns_:
            if col in out.columns:
                m = self.means_[col]
                s = self.stds_[col]
                vals = (out[col].fillna(m) - m) / s
                if self.clip_val is not None:
                    vals = np.clip(vals, -self.clip_val, self.clip_val)
                out[col] = vals
        return out

    def fit_transform(self, df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        self.fit(df, columns)
        return self.transform(df)

def build_scenario_feature_table(
    data_dir: str,
    building_id: str = "Building_1"
) -> pd.DataFrame:
    """
    Build integrated feature table for a single building within a scenario directory.
    Merges building load, weather, pricing, and carbon intensity.
    """
    b_path = os.path.join(data_dir, f"{building_id}.csv")
    w_path = os.path.join(data_dir, "weather.csv")
    p_path = os.path.join(data_dir, "pricing.csv")
    c_path = os.path.join(data_dir, "carbon_intensity.csv")

    df_b = pd.read_csv(b_path) if os.path.exists(b_path) else pd.DataFrame()
    df_w = pd.read_csv(w_path) if os.path.exists(w_path) else pd.DataFrame()
    df_p = pd.read_csv(p_path) if os.path.exists(p_path) else pd.DataFrame()
    df_c = pd.read_csv(c_path) if os.path.exists(c_path) else pd.DataFrame()

    merged = df_b.copy()
    # Align on index
    for name, df_other in [("weather", df_w), ("pricing", df_p), ("carbon", df_c)]:
        if not df_other.empty:
            for col in df_other.columns:
                if col not in merged.columns:
                    merged[col] = df_other[col].values[:len(merged)]

    # Add features
    from src.rle.common import get_building_pv_nominal_power
    pv_nominal = get_building_pv_nominal_power(data_dir, building_id=building_id)
    merged = add_temporal_features(merged)
    merged["net_load"] = compute_net_load(merged, pv_nominal=pv_nominal)
    merged = add_lag_features(merged, target_col="net_load", lags=[1, 2, 24])

    return merged
