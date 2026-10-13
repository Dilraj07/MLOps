"""
Unit tests for feature engineering, cyclical encoding,
and strict train/test data leakage prevention.
"""
import os

import numpy as np
import pandas as pd
import pytest
import yaml

from src.rle.features import (
    StrictStandardScaler,
    add_lag_features,
    add_temporal_features,
    compute_net_load,
)


def test_temporal_cyclical_encoding(sample_timeseries_df):
    df_feat = add_temporal_features(sample_timeseries_df)
    assert "hour_sin" in df_feat.columns
    assert "hour_cos" in df_feat.columns
    assert "month_sin" in df_feat.columns
    assert "month_cos" in df_feat.columns

    # Verify sin^2 + cos^2 = 1.0 identity
    hour_identity = df_feat["hour_sin"] ** 2 + df_feat["hour_cos"] ** 2
    np.testing.assert_allclose(hour_identity, 1.0, atol=1e-5)

    month_identity = df_feat["month_sin"] ** 2 + df_feat["month_cos"] ** 2
    np.testing.assert_allclose(month_identity, 1.0, atol=1e-5)

def test_net_load_computation(sample_timeseries_df):
    net = compute_net_load(sample_timeseries_df)
    expected = (
        sample_timeseries_df["non_shiftable_load"]
        + sample_timeseries_df["cooling_demand"]
        + sample_timeseries_df["dhw_demand"]
        - sample_timeseries_df["solar_generation"]
    )
    pd.testing.assert_series_equal(net, expected, check_names=False)

def test_lag_features_no_future_leakage(sample_timeseries_df):
    df = sample_timeseries_df.copy()
    df["net_load"] = compute_net_load(df)
    df_lag1 = add_lag_features(df, target_col="net_load", lags=[1, 24])

    # Alter future values at t >= 50
    df_altered = df.copy()
    df_altered.loc[50:, "net_load"] = df_altered.loc[50:, "net_load"] * 999.0
    df_lag2 = add_lag_features(df_altered, target_col="net_load", lags=[1, 24])

    # Past lags (t < 50) MUST be strictly identical between original and altered
    pd.testing.assert_series_equal(df_lag1.loc[:49, "net_load_lag_1"], df_lag2.loc[:49, "net_load_lag_1"])
    pd.testing.assert_series_equal(df_lag1.loc[:49, "net_load_rolling_peak_24h"], df_lag2.loc[:49, "net_load_rolling_peak_24h"])

def test_scaler_no_test_leakage(sample_timeseries_df):
    train_split = sample_timeseries_df.iloc[:60].copy()
    test_split = sample_timeseries_df.iloc[60:].copy()

    scaler = StrictStandardScaler()
    scaler.fit(train_split, columns=["outdoor_dry_bulb_temperature"])
    train_mean_1 = scaler.means_["outdoor_dry_bulb_temperature"]

    # Even if test split is wildly perturbed, fitted train statistics must not change
    test_perturbed = test_split.copy()
    test_perturbed["outdoor_dry_bulb_temperature"] += 1000.0

    transformed_test = scaler.transform(test_perturbed)
    train_mean_2 = scaler.means_["outdoor_dry_bulb_temperature"]

    assert train_mean_1 == train_mean_2
    assert scaler.is_fitted is True
    # Transformed data is clipped within range
    assert transformed_test["outdoor_dry_bulb_temperature"].max() <= 5.0

def test_features_yaml_registry_valid():
    config_path = os.path.join("configs", "features.yaml")
    assert os.path.exists(config_path), "configs/features.yaml must exist"
    with open(config_path, "r", encoding="utf-8") as f:
        registry = yaml.safe_load(f)

    assert "features" in registry
    assert "temporal" in registry["features"]
    assert "grid_signals" in registry["features"]
    assert "asset_state" in registry["features"]
    assert "normalization" in registry
    assert registry["normalization"]["fit_on"] == "train_split_only"
