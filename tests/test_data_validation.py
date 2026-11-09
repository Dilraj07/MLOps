"""
Unit tests for data validation, schema integrity, and physical boundary enforcement.
"""
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.data.validator import DataValidator, validate_dataframe


def test_valid_dataframe_passes(sample_timeseries_df):
    report = validate_dataframe(sample_timeseries_df)
    assert report.is_valid is True
    assert len(report.violations) == 0
    assert report.total_rows == len(sample_timeseries_df)


def test_out_of_bounds_temperature_fails(sample_timeseries_df):
    df = sample_timeseries_df.copy()
    df.loc[5, "outdoor_dry_bulb_temperature"] = 120.0  # Physically impossible outdoor temp
    report = validate_dataframe(df)
    assert report.is_valid is False
    assert any("outdoor_dry_bulb_temperature" in v for v in report.violations)
    assert report.out_of_bounds_counts["outdoor_dry_bulb_temperature"] == 1


def test_negative_solar_generation_fails(sample_timeseries_df):
    df = sample_timeseries_df.copy()
    df.loc[10, "solar_generation"] = -50.0  # Negative generation violates physics
    report = validate_dataframe(df)
    assert report.is_valid is False
    assert any("solar_generation" in v for v in report.violations)


def test_nan_missing_values_fails(sample_timeseries_df):
    df = sample_timeseries_df.copy()
    df.loc[2, "cooling_demand"] = np.nan
    report = validate_dataframe(df, strict=True)
    assert report.is_valid is False
    assert any("cooling_demand" in v for v in report.violations)
    assert report.missing_counts["cooling_demand"] == 1


def test_empty_dataframe_fails():
    empty_df = pd.DataFrame()
    report = validate_dataframe(empty_df)
    assert report.is_valid is False
    assert "empty" in report.violations[0].lower()


def test_file_and_directory_validation(sample_timeseries_df):
    with tempfile.TemporaryDirectory() as tmpdir:
        f1 = os.path.join(tmpdir, "valid.csv")
        sample_timeseries_df.to_csv(f1, index=False)

        bad_df = sample_timeseries_df.copy()
        bad_df.loc[0, "electricity_pricing"] = -10.0
        f2 = os.path.join(tmpdir, "invalid.csv")
        bad_df.to_csv(f2, index=False)

        validator = DataValidator()
        rep1 = validator.validate_file(f1)
        assert rep1.is_valid is True

        rep2 = validator.validate_file(f2)
        assert rep2.is_valid is False

        dir_reps = validator.validate_directory(tmpdir)
        assert len(dir_reps) == 2
