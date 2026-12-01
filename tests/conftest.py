"""
Pytest fixtures for Phase 1 & Phase 2 testing.
"""
import os

# Initialize torch DLLs early on Windows to prevent DLL collision with other C extensions
try:
    import torch  # noqa: F401
except ImportError:
    pass

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def _isolate_auth_env(monkeypatch):
    """Prevent a developer's local .env AUTH_REQUIRED=true from breaking non-auth unit tests."""
    monkeypatch.setenv("AUTH_REQUIRED", "false")


@pytest.fixture
def sample_timeseries_df():
    """Generates synthetic hourly building time series data for 100 hours."""
    np.random.seed(42)
    hours = np.tile(np.arange(24), 5)[:100]
    months = np.ones(100, dtype=int) * 7
    day_types = np.ones(100, dtype=int)
    non_shiftable = np.random.uniform(1.0, 5.0, size=100)
    cooling = np.random.uniform(0.5, 3.0, size=100)
    dhw = np.random.uniform(0.1, 1.0, size=100)
    solar = np.clip(np.sin(np.pi * hours / 24) * 4.0, 0, None)
    temp = 20.0 + 10.0 * np.sin(np.pi * (hours - 6) / 24)

    return pd.DataFrame({
        "month": months,
        "hour": hours,
        "day_type": day_types,
        "non_shiftable_load": non_shiftable,
        "cooling_demand": cooling,
        "dhw_demand": dhw,
        "solar_generation": solar,
        "outdoor_dry_bulb_temperature": temp,
    })
