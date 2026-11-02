"""Tests for sandboxed Sim-to-Real Shadow Mode Gateway & fail-closed fallback."""
import time

import numpy as np
import pytest

from src.assets.schema import AssetDescriptor
from src.serving.shadow_mode import (
    RuleBasedFallbackController,
    ShadowModeGateway,
    TelemetryFrame,
)


@pytest.fixture
def battery_desc():
    return AssetDescriptor(
        asset_id="test_bess_shadow",
        family="electrical_storage",
        capacity=14.0,
        power_limit=5.0,
        efficiency=0.95,
        action_min=-1.0,
        action_max=1.0,
        reversible=True,
    )


def test_valid_telemetry_inference(battery_desc):
    gateway = ShadowModeGateway()
    now = time.time()
    frame = TelemetryFrame(
        timestamp=now,
        asset_id=battery_desc.asset_id,
        sensor_readings={"soc": 0.55, "electricity_price": 0.10, "power_kw": 2.0},
        schema_version="1.0",
        asset_family=battery_desc.family,
    )

    res = gateway.process_telemetry(frame, battery_desc, current_time=now)
    assert res.is_fallback is False
    assert res.fallback_reason is None
    assert res.latency_ms < 50.0  # Real-time SLA
    assert res.is_safe is True
    assert battery_desc.action_min <= res.policy_action[0] <= battery_desc.action_max


def test_stale_telemetry_triggers_fail_closed_fallback(battery_desc):
    gateway = ShadowModeGateway(max_staleness_seconds=300.0)
    now = time.time()
    stale_timestamp = now - 350.0  # 350 seconds old > 300s threshold
    frame = TelemetryFrame(
        timestamp=stale_timestamp,
        asset_id=battery_desc.asset_id,
        sensor_readings={"soc": 0.55, "electricity_price": 0.10},
        schema_version="1.0",
    )

    res = gateway.process_telemetry(frame, battery_desc, current_time=now)
    assert res.is_fallback is True
    assert "Stale telemetry" in res.fallback_reason
    assert res.policy_action == [0.0]  # Fail-closed idle action


def test_corrupted_nan_telemetry_triggers_fallback(battery_desc):
    gateway = ShadowModeGateway()
    now = time.time()
    frame = TelemetryFrame(
        timestamp=now,
        asset_id=battery_desc.asset_id,
        sensor_readings={"soc": np.nan, "electricity_price": 0.15},
        schema_version="1.0",
    )

    res = gateway.process_telemetry(frame, battery_desc, current_time=now)
    assert res.is_fallback is True
    assert "Corrupted" in res.fallback_reason
    assert len(res.warnings) > 0


def test_unsupported_schema_version_triggers_fallback(battery_desc):
    gateway = ShadowModeGateway()
    now = time.time()
    frame = TelemetryFrame(
        timestamp=now,
        asset_id=battery_desc.asset_id,
        sensor_readings={"soc": 0.50},
        schema_version="2.5_unsupported",
    )

    res = gateway.process_telemetry(frame, battery_desc, current_time=now)
    assert res.is_fallback is True
    assert "Unsupported schema" in res.fallback_reason


def test_latency_sla_benchmarks(battery_desc):
    gateway = ShadowModeGateway(sla_latency_ms=50.0)
    now = time.time()

    # Process 20 mock frames
    for i in range(20):
        frame = TelemetryFrame(
            timestamp=now,
            asset_id=battery_desc.asset_id,
            sensor_readings={"soc": 0.50 + i * 0.01, "electricity_price": 0.15},
        )
        gateway.process_telemetry(frame, battery_desc, current_time=now)

    bench = gateway.get_benchmarks()
    assert bench["total_evaluations"] == 20
    assert "p50_ms" in bench
    assert "p95_ms" in bench
    assert "p99_ms" in bench
    assert bench["p99_ms"] < 50.0
    assert bench["sla_compliance_pct"] >= 95.0
