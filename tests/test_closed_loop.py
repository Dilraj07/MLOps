"""
Automated closed-loop feedback tests:
Validates continuous live-traffic drift monitoring, autonomous retraining dispatch,
PromotionGate safety auditing, and atomic hot-swapping in serving runtime.
"""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.monitor.continuous_monitor import LiveTrafficDriftMonitor
from src.serving import api
from src.serving.api import (
    app,
    execute_autonomous_retrain,
)


@pytest.fixture
def client():
    return TestClient(app)


def test_continuous_drift_monitor_buffer_and_status():
    """Verify sliding buffer records observations and reports status correctly."""
    rng = np.random.RandomState(42)
    monitor = LiveTrafficDriftMonitor(window_size=100, min_samples=20, psi_threshold=0.25)
    baseline = rng.normal(loc=20.0, scale=2.0, size=(100, 5))
    monitor.set_baseline(baseline, feature_names=[f"sensor_{i}" for i in range(5)])

    # Record 40 samples from same distribution
    for _ in range(40):
        sample = rng.normal(loc=20.0, scale=2.0, size=5)
        monitor.record_observation(sample)

    status = monitor.get_status()
    assert status["total_inferences_recorded"] == 40
    assert status["current_buffer_size"] == 40
    assert status["has_baseline"] is True

    rep = monitor.evaluate_drift()
    assert rep["status"] == "EVALUATED"
    assert rep["n_samples"] == 40
    assert rep["drift_detected"] is False  # Similar distribution, no drift

    monitor.reset_buffer()
    assert monitor.get_status()["current_buffer_size"] == 0


def test_continuous_drift_monitor_detects_distribution_shift():
    """Verify monitor flags drift when live observations diverge from baseline."""
    monitor = LiveTrafficDriftMonitor(window_size=100, min_samples=20, psi_threshold=0.20)
    baseline = np.random.normal(loc=20.0, scale=1.0, size=(100, 4))
    monitor.set_baseline(baseline, feature_names=["temp", "humidity", "solar", "price"])

    # Ingest shifted samples (e.g. extreme heat wave / sensor drift)
    for _ in range(30):
        shifted_sample = np.random.normal(loc=45.0, scale=1.0, size=4)
        monitor.record_observation(shifted_sample)

    rep = monitor.evaluate_drift()
    assert rep["status"] == "EVALUATED"
    assert rep["drift_detected"] is True
    assert rep["mean_psi"] >= 0.20
    assert len(rep["drifted_features"]) > 0


def test_autonomous_retrain_and_hotswap_pipeline(tmp_path, monkeypatch):
    """
    Verify complete autonomous feedback pipeline:
    Train candidate -> Audit through PromotionGate -> Update registry -> Hot-swap serving model.
    """
    reg_file = str(tmp_path / "test_reg.json")
    monkeypatch.setenv("REGISTRY_FILE", reg_file)

    result = execute_autonomous_retrain(
        reason="test_drift_trigger",
        drifted_features=["outdoor_temp"],
        retrain_timesteps=300,
    )

    assert result["status"] == "RETRAIN_AND_HOTSWAP_SUCCESS"
    assert result["gate_decision"] == "PASS"
    assert "retrained_sac_" in result["model_id"]
    assert result["active_model"]["model_id"] == result["model_id"]
    assert api._active_model_info["model_id"] == result["model_id"]
    assert api._loaded_model is not None


def test_drift_monitor_endpoints(client):
    """Test /monitor/drift/status and /monitor/drift/evaluate HTTP endpoints."""
    # Status endpoint
    resp = client.get("/monitor/drift/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "window_capacity" in data
    assert "total_inferences_recorded" in data

    # Force evaluation endpoint
    eval_resp = client.post("/monitor/drift/evaluate")
    assert eval_resp.status_code == 200
    rep = eval_resp.json()
    assert "status" in rep
    assert "drift_detected" in rep


def test_continuous_drift_monitor_background_worker_lifecycle():
    """Verify background worker thread starts, runs, and stops cleanly."""
    monitor = LiveTrafficDriftMonitor(window_size=50, min_samples=10, psi_threshold=0.20)
    monitor.start_background_service(interval_seconds=0.1)
    status = monitor.get_status()
    assert status["background_service_running"] is True
    time.sleep(0.25)
    monitor.stop_background_service()
    status_stopped = monitor.get_status()
    assert status_stopped["background_service_running"] is False
