"""
Automated closed-loop feedback tests:
Validates continuous live-traffic drift monitoring, autonomous retraining dispatch,
PromotionGate safety auditing, staging for human approval, and approved hot-swap.
"""
import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.monitor.continuous_monitor import LiveTrafficDriftMonitor
from src.registry.gate import PromotionGate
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


PASSING_KPIS = {
    "cost_total": 0.97,
    "daily_peak_average": 0.98,
    "discomfort_cold": 0.0,
    "discomfort_hot": 0.0,
    "unserved_energy": 0.0,
}


def test_retrain_stages_candidate_without_promoting(tmp_path, monkeypatch, client):
    """
    Drift-triggered retraining must stage a gate-passing candidate as PENDING_APPROVAL,
    leave Production and the serving model untouched, and only promote after a
    human calls POST /registry/approve.
    """
    import json

    from src.training import train_generalist_runner

    reg_file = str(tmp_path / "test_reg.json")
    monkeypatch.setenv("REGISTRY_FILE", reg_file)
    monkeypatch.setattr(train_generalist_runner, "evaluate_generalist_kpis", lambda *a, **k: dict(PASSING_KPIS))
    model_before = api._active_model_info.get("model_id")

    result = execute_autonomous_retrain(
        reason="test_drift_trigger",
        drifted_features=["outdoor_temp"],
        retrain_timesteps=300,
    )

    assert result["status"] == "RETRAIN_PENDING_APPROVAL"
    assert result["gate_decision"] == "PASS"
    assert "retrained_sac_" in result["model_id"]
    assert api._active_model_info.get("model_id") == model_before
    fingerprint_before = api.serving_fingerprint()

    with open(reg_file, encoding="utf-8") as f:
        state = json.load(f)
    assert state["production"] is None
    assert state["candidates"][-1]["model_id"] == result["model_id"]
    assert state["candidates"][-1]["status"] == "PENDING_APPROVAL"

    # Approval without an approver is refused.
    bad = client.post("/registry/approve", json={"candidate_id": result["model_id"], "approved_by": " "})
    assert bad.status_code == 400

    resp = client.post("/registry/approve", json={"candidate_id": result["model_id"], "approved_by": "operator"})
    assert resp.status_code == 200
    approval = resp.json()
    assert approval["status"] == "APPROVED_AND_PROMOTED"
    assert approval["action"] == "approve"
    assert approval["approved_by"] == "operator"
    assert approval["before"] == fingerprint_before
    assert approval["from"] == fingerprint_before.get("model_id")
    assert approval["to"] == approval["after"]["model_id"] == result["model_id"]
    assert approval["after"]["loaded"] is True
    assert len(approval["after"]["sha256"]) == 64
    assert len(approval["after"]["probe_actions"]) == 8
    assert api._active_model_info["model_id"] == result["model_id"]
    assert api._loaded_model is not None

    # A candidate cannot be approved twice.
    again = client.post("/registry/approve", json={"candidate_id": result["model_id"], "approved_by": "operator"})
    assert again.status_code == 400


def test_retrain_evaluation_failure_rejects_candidate(tmp_path, monkeypatch):
    """If empirical KPI evaluation fails, the candidate is rejected; no placeholder KPIs are used."""
    from src.training import train_generalist_runner

    reg_file = str(tmp_path / "test_reg.json")
    monkeypatch.setenv("REGISTRY_FILE", reg_file)
    monkeypatch.setattr(api, "train_and_save_generalist", lambda output_path, total_timesteps: None)

    def _boom(*args, **kwargs):
        raise RuntimeError("evaluation crashed")

    monkeypatch.setattr(train_generalist_runner, "evaluate_generalist_kpis", _boom)
    model_before = api._active_model_info.get("model_id")

    result = execute_autonomous_retrain(reason="test_eval_failure", retrain_timesteps=10)

    assert result["status"] == "RETRAIN_EVALUATION_FAILED"
    assert result["gate_decision"] == "NOT_EVALUATED"
    assert api._active_model_info.get("model_id") == model_before
    assert not os.path.exists(reg_file) or PromotionGate(registry_file=reg_file).get_production_model() is None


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


def test_live_drift_monitor_does_not_self_poison_baseline():
    """Monitor initialized without baseline_data must not adopt live traffic as its baseline."""
    monitor = LiveTrafficDriftMonitor(window_size=50, min_samples=10)
    for _ in range(15):
        monitor.record_observation([1.0, 2.0, 3.0])
    assert monitor.get_status()["has_baseline"] is False
    rep = monitor.evaluate_drift()
    assert rep["status"] == "INSUFFICIENT_DATA"
    assert rep["drift_detected"] is False
