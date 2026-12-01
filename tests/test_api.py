"""
Integration tests for the FastAPI serving API (src/serving/api.py).
Tests liveness, readiness, dynamic model loading, prediction,
compatibility checking, transfer diagnosis, shadow gateway,
district coordination, and automated drift alerting.
"""
import json
import time

from fastapi.testclient import TestClient

from src.serving.api import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert "model_algorithm" in data


def test_ready_endpoint():
    resp = client.get("/ready")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ready"] is True
    assert data["model_loaded"] is True
    assert data["model_id"] is not None
    assert data["model_path"] is not None


def test_metadata_endpoint():
    resp = client.get("/metadata")
    assert resp.status_code == 200
    data = resp.json()
    assert data["service_name"] == "Energy RL Controller Serving API"
    assert data["version"] == "2.0.0"
    assert data["schema_version"] == "1.0"
    assert "battery_storage" in data["supported_asset_families"]
    assert "active_model" in data
    assert "registry_production_entry" in data


def test_metrics_endpoint():
    resp = client.get("/metrics")
    assert resp.status_code == 200
    text = resp.text
    assert "inference_requests_total" in text
    assert "shadow_inferences_total" in text


def test_reload_endpoint():
    resp = client.post("/reload")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "RELOAD_SUCCESSFUL"
    assert "active_model" in data


def test_predict_endpoint():
    # 9-dim descriptor + 42-dim observation = 51-dim input matching SAC checkpoint
    payload = {
        "asset_descriptor": [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
        "observation": [0.5] * 42,
        "asset_family": "battery_storage",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "action" in data
    assert len(data["action"]) > 0
    assert data["is_safe"] is True
    assert data["latency_ms"] >= 0.0


def test_compatibility_check_endpoint():
    payload = {
        "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml",
        "training_descriptor_paths": [
            "configs/descriptors/commercial_chiller_50kw.yaml",
            "configs/descriptors/fleet_ev_charger_7kw.yaml",
        ],
    }
    resp = client.post("/compatibility/check", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "verdict" in data
    assert "overall_score" in data
    assert "dimension_scores" in data
    assert data["overall_score"] >= 0.0


def test_transfer_diagnose_endpoint():
    payload = {
        "descriptor_path": "configs/descriptors/fleet_ev_charger_7kw.yaml",
        "training_descriptor_paths": [
            "configs/descriptors/residential_battery_10kwh.yaml",
        ],
        "eval_kpis": {
            "cost_total": 1.25,
            "daily_peak_average": 1.30,
            "unserved_energy": 5.0,
            "discomfort_cold": 0.0,
            "discomfort_hot": 0.0,
        },
    }
    resp = client.post("/transfer/diagnose", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "primary_cause" in data
    assert "recommended_fixes" in data
    assert "asset_optimization_plan" in data


def test_shadow_telemetry_valid():
    payload = {
        "timestamp": time.time(),
        "asset_id": "bess_01",
        "sensor_readings": {"soc": 0.55, "power_kw": 2.1, "grid_price": 4.5},
        "schema_version": "1.0",
        "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml",
    }
    resp = client.post("/shadow/telemetry", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_fallback"] is False
    assert data["latency_ms"] < 150.0


def test_shadow_telemetry_stale_fallback():
    payload = {
        "timestamp": time.time() - 500.0,  # 500 seconds old (> 300s SLA)
        "asset_id": "bess_01",
        "sensor_readings": {"soc": 0.55, "power_kw": 2.1, "grid_price": 4.5},
        "schema_version": "1.0",
        "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml",
    }
    resp = client.post("/shadow/telemetry", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_fallback"] is True
    assert "stale" in data["fallback_reason"].lower()


def test_district_coordinate_endpoint():
    payload = {
        "hour": 18,
        "feeder_capacity_kw": 50.0,
        "requested_actions": {
            "bldg_residential_01": 5.0,
            "bldg_commercial_02": 35.0,
            "bldg_ev_depot_03": 25.0,
        },
    }
    resp = client.post("/district/coordinate", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["coordinated_demand_kw"] <= 50.0 + 1e-4
    assert data["is_constrained"] is True
    assert data["curtailment_kw"] > 0.0


def test_drift_alert_webhook(tmp_path, monkeypatch):
    reg_file = str(tmp_path / "test_reg.json")
    monkeypatch.setenv("REGISTRY_FILE", reg_file)

    payload = {
        "alert_source": "evidently_drift_monitor",
        "dataset_name": "cz1_building_1_telemetry",
        "n_drifted_columns": 2,
        "drifted_features": ["net_load", "indoor_temp"],
        "severity": "high",
        "trigger_retrain": True,
    }
    resp = client.post("/alerts/drift", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ALERT_PROCESSED"
    assert data["retrain_triggered"] is True
    assert data["retrain_job_id"] is not None
    assert data["alert_summary"]["severity"] == "high"


def test_correlation_id_and_timing_headers():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "X-Correlation-ID" in resp.headers
    assert "X-Response-Time-Ms" in resp.headers
    assert float(resp.headers["X-Response-Time-Ms"]) >= 0.0


def test_api_key_security_middleware(monkeypatch):
    import os

    # Set temporary production API key
    monkeypatch.setenv("API_KEY", "super-secret-key-123")

    payload = {
        "asset_descriptor": [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
        "observation": [0.5] * 42,
        "asset_family": "battery_storage",
    }

    # 1. Unauthenticated request should be rejected (401)
    resp_unauth = client.post("/predict", json=payload)
    assert resp_unauth.status_code == 401

    # 2. Public endpoints like /ready and /health remain accessible without token
    resp_ready = client.get("/ready")
    assert resp_ready.status_code == 200

    # 3. Authenticated request with correct header succeeds (200)
    resp_auth = client.post(
        "/predict", json=payload, headers={"X-API-Key": "super-secret-key-123"}
    )
    assert resp_auth.status_code == 200


def test_predict_dimension_mismatch_returns_422():
    payload = {
        "asset_descriptor": [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
        "observation": [0.5] * 5,  # Too short (5 instead of 42)
        "asset_family": "battery_storage",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
    assert "dimension mismatch" in resp.json()["detail"].lower()


def test_predict_nan_input_triggers_fail_closed_fallback():
    import json

    corrupted_obs = [0.5] * 42
    corrupted_obs[10] = float("nan")  # Inject sensor NaN
    payload = {
        "asset_descriptor": [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
        "observation": corrupted_obs,
        "asset_family": "battery_storage",
    }
    raw_json = json.dumps(payload, allow_nan=True)
    resp = client.post(
        "/predict", content=raw_json, headers={"Content-Type": "application/json"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_safe"] is False
    assert data["was_projected"] is True
    assert "fail-closed fallback" in data["explanation"].lower()
    assert all(a == 0.0 for a in data["action"])


def test_rollback_endpoint(tmp_path, monkeypatch):
    from src.registry.gate import PromotionGate

    reg_file = str(tmp_path / "test_reg.json")
    monkeypatch.setenv("REGISTRY_FILE", reg_file)

    dummy_model = str(tmp_path / "test_model.zip")
    with open(dummy_model, "w", encoding="utf-8") as f:
        f.write("mock model binary content")

    gate = PromotionGate(registry_file=reg_file)
    gate.promote_candidate(
        "model_A", {"cost": 1.0, "daily_peak": 1.0}, model_path=dummy_model
    )
    gate.promote_candidate(
        "model_B", {"cost": 0.9, "daily_peak": 0.95}, model_path=dummy_model
    )

    resp = client.post("/rollback")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ROLLBACK_SUCCESSFUL"
    assert data["registry_rollback_result"]["active_production"] == "model_A"


def test_persistent_structured_logging():
    """Verify that requests write valid structured single-line JSON records to logs/serving.log."""
    import os

    from src.serving.logger import LOG_FILE

    # Trigger a request that is logged
    resp = client.get("/metadata")
    assert resp.status_code == 200

    assert os.path.exists(LOG_FILE), f"Expected persistent log file at {LOG_FILE}"
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    assert len(lines) > 0

    # Verify line format
    latest_log = json.loads(lines[-1])
    assert "timestamp" in latest_log
    assert "level" in latest_log
    assert "logger" in latest_log
    assert "message" in latest_log


def test_drift_incident_audit_trail_and_history(tmp_path, monkeypatch):
    """Verify drift alerts are persisted to on-disk audit store and accessible via history endpoint."""
    reg_file = str(tmp_path / "test_reg.json")
    monkeypatch.setenv("REGISTRY_FILE", reg_file)

    drift_payload = {
        "alert_source": "test_monitor",
        "dataset_name": "test_suite_telemetry",
        "n_drifted_columns": 2,
        "drifted_features": ["temperature", "power_kw"],
        "severity": "high",
        "trigger_retrain": True,
    }
    resp = client.post("/alerts/drift", json=drift_payload)
    assert resp.status_code == 200

    resp_hist = client.get("/alerts/drift/history")
    assert resp_hist.status_code == 200
    data = resp_hist.json()
    assert data["total_incidents"] > 0
    assert any(inc.get("dataset_name") == "test_suite_telemetry" for inc in data["incidents"])





def test_sim_page_missing_returns_404(tmp_path, monkeypatch):
    """/sim returns 404 (not a server error) when the simulator page has not been built."""
    from src.serving import api

    monkeypatch.setattr(api, "SIMULATOR_PAGE", str(tmp_path / "missing" / "index.html"))
    resp = client.get("/sim")
    assert resp.status_code == 404


def test_sim_page_served_when_present(tmp_path, monkeypatch):
    from src.serving import api

    page = tmp_path / "index.html"
    page.write_text("<html><body>sim</body></html>", encoding="utf-8")
    monkeypatch.setattr(api, "SIMULATOR_PAGE", str(page))
    resp = client.get("/sim")
    assert resp.status_code == 200
    assert "sim" in resp.text


def test_shadow_telemetry_prometheus_labels_are_bounded():
    """Fallback Prometheus metric labels must be bounded categories, never dynamic float strings."""
    for age_s in (450.0, 912.3):
        payload = {
            "timestamp": time.time() - age_s,
            "asset_id": "test_battery_cardinality",
            "sensor_readings": {"soc": 0.5, "electricity_price": 0.15},
            "schema_version": "1.0",
            "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml",
        }
        resp = client.post("/shadow/telemetry", json=payload)
        assert resp.status_code == 200
        assert resp.json()["is_fallback"] is True

    metrics_text = client.get("/metrics").text
    assert 'fallback_invocations_total{reason="stale_telemetry"}' in metrics_text
    assert "Stale telemetry: timestamp is" not in metrics_text


def test_predict_soc_projection_enforces_bounds():
    """Verify /predict applies state-dependent SOC projection and reports is_safe=True."""
    payload = {
        "asset_descriptor": [10.0, 5.0, 0.95, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0],
        "observation": [0.5] * 42,
        "asset_family": "battery_storage",
        "soc": 0.95,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_safe"] is True
    assert data["action"][0] <= 1e-6


def test_metadata_reports_runtime_framework():
    """Verify /metadata reports actual runtime Stable-Baselines3 and PyTorch versions."""
    import stable_baselines3
    import torch

    resp = client.get("/metadata")
    assert resp.status_code == 200
    fw = resp.json()["active_model"]["framework"]
    assert stable_baselines3.__version__ in fw
    assert torch.__version__ in fw


def test_shadow_gateway_pads_to_expected_obs_dim():
    """Verify ShadowModeGateway pads telemetry vector to expected_obs_dim when wired to RL model."""
    from src.assets.schema import AssetDescriptor
    from src.serving.shadow_mode import ShadowModeGateway, TelemetryFrame

    seen_shapes = []

    def fake_policy(obs):
        seen_shapes.append(obs.shape)
        return [0.25]

    gw = ShadowModeGateway(policy_fn=fake_policy, expected_obs_dim=51)
    desc = AssetDescriptor.load_yaml("configs/descriptors/residential_battery_10kwh.yaml")
    frame = TelemetryFrame(
        timestamp=time.time(),
        asset_id="bat_pad_test",
        sensor_readings={"soc": 0.5, "electricity_price": 0.15},
    )
    res = gw.process_telemetry(frame, desc)
    assert seen_shapes == [(51,)]
    assert res.policy_action == [0.25]
    assert res.is_fallback is False


def test_present_page_served():
    """Verify /present serves the dedicated presentation simulator."""
    resp = client.get("/present")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "24-Hour Smart Building Digital Twin Replay" in resp.text

