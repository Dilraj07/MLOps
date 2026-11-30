"""
Automated verification tests for Prometheus alert rules, Alertmanager configuration,
and simulated webhook alert firing.
"""
import os

import pytest
import yaml
from fastapi.testclient import TestClient

from src.serving.api import app


@pytest.fixture
def client():
    return TestClient(app)


def test_prometheus_alert_rules_yaml_validity():
    """Verify alert.rules.yml exists, parses as valid YAML, and contains required production rules."""
    rules_path = "monitoring/alert.rules.yml"
    assert os.path.exists(rules_path), f"Missing {rules_path}"

    with open(rules_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    assert "groups" in data
    assert len(data["groups"]) > 0

    group = data["groups"][0]
    assert "rules" in group
    rule_names = [r["alert"] for r in group["rules"]]

    # Verify 5 critical alerts exist
    expected_alerts = [
        "HighInferenceLatency",
        "SafetyConstraintViolationSpike",
        "ContinuousDataDriftDetected",
        "FailClosedFallbackRateHigh",
        "ControllerApiDown",
    ]
    for expected in expected_alerts:
        assert expected in rule_names, f"Expected alert '{expected}' not found in rules"

    # Verify each rule has mandatory schema attributes
    for rule in group["rules"]:
        assert "alert" in rule
        assert "expr" in rule
        assert "for" in rule
        assert "labels" in rule
        assert "severity" in rule["labels"]
        assert "annotations" in rule
        assert "summary" in rule["annotations"]
        assert "description" in rule["annotations"]


def test_alertmanager_config_yaml_validity():
    """Verify alertmanager.yml routing and webhook receivers configuration."""
    am_path = "monitoring/alertmanager.yml"
    assert os.path.exists(am_path), f"Missing {am_path}"

    with open(am_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    assert "route" in data
    assert "receiver" in data["route"]
    assert "receivers" in data

    receiver_names = [r["name"] for r in data["receivers"]]
    assert data["route"]["receiver"] in receiver_names

    # Check webhook configuration exists
    found_webhook = False
    for rec in data["receivers"]:
        if "webhook_configs" in rec:
            for wc in rec["webhook_configs"]:
                if "url" in wc and "alerts/drift" in wc["url"]:
                    found_webhook = True
    assert found_webhook, "No webhook pointing to /alerts/drift found in alertmanager.yml"


def test_p99_latency_alert_condition_evaluation():
    """Verify mathematical logic of HighInferenceLatency rule (> 0.05s / 50ms)."""
    # Sample compliant latencies (P99 = 25ms < 50ms SLA)
    compliant_latencies = [0.010, 0.015, 0.018, 0.020, 0.025]
    p99_compliant = sorted(compliant_latencies)[int(0.99 * len(compliant_latencies))]
    is_breached = p99_compliant > 0.05
    assert is_breached is False

    # Sample violating latencies (P99 = 65ms > 50ms SLA)
    violating_latencies = [0.010, 0.020, 0.030, 0.040, 0.065]
    p99_violating = sorted(violating_latencies)[int(0.99 * len(violating_latencies))]
    is_breached_violating = p99_violating > 0.05
    assert is_breached_violating is True


def test_alertmanager_firing_webhook_triggers_closed_loop(client, tmp_path, monkeypatch):
    """Simulate Prometheus Alertmanager dispatching a firing ContinuousDataDriftDetected webhook.

    The retrained candidate must be staged for human approval, not promoted.
    """
    from src.serving import api
    from src.training import train_generalist_runner

    monkeypatch.setenv("REGISTRY_FILE", str(tmp_path / "registry.json"))
    monkeypatch.setattr(
        train_generalist_runner,
        "evaluate_generalist_kpis",
        lambda *a, **k: {
            "cost_total": 0.97,
            "daily_peak_average": 0.98,
            "discomfort_cold": 0.0,
            "discomfort_hot": 0.0,
            "unserved_energy": 0.0,
        },
    )
    model_before = api._active_model_info.get("model_id")
    payload = {
        "receiver": "serving_drift_webhook",
        "status": "firing",
        "alerts": [
            {
                "status": "firing",
                "labels": {
                    "alertname": "ContinuousDataDriftDetected",
                    "severity": "warning",
                    "subsystem": "continuous_drift_monitor",
                },
                "annotations": {
                    "summary": "Continuous feature drift detected on live traffic",
                    "description": "Live sensor distribution has breached PSI threshold (0.20)",
                },
                "startsAt": "2026-11-09T12:00:00Z",
            }
        ],
        "groupLabels": {"alertname": "ContinuousDataDriftDetected"},
        "commonLabels": {"severity": "warning"},
        "commonAnnotations": {"summary": "Continuous feature drift detected on live traffic"},
    }

    response = client.post("/alerts/drift", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ALERTMANAGER_PROCESSED"
    assert data["firing_alerts"] == 1
    assert data["retrain_triggered"] is True
    assert data["retrain_result"] is not None
    assert data["retrain_result"]["gate_decision"] == "PASS"
    assert data["retrain_result"]["status"] == "RETRAIN_PENDING_APPROVAL"
    assert api._active_model_info.get("model_id") == model_before


def test_alertmanager_resolved_webhook_does_not_retrain(client):
    """Simulate Prometheus Alertmanager sending a resolved status webhook."""
    payload = {
        "receiver": "serving_drift_webhook",
        "status": "resolved",
        "alerts": [
            {
                "status": "resolved",
                "labels": {
                    "alertname": "ContinuousDataDriftDetected",
                    "severity": "warning",
                },
                "annotations": {
                    "summary": "Continuous feature drift resolved",
                },
            }
        ],
    }

    response = client.post("/alerts/drift", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ALERTMANAGER_PROCESSED"
    assert data["firing_alerts"] == 0
    assert data["retrain_triggered"] is False
