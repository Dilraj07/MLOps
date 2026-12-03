"""Tests for IBM AI Fairness 360 (AIF360) data bias audit and Reweighing debiasing."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.governance.audit import query_audit_events, verify_audit_chain
from src.governance.fairness import run_aif360_bias_audit
from src.serving.api import app


def test_aif360_reweighing_removes_synthetic_bias():
    """Verify AIF360 Reweighing drives Statistical Parity Difference to ~0 and DI to ~1."""
    biased_rows = (
        [{"is_privileged_asset": 1.0, "cost_ratio": 0.80, "favorable_outcome": 1.0}] * 18
        + [{"is_privileged_asset": 1.0, "cost_ratio": 1.05, "favorable_outcome": 0.0}] * 2
        + [{"is_privileged_asset": 0.0, "cost_ratio": 0.85, "favorable_outcome": 1.0}] * 4
        + [{"is_privileged_asset": 0.0, "cost_ratio": 1.10, "favorable_outcome": 0.0}] * 16
    )
    report = run_aif360_bias_audit(custom_rows=biased_rows)

    assert report["sample_count"] == 40
    assert abs(report["before"]["statistical_parity_difference"]) > 0.5
    assert abs(report["after"]["statistical_parity_difference"]) < 1e-3
    assert abs(report["after"]["disparate_impact"] - 1.0) < 1e-3
    assert report["bias_removed"] is True
    assert len(report["group_weights"]) == 4


def test_aif360_project_eval_and_endpoint():
    """Verify project-data AIF360 audit and /governance/fairness HTTP endpoint."""
    report = run_aif360_bias_audit()
    assert report["sample_count"] > 0
    assert "before" in report and "after" in report

    client = TestClient(app)
    resp = client.get("/governance/fairness")
    assert resp.status_code == 200
    body = resp.json()
    assert body["algorithm"].startswith("Reweighing")
    assert abs(body["after"]["statistical_parity_difference"]) < 1e-3


def test_reweighing_button_records_a_verified_audit_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The button returns weighted results and saves an event in the audit chain."""
    monkeypatch.setenv("GOVERNANCE_DB_PATH", str(tmp_path / "governance.db"))
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    client = TestClient(app)
    resp = client.post("/governance/fairness/debias", json={})

    assert resp.status_code == 200
    report = resp.json()
    assert report["sample_count"] > 0
    assert "after" in report
    [event] = query_audit_events(action="aif360_reweighing_audit")
    assert event["outcome"] == "success"
    details = event["details"]
    assert details["sample_count"] == report["sample_count"]
    assert details["library"] == report["library"]
    assert details["spd_after"] == report["after"]["statistical_parity_difference"]
    assert verify_audit_chain()["valid"] is True
