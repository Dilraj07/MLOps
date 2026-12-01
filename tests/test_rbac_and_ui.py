"""
End-to-end tests for the multi-page ControlOps UI, 3-role RBAC (Viewer / Auditor / Approver),
direct-URL permission enforcement, observability telemetry, audit/access logs,
and candidate approval/rejection/rollback workflows.
"""
from __future__ import annotations

import json
import time
from typing import Dict

import pytest
from fastapi.testclient import TestClient

from src.registry.gate import PromotionGate
from src.serving import api, auth


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Isolate registry, audit logs, access logs, and activity logs to tmp_path."""
    reg = tmp_path / "registry_state.json"
    reg.write_text(
        json.dumps(
            {
                "production": {
                    "model_id": "generalist_v3_s44",
                    "model_path": "models/generalist_v3_s44.zip",
                    "kpis": {
                        "cost_total": 0.834,
                        "daily_peak_average": 1.03,
                        "discomfort_cold": 0.0,
                        "discomfort_hot": 0.0,
                        "unserved_energy": 0.0,
                    },
                    "gate_decision": "PASS",
                    "metadata": {"approved_by": "Kathan1010"},
                },
                "history": [],
                "candidates": [],
                "events": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("REGISTRY_FILE", str(reg))
    monkeypatch.setenv("AUDIT_LOG_FILE", str(tmp_path / "audit_events.jsonl"))
    monkeypatch.setenv("ACCESS_LOG_FILE", str(tmp_path / "access_events.jsonl"))
    monkeypatch.setenv("EVALUATOR_ACTIVITY_LOG", str(tmp_path / "evaluator_activity.jsonl"))
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("GITHUB_CLIENT_ID", "test_client_id")
    monkeypatch.setenv("GITHUB_CLIENT_SECRET", "test_client_secret")
    monkeypatch.setenv("AUTH_JWT_SECRET", "test-only-super-secret-jwt-signing-key-32b")
    monkeypatch.setenv("AUTH_APPROVERS", "Dilraj07")
    monkeypatch.setenv("AUTH_AUDITORS", "auditor_user")
    monkeypatch.setenv("AUTH_VIEWERS", "viewer_user")
    monkeypatch.delenv("API_KEY", raising=False)
    return {"reg": reg, "tmp_path": tmp_path}


def _jwt(login: str, role: str) -> str:
    return auth.encode_jwt(
        {
            "sub": f"id_{login}",
            "login": login,
            "name": login,
            "avatar_url": "",
            "role": role,
            "jti": f"jti_{login}_{time.time_ns()}",
        },
        secret="test-only-super-secret-jwt-signing-key-32b",
        ttl_seconds=3600,
    )


def _auth_header(token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_multipage_routes_and_assets_served(isolated_env):
    client = TestClient(api.app)
    root = client.get("/", follow_redirects=False)
    assert root.status_code == 302 and root.headers["location"] == "/app"

    for route in ("/app", "/sim", "/app/observability", "/app/use", "/app/drift"):
        resp = client.get(route)
        assert resp.status_code == 200, route
        assert "app_shell.css" in resp.text
        assert "page_overview.js" in resp.text
        assert "page_approvals.js" in resp.text

    assert client.get("/app/nonexistent").status_code == 404


def test_unauthenticated_and_unassigned_roles_blocked(isolated_env):
    client = TestClient(api.app)

    for method, path in (
        ("GET", "/observability/summary"),
        ("GET", "/audit/overview"),
        ("GET", "/audit/export"),
        ("GET", "/registry/candidates"),
        ("GET", "/registry/rollback-status"),
        ("POST", "/demo/replay"),
    ):
        resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path}"

    # Unassigned role must be rejected everywhere
    bad_jwt = _jwt("stranger", "unassigned")
    assert client.get("/auth/me", headers=_auth_header(bad_jwt)).status_code == 403
    assert client.get("/observability/summary", headers=_auth_header(bad_jwt)).status_code == 403

    # Direct URL navigation with unassigned role cookie is blocked with 403
    cookie_client = TestClient(api.app)
    cookie_client.cookies.set(auth.SESSION_COOKIE_NAME, bad_jwt)
    assert cookie_client.get("/app").status_code == 403


def test_viewer_permissions_and_direct_url_blocking(isolated_env):
    client = TestClient(api.app)
    v_jwt = _jwt("viewer_user", "viewer")

    me = client.get("/auth/me", headers=_auth_header(v_jwt))
    assert me.status_code == 200
    assert me.json()["role"] == "viewer"
    assert me.json()["permissions"]["use_model"] is True
    assert me.json()["permissions"]["view_audit"] is False
    assert me.json()["permissions"]["approve_models"] is False

    # Permitted operational routes
    assert client.get("/observability/summary", headers=_auth_header(v_jwt)).status_code == 200
    assert client.get("/demo/pipeline", headers=_auth_header(v_jwt)).status_code == 200
    assert client.post("/demo/replay", headers=_auth_header(v_jwt), json={"scenario_id": "heatwave_peak"}).status_code == 200
    assert client.post("/audit/page-view", headers=_auth_header(v_jwt), json={"page": "use"}).status_code == 200

    # Restricted governance/audit/drift-run routes must return 403
    assert client.get("/audit/overview", headers=_auth_header(v_jwt)).status_code == 403
    assert client.get("/audit/export", headers=_auth_header(v_jwt)).status_code == 403
    assert client.get("/registry/candidates", headers=_auth_header(v_jwt)).status_code == 403
    assert client.post("/demo/drift/run", headers=_auth_header(v_jwt), json={"mode": "none"}).status_code == 403
    assert client.post("/registry/approve", headers=_auth_header(v_jwt), json={"candidate_id": "x"}).status_code == 403
    assert client.post("/registry/reject", headers=_auth_header(v_jwt), json={"candidate_id": "x"}).status_code == 403
    assert client.post("/audit/page-view", headers=_auth_header(v_jwt), json={"page": "approvals"}).status_code == 403
    assert client.post("/audit/page-view", headers=_auth_header(v_jwt), json={"page": "audit"}).status_code == 403

    # Direct browser URL access with session cookie cannot bypass permissions
    cookie_client = TestClient(api.app)
    cookie_client.cookies.set(auth.SESSION_COOKIE_NAME, v_jwt)
    assert cookie_client.get("/app/use").status_code == 200
    assert cookie_client.get("/app/audit").status_code == 403
    assert cookie_client.get("/app/approvals").status_code == 403


def test_auditor_permissions_access_logs_and_export(isolated_env):
    client = TestClient(api.app)
    v_jwt = _jwt("viewer_user", "viewer")
    a_jwt = _jwt("auditor_user", "auditor")

    # Generate one allowed and one forbidden event to verify real access monitoring
    client.get("/observability/summary", headers=_auth_header(v_jwt))
    client.get("/audit/overview", headers=_auth_header(v_jwt))

    me = client.get("/auth/me", headers=_auth_header(a_jwt))
    assert me.status_code == 200
    assert me.json()["role"] == "auditor"
    assert me.json()["permissions"]["view_audit"] is True
    assert me.json()["permissions"]["approve_models"] is False

    # Auditor can read audit overview, export reports, check rollback status, and run drift lab
    ov = client.get("/audit/overview", headers=_auth_header(a_jwt))
    assert ov.status_code == 200
    body = ov.json()
    assert body["access_summary"]["total_events"] >= 2
    assert body["access_summary"]["denied_count"] >= 1
    assert any(p["id"] == "GOV-01" for p in body["policies"])

    csv_resp = client.get("/audit/export?format=csv", headers=_auth_header(a_jwt))
    assert csv_resp.status_code == 200
    assert "timestamp_iso,category,action" in csv_resp.text

    json_resp = client.get("/audit/export?format=json", headers=_auth_header(a_jwt))
    assert json_resp.status_code == 200
    assert "records" in json_resp.json()

    assert client.get("/registry/rollback-status", headers=_auth_header(a_jwt)).status_code == 200
    assert client.post("/demo/drift/run", headers=_auth_header(a_jwt), json={"mode": "none", "severity": 0.0, "seed": 1}).status_code == 200

    # Auditor cannot perform privileged approval, rejection, or rollback
    assert client.post("/registry/approve", headers=_auth_header(a_jwt), json={"candidate_id": "x"}).status_code == 403
    assert client.post("/registry/reject", headers=_auth_header(a_jwt), json={"candidate_id": "x"}).status_code == 403
    assert client.post("/registry/rollback-previous", headers=_auth_header(a_jwt), json={}).status_code == 403

    cookie_client = TestClient(api.app)
    cookie_client.cookies.set(auth.SESSION_COOKIE_NAME, a_jwt)
    assert cookie_client.get("/app/audit").status_code == 200
    assert cookie_client.get("/app/approvals").status_code == 403


def test_approver_candidate_rejection_and_observability_live_data(isolated_env, monkeypatch):
    client = TestClient(api.app)
    app_jwt = _jwt("Dilraj07", "approver")

    # Stage a passing candidate in isolated registry
    gate = PromotionGate(registry_file=str(isolated_env["reg"]))
    staged = gate.stage_candidate(
        "cand_retrain_01",
        {"cost_total": 0.88, "daily_peak_average": 0.94, "discomfort_cold": 0.0, "discomfort_hot": 0.0, "unserved_energy": 0.0},
        metadata={"reason": "drift_lab_winter"},
    )
    assert staged["staged_status"] == "PENDING_APPROVAL"

    # Approver can access /app/approvals and see the pending candidate
    cookie_client = TestClient(api.app)
    cookie_client.cookies.set(auth.SESSION_COOKIE_NAME, app_jwt)
    assert cookie_client.get("/app/approvals").status_code == 200

    cands = client.get("/registry/candidates", headers=_auth_header(app_jwt)).json()["candidates"]
    assert any(c["model_id"] == "cand_retrain_01" and c["status"] == "PENDING_APPROVAL" for c in cands)

    # Reject candidate with reason and verify persisted audit trail
    rej = client.post(
        "/registry/reject",
        headers=_auth_header(app_jwt),
        json={"candidate_id": "cand_retrain_01", "reason": "Insufficient winter peak margin"},
    )
    assert rej.status_code == 200
    assert rej.json()["status"] == "REJECTED"
    assert rej.json()["rejected_by"] == "@Dilraj07"

    cands_after = client.get("/registry/candidates", headers=_auth_header(app_jwt)).json()["candidates"]
    assert cands_after[0]["status"] == "REJECTED"
    assert cands_after[0]["rejection_reason"] == "Insufficient winter peak margin"

    events = client.get("/registry/events", headers=_auth_header(app_jwt)).json()["events"]
    assert events[0]["event"] == "reject" and events[0]["by"] == "@Dilraj07"

    # Run a real /predict and verify /observability/summary reflects the real execution
    with TestClient(api.app) as live_client:
        pred = live_client.post(
            "/predict",
            headers=_auth_header(app_jwt),
            json={
                "asset_descriptor": [10.0, 5.0, 0.92, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0],
                "observation": [0.5] * 42,
                "asset_family": "battery_storage",
                "soc": 0.5,
            },
        )
        assert pred.status_code == 200
        obs = live_client.get("/observability/summary", headers=_auth_header(app_jwt))
        assert obs.status_code == 200
        obs_json = obs.json()
        assert obs_json["metrics"]["total_inferences"] >= 1
        assert len(obs_json["recent_executions"]) >= 1

