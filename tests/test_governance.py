"""
Comprehensive automated test suite for End-to-End MLOps Governance.

Verifies:
1. Unauthorized users cannot access restricted governance endpoints or models.
2. Users cannot approve actions outside their assigned permissions (and Separation of Duties).
3. A model cannot be promoted/deployed to production without required approvals, docs, risk, and KPIs.
4. Audit events are created for critical actions.
5. Existing audit events cannot be silently modified (append-only triggers + SHA-256 hash chain).
6. Model lineage can be traced from deployment back to training run.
7. Reproduction configurations can be retrieved and compared.
8. Governance policies actually block prohibited operations (fail closed).
9. Approval decisions and governance records persist across restarts.
10. Changes to roles and permissions are reflected immediately in backend authorization.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.governance import audit as gov_audit
from src.governance import db as gov_db
from src.governance import policies as gov_policies
from src.governance import rbac as gov_rbac
from src.governance import service as gov_service
from src.serving import api as serving_api
from src.serving import auth as serving_auth


@pytest.fixture
def gov_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated governance SQLite DB + Auth-enabled FastAPI TestClient."""
    db_file = tmp_path / "governance.db"
    monkeypatch.setenv("GOVERNANCE_DB_PATH", str(db_file))
    monkeypatch.setenv("AUDIT_LOG_FILE", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("ACCESS_LOG_FILE", str(tmp_path / "access.jsonl"))
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("GITHUB_CLIENT_ID", "test-client-id")
    monkeypatch.setenv("GITHUB_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("AUTH_JWT_SECRET", "super-secret-governance-test-key-12345")
    monkeypatch.setenv("AUTH_APPROVERS", "alice_approver")
    monkeypatch.setenv("AUTH_AUDITORS", "bob_auditor")
    monkeypatch.setenv("AUTH_VIEWERS", "charlie_viewer")
    gov_service.bootstrap_governance(str(db_file))
    return db_file


def _mint_jwt(login: str, role: str) -> str:
    settings = serving_auth.get_auth_settings()
    return serving_auth.encode_jwt(
        {"sub": login, "login": login, "name": login, "avatar_url": "", "role": role, "jti": f"jti_{login}"},
        settings.jwt_secret,
        ttl_seconds=3600,
    )


def test_unauthorized_access_blocked_and_rbac_enforced(gov_env: Path) -> None:
    """Tests 1 & 2: Unauthenticated and under-privileged users are blocked on backend APIs."""
    client = TestClient(serving_api.app)

    # Unauthenticated -> 401
    r_unauth = client.get("/governance/overview")
    assert r_unauth.status_code == 401

    # Viewer cannot view audit trail or approve models
    viewer_tok = _mint_jwt("charlie_viewer", "viewer")
    r_audit = client.get("/governance/audit", headers={"Authorization": f"Bearer {viewer_tok}"})
    assert r_audit.status_code == 403

    r_users = client.get("/governance/users", headers={"Authorization": f"Bearer {viewer_tok}"})
    assert r_users.status_code == 403

    # Auditor can view audit, but cannot approve or manage policies
    auditor_tok = _mint_jwt("bob_auditor", "auditor")
    r_aud_ok = client.get("/governance/audit", headers={"Authorization": f"Bearer {auditor_tok}"})
    assert r_aud_ok.status_code == 200

    r_pol_deny = client.post(
        "/governance/policies",
        headers={"Authorization": f"Bearer {auditor_tok}"},
        json={"policy_id": "POL-TEST", "name": "Test"},
    )
    assert r_pol_deny.status_code == 403


def test_policy_enforcement_blocks_production_and_allows_when_satisfied(gov_env: Path) -> None:
    """Tests 3, 6, 7, 8, 9: Policies block incomplete models, then allow after full compliance + persist."""
    client = TestClient(serving_api.app)
    approver_tok = _mint_jwt("alice_approver", "approver")
    ml_tok = _mint_jwt("dave_ml", "ml_engineer")

    # Register Dave as ml_engineer and Carol as governance_officer
    gov_rbac.upsert_user(handle="@dave_ml", display_name="Dave", role="ml_engineer")
    gov_rbac.upsert_user(handle="@carol_gov", display_name="Carol", role="governance_officer")
    gov_tok = _mint_jwt("carol_gov", "governance_officer")

    # Create a dummy artifact file
    art = gov_env.parent / "candidate_v1.zip"
    art.write_bytes(b"mock-sb3-weights-binary")

    # 1. ML Engineer registers model with passing KPIs
    r_reg = client.post(
        "/governance/models",
        headers={"Authorization": f"Bearer {ml_tok}"},
        json={
            "model_id": "sac_gov_test_v1",
            "name": "SAC Governance Test",
            "version": "1.0.0",
            "owner": "@dave_ml",
            "risk_tier": "high",
            "artifact_path": str(art),
            "random_seeds": [11, 22],
            "hyperparameters": {"lr": 0.0003, "batch_size": 256},
            "evaluation_summary": {
                "cost_total": 0.85,
                "daily_peak_average": 0.92,
                "discomfort_cold": 0.0,
                "discomfort_hot": 0.0,
                "unserved_energy": 0.0,
            },
        },
    )
    assert r_reg.status_code == 200
    gov_headers = {"Authorization": f"Bearer {gov_tok}"}
    before_risks = client.get("/governance/risks?model_id=sac_gov_test_v1", headers=gov_headers)
    assert before_risks.status_code == 200
    assert before_risks.json()["assessments"] == []

    # 2. Attempt to promote to production WITHOUT model card, risk assessment, or approval -> BLOCKED (403)
    r_block = client.post(
        "/governance/models/sac_gov_test_v1/transition",
        headers={"Authorization": f"Bearer {approver_tok}"},
        json={"target_stage": "production", "reason": "Try bypass"},
    )
    assert r_block.status_code == 403
    failures = r_block.json()["detail"]["failures"]
    failed_ids = {f["policy_id"] for f in failures}
    assert "POL-INT-HITL-02" in failed_ids
    assert "POL-ISO42001-DOC-03" in failed_ids
    assert "POL-ISO23894-RISK-04" in failed_ids

    # 3. Complete Model Card
    r_card = client.post(
        "/governance/cards/sac_gov_test_v1",
        headers={"Authorization": f"Bearer {ml_tok}"},
        json={
            "description": "Generalist SAC policy",
            "intended_use": "Simulated building battery dispatch",
            "out_of_scope_use": "Live electrical grid actuation",
            "training_data": "MultiAssetConditionedEnv",
            "evaluation_datasets": "CityLearn 2020-2023",
            "limitations": "Simulation only",
            "known_biases": "None observed",
            "ethical_considerations": "Zero occupant discomfort",
            "security_considerations": "RBAC + safety projection",
            "deployment_constraints": "SOC projection enabled",
            "owner": "@dave_ml",
        },
    )
    assert r_card.status_code == 200
    assert r_card.json()["completeness_score"] == 1.0

    # 4. Complete Risk Assessment
    r_risk = client.post(
        "/governance/risks/sac_gov_test_v1/assess",
        headers=gov_headers,
        json={
            "overall_tier": "high",
            "purpose_and_use": "Simulated energy dispatch",
            "incorrect_prediction_impact": "May leave an EV undercharged in simulation",
        },
    )
    assert r_risk.status_code == 200
    r_risks = client.get("/governance/risks?model_id=sac_gov_test_v1", headers=gov_headers)
    assert r_risks.status_code == 200
    [assessment] = r_risks.json()["assessments"]
    assert assessment["assessment_id"] == r_risk.json()["assessment_id"]
    assert assessment["assessed_by"] == "@carol_gov"
    assert assessment["incorrect_prediction_impact"] == "May leave an EV undercharged in simulation"
    r_models = client.get("/governance/models", headers=gov_headers)
    assert r_models.status_code == 200
    model = next(m for m in r_models.json()["models"] if m["model_id"] == "sac_gov_test_v1")
    assert model["risk_tier"] == "high"
    events = gov_audit.query_audit_events(model_id="sac_gov_test_v1", action="risk_assessment_submitted")
    assert len(events) == 1
    assert events[0]["resource_id"] == assessment["assessment_id"]

    # 5. Submit HITL Approval Request (as Dave)
    r_sub = client.post(
        "/governance/approvals",
        headers={"Authorization": f"Bearer {ml_tok}"},
        json={
            "model_id": "sac_gov_test_v1",
            "requested_action": "promote_to_production",
            "justification": "All KPIs and docs complete",
        },
    )
    assert r_sub.status_code == 200
    approval_id = r_sub.json()["approval_id"]

    # 6. Separation of Duties: Dave (creator/requester) CANNOT approve his own high-risk model
    gov_rbac.upsert_user(handle="@dave_ml", display_name="Dave", role="deployment_approver")
    r_sod = client.post(
        f"/governance/approvals/{approval_id}/action",
        headers={"Authorization": f"Bearer {ml_tok}"},
        json={"action": "approve", "comments": "Self-approve attempt"},
    )
    assert r_sod.status_code == 403
    assert "Separation of duties" in r_sod.json()["detail"]

    # 7. Alice (independent Approver) approves
    r_app = client.post(
        f"/governance/approvals/{approval_id}/action",
        headers={"Authorization": f"Bearer {approver_tok}"},
        json={"action": "approve", "comments": "Verified KPIs and safety card"},
    )
    assert r_app.status_code == 200
    assert r_app.json()["status"] == "approved"

    # 8. Now promotion to production SUCCEEDS
    r_prom = client.post(
        "/governance/models/sac_gov_test_v1/transition",
        headers={"Authorization": f"Bearer {approver_tok}"},
        json={"target_stage": "production", "reason": "Approved release", "approval_ref": approval_id},
    )
    assert r_prom.status_code == 200
    assert r_prom.json()["to_stage"] == "production"

    # 9. Trace lineage & reproduction config
    r_lin = client.get("/governance/lineage/sac_gov_test_v1", headers={"Authorization": f"Bearer {approver_tok}"})
    assert r_lin.status_code == 200
    repro = r_lin.json()["reproduction_config"]
    assert repro["random_seeds"] == [11, 22]
    assert repro["hyperparameters"]["lr"] == 0.0003

    # 10. Simulate server restart (new TestClient reading same persisted SQLite DB)
    client2 = TestClient(serving_api.app)
    r_hist = client2.get("/governance/models/sac_gov_test_v1/history", headers={"Authorization": f"Bearer {approver_tok}"})
    assert r_hist.status_code == 200
    assert r_hist.json()["model"]["lifecycle_stage"] == "production"
    assert r_hist.json()["approvals"][0]["status"] == "approved"


def test_audit_trail_tamper_evidence_and_append_only(gov_env: Path) -> None:
    """Tests 4 & 5: Audit events are hash-chained, append-only, and tampering is detected."""
    gov_audit.record_audit_event(
        category="model", action="test_event_1", actor="@alice", actor_role="approver", resource_id="m1"
    )
    gov_audit.record_audit_event(
        category="policy", action="test_event_2", actor="@bob", actor_role="auditor", resource_id="m1"
    )
    check = gov_audit.verify_audit_chain(str(gov_env))
    assert check["valid"] is True
    assert check["checked_events"] >= 2

    # SQLite BEFORE UPDATE / BEFORE DELETE triggers must block silent modification
    conn = sqlite3.connect(str(gov_env))
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("UPDATE audit_events SET actor = '@mallory' WHERE seq = 1")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute("DELETE FROM audit_events WHERE seq = 1")

    # Even if triggers are dropped by an attacker, cryptographic hash chain detects tampering
    conn.execute("DROP TRIGGER audit_events_no_update")
    conn.execute("UPDATE audit_events SET actor = '@mallory' WHERE seq = 1")
    conn.commit()
    conn.close()

    tampered_check = gov_audit.verify_audit_chain(str(gov_env))
    assert tampered_check["valid"] is False
    assert tampered_check["broken_at_seq"] == 1
    assert tampered_check["reason"] == "event_hash_mismatch"


def test_role_change_reflected_immediately_in_backend_auth(gov_env: Path) -> None:
    """Test 10: Updating a user's role in DB immediately updates backend authorization."""
    client = TestClient(serving_api.app)
    admin_tok = _mint_jwt("alice_approver", "platform_admin")
    charlie_tok = _mint_jwt("charlie_viewer", "viewer")

    # Initially charlie_viewer is denied on /governance/policies POST
    r1 = client.post(
        "/governance/policies",
        headers={"Authorization": f"Bearer {charlie_tok}"},
        json={"policy_id": "POL-X", "name": "Test"},
    )
    assert r1.status_code == 403

    # Platform admin promotes @charlie_viewer to governance_officer
    r_up = client.post(
        "/governance/users",
        headers={"Authorization": f"Bearer {admin_tok}"},
        json={"handle": "@charlie_viewer", "display_name": "Charlie", "role": "governance_officer"},
    )
    assert r_up.status_code == 200

    # Using the SAME existing JWT, Charlie is now authorized!
    r2 = client.post(
        "/governance/policies",
        headers={"Authorization": f"Bearer {charlie_tok}"},
        json={"policy_id": "POL-X", "name": "Charlie Policy", "change_summary": "Created after promotion"},
    )
    assert r2.status_code == 200
