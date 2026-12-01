"""
Core Governance Service orchestrating Model Lifecycle, HITL Approvals, RACI Matrix,
Risk Register, Model Cards, Incidents, and Dashboard Overview metrics.
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional

from src.governance.audit import query_audit_events, record_audit_event
from src.governance.db import get_connection, run_migrations
from src.governance.lineage import capture_training_run, get_model_lineage, sha256_file
from src.governance.policies import (
    evaluate_policies_for_action,
    list_policies,
    list_policy_evaluations,
    seed_default_policies,
)
from src.governance.rbac import check_separation_of_duties

RACI_STAGES: List[str] = [
    "dataset_acquisition",
    "data_validation",
    "feature_engineering",
    "model_development",
    "training",
    "model_evaluation",
    "bias_fairness_assessment",
    "security_assessment",
    "documentation",
    "governance_review",
    "model_approval",
    "deployment",
    "monitoring",
    "incident_management",
    "model_retirement",
]

MANDATORY_CARD_FIELDS: List[str] = [
    "description",
    "intended_use",
    "out_of_scope_use",
    "training_data",
    "evaluation_datasets",
    "limitations",
    "known_biases",
    "ethical_considerations",
    "security_considerations",
    "deployment_constraints",
    "owner",
]

VALID_LIFECYCLE_STAGES = {
    "development",
    "training",
    "evaluation",
    "approval_pending",
    "staging",
    "production",
    "monitoring",
    "retired",
}


def compute_card_completeness(card: Dict[str, Any]) -> tuple[float, List[str]]:
    """Compute completeness score (0.0..1.0) and list of missing mandatory fields."""
    missing = [f for f in MANDATORY_CARD_FIELDS if not str(card.get(f, "")).strip()]
    score = round((len(MANDATORY_CARD_FIELDS) - len(missing)) / len(MANDATORY_CARD_FIELDS), 3)
    return score, missing


REAL_TEAM_MEMBERS: List[Dict[str, str]] = [
    {
        "handle": "@Dilraj07",
        "display_name": "Dilraj Singh",
        "role": "platform_admin",
        "team": "Core Governance & Security",
        "governance_contribution": "Auth/RBAC, Audit Store, ControlOps UI, Governance Architecture & Hash-Chained Audit Trail",
    },
    {
        "handle": "@Kathan1010",
        "display_name": "Gajera Kathan",
        "role": "deployment_approver",
        "team": "Registry & Release",
        "governance_contribution": "Model Registry, PromotionGate, Production Switch/Rollback, Drift Lab & CI/CD Delivery",
    },
    {
        "handle": "@dwan-ith",
        "display_name": "Dwanith",
        "role": "ml_platform_engineer",
        "team": "Serving & Infrastructure",
        "governance_contribution": "Serving API Alignment, Shadow Mode Policy, Runtime Metadata & Container Auth/Permissions",
    },
    {
        "handle": "@gunasagar",
        "display_name": "Gunasagar",
        "role": "governance_officer",
        "team": "Compliance & Risk",
        "governance_contribution": "Governance Policy Oversight, Risk Assessment, Model Card Documentation & Audit Review",
    },
]

REAL_RACI_MAP: Dict[str, tuple[str, str, str, str]] = {
    "dataset_acquisition": ("Dilraj Singh", "Gajera Kathan", "Dwanith", "Gunasagar"),
    "data_validation": ("Gajera Kathan", "Dilraj Singh", "Gunasagar", "Dwanith"),
    "feature_engineering": ("Dilraj Singh", "Dilraj Singh", "Gajera Kathan", "Gunasagar, Dwanith"),
    "model_development": ("Dilraj Singh, Gajera Kathan", "Dilraj Singh", "Dwanith", "Gunasagar"),
    "training": ("Dilraj Singh, Gajera Kathan", "Dilraj Singh", "Dwanith", "Gunasagar"),
    "model_evaluation": ("Gajera Kathan", "Dilraj Singh", "Gunasagar", "Dwanith"),
    "bias_fairness_assessment": ("Gunasagar", "Dilraj Singh", "Gajera Kathan", "Dwanith"),
    "security_assessment": ("Dilraj Singh", "Dwanith", "Gunasagar", "Gajera Kathan"),
    "documentation": ("Gunasagar", "Dilraj Singh", "Gajera Kathan, Dwanith", "Dilraj Singh"),
    "governance_review": ("Gunasagar", "Dilraj Singh", "Gajera Kathan", "Dwanith"),
    "model_approval": ("Gajera Kathan", "Gajera Kathan", "Dilraj Singh, Gunasagar", "Dwanith"),
    "deployment": ("Dwanith", "Gajera Kathan", "Dilraj Singh", "Gunasagar"),
    "monitoring": ("Gajera Kathan, Dwanith", "Dwanith", "Dilraj Singh", "Gunasagar"),
    "incident_management": ("Dwanith, Dilraj Singh", "Dilraj Singh", "Gajera Kathan, Gunasagar", "Gunasagar"),
    "model_retirement": ("Gajera Kathan", "Dilraj Singh", "Gunasagar, Dwanith", "Dwanith"),
}


def bootstrap_governance(db_path: Optional[str] = None) -> None:
    """Initialize DB schema, seed authoritative policies, real team RACI, and sync repo models."""
    run_migrations(db_path)
    seed_default_policies(db_path)
    now = time.time()

    with get_connection(db_path) as conn:
        for member in REAL_TEAM_MEMBERS:
            exists = conn.execute(
                "SELECT 1 FROM users WHERE lower(handle) = lower(?)", (member["handle"],)
            ).fetchone()
            if not exists:
                conn.execute(
                    """
                    INSERT INTO users (user_id, handle, display_name, role, team, active, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        f"usr_{uuid.uuid4().hex[:12]}",
                        member["handle"],
                        member["display_name"],
                        member["role"],
                        member["team"],
                        now,
                        now,
                    ),
                )

        generic_placeholders = {"ML Engineer", "Governance Officer", "Model Owner", "Deployment Approver"}
        for stage in RACI_STAGES:
            r, a, c, i = REAL_RACI_MAP[stage]
            row = conn.execute(
                "SELECT assignment_id, responsible, accountable FROM raci_assignments WHERE model_id = '*' AND stage = ?",
                (stage,),
            ).fetchone()
            if not row:
                conn.execute(
                    """
                    INSERT INTO raci_assignments (
                        assignment_id, model_id, stage, responsible, accountable, consulted, informed, updated_by, updated_at
                    ) VALUES (?, '*', ?, ?, ?, ?, ?, 'system', ?)
                    """,
                    (f"raci_{uuid.uuid4().hex[:10]}", stage, r, a, c, i, now),
                )
            elif str(row["responsible"]) in generic_placeholders or str(row["accountable"]) in generic_placeholders:
                conn.execute(
                    """
                    UPDATE raci_assignments
                    SET responsible = ?, accountable = ?, consulted = ?, informed = ?, updated_by = 'system', updated_at = ?
                    WHERE assignment_id = ?
                    """,
                    (r, a, c, i, now, row["assignment_id"]),
                )

    _sync_existing_repo_models(db_path)


def _sync_existing_repo_models(db_path: Optional[str] = None) -> None:
    """Idempotently import existing evaluated models and registry_state.json into SQLite."""
    reg_file = os.getenv("REGISTRY_FILE", "models/registry_state.json")
    prod_id: Optional[str] = None
    reg_data: Dict[str, Any] = {}
    if os.path.exists(reg_file):
        try:
            with open(reg_file, "r", encoding="utf-8") as fh:
                reg_data = json.load(fh)
            prod_id = (reg_data.get("production") or {}).get("model_id")
        except Exception:
            reg_data = {}

    eval_paths = sorted(glob.glob(os.path.join("models", "generalist_*_s*_eval.json")))
    for ep in eval_paths:
        m = re.search(r"(generalist_(\w+?)_s(\d+))_eval\.json$", os.path.basename(ep))
        if not m:
            continue
        mid, tag, seed_str = m.group(1), m.group(2), m.group(3)
        try:
            with open(ep, "r", encoding="utf-8") as fh:
                ev = json.load(fh)
        except Exception:
            continue

        with get_connection(db_path) as conn:
            exists = conn.execute("SELECT 1 FROM models WHERE model_id = ?", (mid,)).fetchone()
        if exists:
            continue

        is_prod = mid == prod_id
        stage = "production" if is_prod else "evaluation"
        dep_status = "deployed" if is_prod else "not_deployed"
        model_path = ev.get("model_path") or f"models/{mid}.zip"
        kpis = ev.get("kpis", {})
        register_model(
            model_id=mid,
            name=f"Generalist SAC ({tag})",
            version=f"{tag}.s{seed_str}",
            owner="@Dilraj07",
            team="Energy ML Team",
            creator="@Dilraj07",
            architecture="SAC (MlpPolicy, 51-dim conditioned)",
            framework="Stable-Baselines3 2.0.0 / PyTorch",
            lifecycle_stage=stage,
            deployment_status=dep_status,
            risk_tier="medium",
            artifact_path=model_path if os.path.exists(model_path) else "",
            evaluation_summary=kpis,
            training_config={"seed": ev.get("seed"), "steps": ev.get("steps"), "sac": ev.get("sac", {})},
            hyperparameters=ev.get("sac", {}),
            random_seeds=[int(ev["seed"])] if ev.get("seed") is not None else [],
            db_path=db_path,
            skip_audit=True,
        )

    # Also ensure production model from registry_state.json exists if not matched above
    if prod_id:
        with get_connection(db_path) as conn:
            exists = conn.execute("SELECT 1 FROM models WHERE model_id = ?", (prod_id,)).fetchone()
        if not exists:
            prod = reg_data.get("production") or {}
            register_model(
                model_id=prod_id,
                name=prod_id,
                version=str(prod.get("schema_version", "1.0.0")),
                owner=str((prod.get("metadata") or {}).get("approved_by", "@Dilraj07")),
                team="Energy ML Team",
                creator="@Dilraj07",
                lifecycle_stage="production",
                deployment_status="deployed",
                risk_tier="medium",
                artifact_path=str(prod.get("model_path") or ""),
                evaluation_summary=prod.get("kpis", {}),
                training_config=prod.get("metadata", {}),
                db_path=db_path,
                skip_audit=True,
            )


def register_model(
    *,
    model_id: str,
    name: str,
    version: str = "1.0.0",
    owner: str,
    team: str = "Energy ML Team",
    creator: str,
    architecture: str = "SAC",
    framework: str = "Stable-Baselines3 2.0.0 / PyTorch",
    source_repo: str = "Dilraj07/MLPOS",
    commit_hash: str = "",
    parent_model_id: Optional[str] = None,
    lifecycle_stage: str = "development",
    deployment_status: str = "not_deployed",
    risk_tier: str = "medium",
    artifact_path: str = "",
    evaluation_summary: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
    hyperparameters: Optional[Dict[str, Any]] = None,
    random_seeds: Optional[List[int]] = None,
    dataset_ref: str = "MultiAssetConditionedEnv (configs/descriptors/*.yaml)",
    db_path: Optional[str] = None,
    skip_audit: bool = False,
) -> Dict[str, Any]:
    """Register a new model identity, initial version, lifecycle entry, and optional lineage."""
    run_migrations(db_path)
    now = time.time()
    art_sha = sha256_file(artifact_path)
    ver_id = f"ver_{uuid.uuid4().hex[:12]}"

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO models (
                model_id, name, version, owner, team, creator, lifecycle_stage,
                deployment_status, risk_tier, architecture, framework, source_repo,
                commit_hash, parent_model_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_id, name, version, owner, team, creator, lifecycle_stage,
                deployment_status, risk_tier, architecture, framework, source_repo,
                commit_hash, parent_model_id, now, now,
            ),
        )
        conn.execute(
            """
            INSERT INTO model_versions (
                version_id, model_id, version, artifact_path, artifact_sha256,
                lifecycle_stage, deployment_status, evaluation_summary_json,
                training_config_json, created_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ver_id, model_id, version, artifact_path, art_sha,
                lifecycle_stage, deployment_status,
                json.dumps(evaluation_summary or {}, sort_keys=True),
                json.dumps(training_config or {}, sort_keys=True),
                creator, now,
            ),
        )
        conn.execute(
            """
            INSERT INTO lifecycle_transitions (
                transition_id, model_id, from_stage, to_stage, actor, actor_role,
                reason, policy_check_passed, created_at
            ) VALUES (?, ?, 'none', ?, ?, 'ml_engineer', 'Initial model registration', 1, ?)
            """,
            (f"tr_{uuid.uuid4().hex[:12]}", model_id, lifecycle_stage, creator, now),
        )

    if artifact_path or hyperparameters or random_seeds:
        capture_training_run(
            model_id=model_id,
            dataset_ref=dataset_ref,
            hyperparameters=hyperparameters or training_config or {},
            random_seeds=random_seeds or [],
            metrics=evaluation_summary or {},
            artifact_path=artifact_path,
            started_by=creator,
            db_path=db_path,
        )

    if not skip_audit:
        record_audit_event(
            category="model",
            action="model_registered",
            actor=creator,
            actor_role="ml_engineer",
            resource_type="model",
            resource_id=model_id,
            model_id=model_id,
            resulting_state=lifecycle_stage,
            reason=f"Registered {name} v{version}",
            details={"version": version, "risk_tier": risk_tier, "artifact_sha256": art_sha[:16] if art_sha else ""},
            db_path=db_path,
        )
    return {"model_id": model_id, "version_id": ver_id, "lifecycle_stage": lifecycle_stage, "artifact_sha256": art_sha}


def list_models(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return all registered models enriched with card completeness and latest KPIs."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM models ORDER BY updated_at DESC").fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            ver = conn.execute(
                "SELECT * FROM model_versions WHERE model_id = ? ORDER BY created_at DESC LIMIT 1",
                (d["model_id"],),
            ).fetchone()
            card = conn.execute(
                "SELECT completeness_score, approval_status FROM model_cards WHERE model_id = ?",
                (d["model_id"],),
            ).fetchone()
            d["latest_kpis"] = json.loads(ver["evaluation_summary_json"]) if ver else {}
            d["artifact_sha256"] = ver["artifact_sha256"] if ver else ""
            d["card_completeness"] = float(card["completeness_score"]) if card else 0.0
            out.append(d)
    return out


def get_model_history(model_id: str, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Reconstruct complete lifecycle history, lineage, approvals, risks, card, and audit trail for a model."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        model_row = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
        if not model_row:
            raise KeyError(f"Model '{model_id}' not found")
        versions = [dict(r) for r in conn.execute(
            "SELECT * FROM model_versions WHERE model_id = ? ORDER BY created_at DESC", (model_id,)
        ).fetchall()]
        transitions = [dict(r) for r in conn.execute(
            "SELECT * FROM lifecycle_transitions WHERE model_id = ? ORDER BY created_at DESC", (model_id,)
        ).fetchall()]
        approvals = [dict(r) for r in conn.execute(
            "SELECT * FROM approval_requests WHERE model_id = ? ORDER BY submitted_at DESC", (model_id,)
        ).fetchall()]
        risks = [dict(r) for r in conn.execute(
            "SELECT * FROM risk_register WHERE model_id = ? ORDER BY updated_at DESC", (model_id,)
        ).fetchall()]
        assessments = [dict(r) for r in conn.execute(
            "SELECT * FROM risk_assessments WHERE model_id = ? ORDER BY assessed_at DESC", (model_id,)
        ).fetchall()]
        card_row = conn.execute("SELECT * FROM model_cards WHERE model_id = ?", (model_id,)).fetchone()
        incidents = [dict(r) for r in conn.execute(
            "SELECT * FROM governance_incidents WHERE model_id = ? ORDER BY created_at DESC", (model_id,)
        ).fetchall()]
        raci = [dict(r) for r in conn.execute(
            "SELECT * FROM raci_assignments WHERE model_id = ? OR model_id = '*' ORDER BY stage ASC", (model_id,)
        ).fetchall()]

    for v in versions:
        v["evaluation_summary"] = json.loads(v.pop("evaluation_summary_json", "{}"))
        v["training_config"] = json.loads(v.pop("training_config_json", "{}"))

    return {
        "model": dict(model_row),
        "versions": versions,
        "lifecycle_transitions": transitions,
        "lineage": get_model_lineage(model_id, db_path),
        "approvals": approvals,
        "risk_assessments": assessments,
        "risk_register": risks,
        "model_card": dict(card_row) if card_row else None,
        "policy_evaluations": list_policy_evaluations(model_id=model_id, limit=50, db_path=db_path),
        "incidents": incidents,
        "raci": raci,
        "audit_events": query_audit_events(model_id=model_id, limit=100, db_path=db_path),
    }


def transition_model_stage(
    *,
    model_id: str,
    target_stage: str,
    actor: str,
    actor_role: str,
    reason: str = "",
    approval_ref: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Enforce governance policies and transition a model to ``target_stage``.
    Fails closed if any mandatory policy evaluation fails.
    """
    if target_stage not in VALID_LIFECYCLE_STAGES:
        raise ValueError(f"Invalid lifecycle stage '{target_stage}'")
    run_migrations(db_path)

    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
        if not row:
            raise KeyError(f"Model '{model_id}' not found")
        from_stage = str(row["lifecycle_stage"])

    policy_result = evaluate_policies_for_action(
        model_id=model_id,
        target_stage=target_stage,
        evaluator=f"engine:{actor}",
        db_path=db_path,
    )
    if not policy_result["allowed"]:
        record_audit_event(
            category="policy",
            action="lifecycle_transition_blocked",
            actor=actor,
            actor_role=actor_role,
            resource_type="model",
            resource_id=model_id,
            model_id=model_id,
            previous_state=from_stage,
            resulting_state=from_stage,
            reason=reason or "Policy gate failed",
            outcome="blocked",
            details={"target_stage": target_stage, "failures": policy_result["failures"]},
            db_path=db_path,
        )
        return {
            "allowed": False,
            "model_id": model_id,
            "from_stage": from_stage,
            "target_stage": target_stage,
            "failures": policy_result["failures"],
        }

    now = time.time()
    dep_status = "deployed" if target_stage == "production" else ("retired" if target_stage == "retired" else "staged" if target_stage == "staging" else "not_deployed")
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE models SET lifecycle_stage = ?, deployment_status = ?, updated_at = ? WHERE model_id = ?",
            (target_stage, dep_status, now, model_id),
        )
        conn.execute(
            """
            INSERT INTO lifecycle_transitions (
                transition_id, model_id, from_stage, to_stage, actor, actor_role,
                reason, approval_ref, policy_check_passed, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (f"tr_{uuid.uuid4().hex[:12]}", model_id, from_stage, target_stage, actor, actor_role, reason, approval_ref, now),
        )

    record_audit_event(
        category="lifecycle",
        action="lifecycle_transition",
        actor=actor,
        actor_role=actor_role,
        resource_type="model",
        resource_id=model_id,
        model_id=model_id,
        previous_state=from_stage,
        resulting_state=target_stage,
        reason=reason,
        approval_ref=approval_ref,
        outcome="success",
        db_path=db_path,
    )
    return {
        "allowed": True,
        "model_id": model_id,
        "from_stage": from_stage,
        "to_stage": target_stage,
        "deployment_status": dep_status,
        "evaluations": policy_result["evaluations"],
    }


def retire_model(
    *,
    model_id: str,
    actor: str,
    actor_role: str,
    reason: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Retire/deprecate a model with permanent retirement record."""
    now = time.time()
    res = transition_model_stage(
        model_id=model_id,
        target_stage="retired",
        actor=actor,
        actor_role=actor_role,
        reason=reason,
        db_path=db_path,
    )
    if res.get("allowed"):
        with get_connection(db_path) as conn:
            conn.execute(
                "UPDATE models SET retired_at = ?, retirement_reason = ? WHERE model_id = ?",
                (now, reason, model_id),
            )
    return res


# ── Human-in-the-Loop Approval Workflows ────────────────────────────────────────

def submit_approval_request(
    *,
    model_id: str,
    requested_action: str,
    requester: str,
    requester_role: str,
    justification: str,
    required_approver_role: str = "deployment_approver",
    assigned_approver: Optional[str] = None,
    ttl_seconds: int = 7 * 86400,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Submit a formal HITL approval request with evaluation & policy context."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        model = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
        if not model:
            raise KeyError(f"Model '{model_id}' not found")
        ver = conn.execute(
            "SELECT * FROM model_versions WHERE model_id = ? ORDER BY created_at DESC LIMIT 1",
            (model_id,),
        ).fetchone()
        risk = conn.execute(
            "SELECT overall_tier FROM risk_assessments WHERE model_id = ? ORDER BY assessed_at DESC LIMIT 1",
            (model_id,),
        ).fetchone()

    now = time.time()
    approval_id = f"apr_{uuid.uuid4().hex[:12]}"
    eval_ev = ver["evaluation_summary_json"] if ver else "{}"
    risk_sum = json.dumps({"risk_tier": risk["overall_tier"] if risk else model["risk_tier"]})

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO approval_requests (
                approval_id, model_id, model_version, requested_action, requester, requester_role,
                justification, evaluation_evidence_json, risk_summary_json, policy_checks_json,
                required_approver_role, assigned_approver, status, submitted_at, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, 'pending', ?, ?)
            """,
            (
                approval_id, model_id, str(model["version"]), requested_action,
                requester, requester_role, justification, eval_ev, risk_sum,
                required_approver_role, assigned_approver, now, now + ttl_seconds,
            ),
        )
        conn.execute(
            """
            INSERT INTO approval_actions (action_id, approval_id, actor, actor_role, action, comments, created_at)
            VALUES (?, ?, ?, ?, 'submitted', ?, ?)
            """,
            (f"act_{uuid.uuid4().hex[:12]}", approval_id, requester, requester_role, justification, now),
        )

    record_audit_event(
        category="approval",
        action="approval_requested",
        actor=requester,
        actor_role=requester_role,
        resource_type="approval_request",
        resource_id=approval_id,
        model_id=model_id,
        resulting_state="pending",
        reason=justification,
        approval_ref=approval_id,
        db_path=db_path,
    )
    return {"approval_id": approval_id, "model_id": model_id, "status": "pending", "submitted_at": now}


def act_on_approval_request(
    *,
    approval_id: str,
    action: str,
    actor: str,
    actor_role: str,
    comments: str = "",
    escalate_to: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Perform an authenticated HITL decision: approve, reject, request_changes, escalate, withdraw, expire."""
    valid_actions = {"approve", "reject", "request_changes", "escalate", "withdraw", "expire"}
    if action not in valid_actions:
        raise ValueError(f"Invalid approval action '{action}'. Must be one of {sorted(valid_actions)}")
    run_migrations(db_path)

    with get_connection(db_path) as conn:
        req = conn.execute("SELECT * FROM approval_requests WHERE approval_id = ?", (approval_id,)).fetchone()
        if not req:
            raise KeyError(f"Approval request '{approval_id}' not found")
        model = conn.execute("SELECT * FROM models WHERE model_id = ?", (req["model_id"],)).fetchone()

    prev_status = str(req["status"])
    if prev_status in {"approved", "rejected", "withdrawn", "expired"} and action != "expire":
        raise ValueError(f"Approval request '{approval_id}' is already finalized as '{prev_status}'.")

    if action == "approve":
        sod_err = check_separation_of_duties(
            actor=actor,
            model_creator=str(model["creator"]) if model else None,
            requester=str(req["requester"]),
            risk_tier=str(model["risk_tier"]) if model else "medium",
        )
        if sod_err:
            record_audit_event(
                category="approval",
                action="approval_sod_blocked",
                actor=actor,
                actor_role=actor_role,
                resource_type="approval_request",
                resource_id=approval_id,
                model_id=str(req["model_id"]),
                outcome="forbidden",
                reason=sod_err,
                db_path=db_path,
            )
            raise PermissionError(sod_err)

    status_map = {
        "approve": "approved",
        "reject": "rejected",
        "request_changes": "changes_requested",
        "escalate": "escalated",
        "withdraw": "withdrawn",
        "expire": "expired",
    }
    new_status = status_map[action]
    now = time.time()

    with get_connection(db_path) as conn:
        if action == "escalate" and escalate_to:
            conn.execute(
                "UPDATE approval_requests SET status = ?, assigned_approver = ?, decision_comments = ? WHERE approval_id = ?",
                (new_status, escalate_to, comments, approval_id),
            )
        else:
            conn.execute(
                """
                UPDATE approval_requests
                SET status = ?, decision_by = ?, decision_role = ?, decision_comments = ?, decided_at = ?
                WHERE approval_id = ?
                """,
                (new_status, actor, actor_role, comments, now, approval_id),
            )
        conn.execute(
            """
            INSERT INTO approval_actions (action_id, approval_id, actor, actor_role, action, comments, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (f"act_{uuid.uuid4().hex[:12]}", approval_id, actor, actor_role, action, comments, now),
        )

    record_audit_event(
        category="approval",
        action=f"approval_{action}",
        actor=actor,
        actor_role=actor_role,
        resource_type="approval_request",
        resource_id=approval_id,
        model_id=str(req["model_id"]),
        previous_state=prev_status,
        resulting_state=new_status,
        reason=comments,
        approval_ref=approval_id,
        db_path=db_path,
    )
    return {"approval_id": approval_id, "model_id": str(req["model_id"]), "status": new_status, "decided_by": actor}


def list_approval_requests(status: Optional[str] = None, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """List approval requests, automatically marking expired pending requests."""
    run_migrations(db_path)
    now = time.time()
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE approval_requests SET status = 'expired' WHERE status = 'pending' AND expires_at IS NOT NULL AND expires_at < ?",
            (now,),
        )
        if status and status != "all":
            rows = conn.execute(
                "SELECT * FROM approval_requests WHERE status = ? ORDER BY submitted_at DESC", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM approval_requests ORDER BY submitted_at DESC").fetchall()
    return [dict(r) for r in rows]


# ── RACI Matrix ─────────────────────────────────────────────────────────────────

def list_raci(model_id: Optional[str] = None, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Return RACI assignments plus missing/overdue accountability diagnostics."""
    run_migrations(db_path)
    now = time.time()
    with get_connection(db_path) as conn:
        if model_id:
            rows = conn.execute(
                "SELECT * FROM raci_assignments WHERE model_id = ? ORDER BY stage ASC", (model_id,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM raci_assignments ORDER BY model_id ASC, stage ASC").fetchall()
    items = [dict(r) for r in rows]
    missing_accountable = [r for r in items if not str(r.get("accountable", "")).strip() or not str(r.get("responsible", "")).strip()]
    overdue = [r for r in items if r.get("due_at") and not r.get("completed_at") and float(r["due_at"]) < now]
    return {
        "assignments": items,
        "stages": RACI_STAGES,
        "team_members": REAL_TEAM_MEMBERS,
        "missing_accountability_count": len(missing_accountable),
        "overdue_count": len(overdue),
    }


def upsert_raci_assignment(
    *,
    model_id: str,
    stage: str,
    responsible: str,
    accountable: str,
    consulted: str = "",
    informed: str = "",
    due_at: Optional[float] = None,
    completed: bool = False,
    actor: str,
    actor_role: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or update a RACI assignment for a model & lifecycle stage."""
    if stage not in RACI_STAGES:
        raise ValueError(f"Unknown RACI stage '{stage}'")
    run_migrations(db_path)
    now = time.time()
    comp_at = now if completed else None
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT assignment_id FROM raci_assignments WHERE model_id = ? AND stage = ?",
            (model_id, stage),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE raci_assignments
                SET responsible = ?, accountable = ?, consulted = ?, informed = ?,
                    due_at = ?, completed_at = ?, updated_by = ?, updated_at = ?
                WHERE assignment_id = ?
                """,
                (responsible, accountable, consulted, informed, due_at, comp_at, actor, now, existing["assignment_id"]),
            )
            aid = str(existing["assignment_id"])
        else:
            aid = f"raci_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO raci_assignments (
                    assignment_id, model_id, stage, responsible, accountable, consulted, informed,
                    due_at, completed_at, updated_by, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, model_id, stage, responsible, accountable, consulted, informed, due_at, comp_at, actor, now),
            )
    record_audit_event(
        category="raci",
        action="raci_updated",
        actor=actor,
        actor_role=actor_role,
        resource_type="raci",
        resource_id=f"{model_id}:{stage}",
        model_id=None if model_id == "*" else model_id,
        resulting_state=f"R={responsible}, A={accountable}",
        db_path=db_path,
    )
    return {"assignment_id": aid, "model_id": model_id, "stage": stage}


# ── Model Risk Management ───────────────────────────────────────────────────────

def submit_risk_assessment(
    *,
    model_id: str,
    overall_tier: str,
    fields: Dict[str, str],
    actor: str,
    actor_role: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Record a formal model risk assessment and update the model's risk_tier."""
    if overall_tier not in {"low", "medium", "high", "critical"}:
        raise ValueError("overall_tier must be low, medium, high, or critical")
    run_migrations(db_path)
    aid = f"rass_{uuid.uuid4().hex[:12]}"
    now = time.time()
    with get_connection(db_path) as conn:
        if not conn.execute("SELECT 1 FROM models WHERE model_id = ?", (model_id,)).fetchone():
            raise KeyError(f"Model '{model_id}' not found")
        conn.execute(
            """
            INSERT INTO risk_assessments (
                assessment_id, model_id, overall_tier, purpose_and_use, incorrect_prediction_impact,
                data_sensitivity, privacy_risk, fairness_bias_notes, explainability_notes,
                security_vulnerabilities, robustness_notes, data_quality_notes,
                operational_risks, regulatory_applicability, assessed_by, assessed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                aid, model_id, overall_tier,
                fields.get("purpose_and_use", ""),
                fields.get("incorrect_prediction_impact", ""),
                fields.get("data_sensitivity", "internal"),
                fields.get("privacy_risk", ""),
                fields.get("fairness_bias_notes", ""),
                fields.get("explainability_notes", ""),
                fields.get("security_vulnerabilities", ""),
                fields.get("robustness_notes", ""),
                fields.get("data_quality_notes", ""),
                fields.get("operational_risks", ""),
                fields.get("regulatory_applicability", ""),
                actor, now,
            ),
        )
        conn.execute("UPDATE models SET risk_tier = ?, updated_at = ? WHERE model_id = ?", (overall_tier, now, model_id))

    record_audit_event(
        category="risk",
        action="risk_assessment_submitted",
        actor=actor,
        actor_role=actor_role,
        resource_type="risk_assessment",
        resource_id=aid,
        model_id=model_id,
        resulting_state=overall_tier,
        db_path=db_path,
    )
    return {"assessment_id": aid, "model_id": model_id, "overall_tier": overall_tier}


def add_risk_item(
    *,
    model_id: str,
    description: str,
    severity: str,
    likelihood: str,
    impact: str,
    risk_owner: str,
    mitigation: str = "",
    evidence: str = "",
    actor: str,
    actor_role: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Add an entry to the persistent model risk register."""
    run_migrations(db_path)
    rid = f"risk_{uuid.uuid4().hex[:12]}"
    now = time.time()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO risk_register (
                risk_id, model_id, description, severity, likelihood, impact,
                risk_owner, mitigation, evidence, status, review_history_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', '[]', ?, ?)
            """,
            (rid, model_id, description, severity.lower(), likelihood.lower(), impact, risk_owner, mitigation, evidence, now, now),
        )
    record_audit_event(
        category="risk",
        action="risk_registered",
        actor=actor,
        actor_role=actor_role,
        resource_type="risk",
        resource_id=rid,
        model_id=model_id,
        resulting_state=f"open:{severity}",
        reason=description,
        db_path=db_path,
    )
    return {"risk_id": rid, "model_id": model_id, "severity": severity.lower(), "status": "open"}


def update_risk_item(
    *,
    risk_id: str,
    status: str,
    mitigation: Optional[str] = None,
    evidence: Optional[str] = None,
    actor: str,
    actor_role: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Update a risk register item's status/mitigation and append to review history."""
    run_migrations(db_path)
    now = time.time()
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM risk_register WHERE risk_id = ?", (risk_id,)).fetchone()
        if not row:
            raise KeyError(f"Risk '{risk_id}' not found")
        hist = json.loads(row["review_history_json"] or "[]")
        hist.append({"by": actor, "status": status, "at": now, "evidence": evidence or ""})
        conn.execute(
            """
            UPDATE risk_register SET status = ?, mitigation = COALESCE(?, mitigation),
                evidence = COALESCE(?, evidence), review_history_json = ?, updated_at = ?
            WHERE risk_id = ?
            """,
            (status, mitigation, evidence, json.dumps(hist), now, risk_id),
        )
    record_audit_event(
        category="risk",
        action="risk_updated",
        actor=actor,
        actor_role=actor_role,
        resource_type="risk",
        resource_id=risk_id,
        model_id=str(row["model_id"]),
        previous_state=str(row["status"]),
        resulting_state=status,
        db_path=db_path,
    )
    return {"risk_id": risk_id, "status": status}


def list_risks(model_id: Optional[str] = None, db_path: Optional[str] = None) -> Dict[str, Any]:
    """List risk assessments and risk register entries."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        if model_id:
            assessments = [dict(r) for r in conn.execute(
                "SELECT * FROM risk_assessments WHERE model_id = ? ORDER BY assessed_at DESC", (model_id,)
            ).fetchall()]
            register = [dict(r) for r in conn.execute(
                "SELECT * FROM risk_register WHERE model_id = ? ORDER BY updated_at DESC", (model_id,)
            ).fetchall()]
        else:
            assessments = [dict(r) for r in conn.execute(
                "SELECT * FROM risk_assessments ORDER BY assessed_at DESC"
            ).fetchall()]
            register = [dict(r) for r in conn.execute(
                "SELECT * FROM risk_register ORDER BY updated_at DESC"
            ).fetchall()]
    return {"assessments": assessments, "register": register}


# ── Model Cards ─────────────────────────────────────────────────────────────────

def upsert_model_card(
    *,
    model_id: str,
    card_data: Dict[str, Any],
    actor: str,
    actor_role: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or update a structured Model Card and compute mandatory field completeness."""
    run_migrations(db_path)
    score, missing = compute_card_completeness(card_data)
    now = time.time()
    with get_connection(db_path) as conn:
        if not conn.execute("SELECT 1 FROM models WHERE model_id = ?", (model_id,)).fetchone():
            raise KeyError(f"Model '{model_id}' not found")
        exists = conn.execute("SELECT 1 FROM model_cards WHERE model_id = ?", (model_id,)).fetchone()
        params = (
            card_data.get("description", ""),
            card_data.get("intended_use", ""),
            card_data.get("out_of_scope_use", ""),
            card_data.get("training_data", ""),
            card_data.get("evaluation_datasets", ""),
            json.dumps(card_data.get("performance_metrics", {}), sort_keys=True),
            card_data.get("limitations", ""),
            card_data.get("known_biases", ""),
            card_data.get("ethical_considerations", ""),
            card_data.get("security_considerations", ""),
            card_data.get("deployment_constraints", ""),
            card_data.get("owner", ""),
            card_data.get("approval_status", "unapproved"),
            json.dumps(card_data.get("version_history", [])),
            score,
            json.dumps(missing),
            actor,
            now,
        )
        if exists:
            conn.execute(
                """
                UPDATE model_cards SET
                    description=?, intended_use=?, out_of_scope_use=?, training_data=?,
                    evaluation_datasets=?, performance_metrics_json=?, limitations=?,
                    known_biases=?, ethical_considerations=?, security_considerations=?,
                    deployment_constraints=?, owner=?, approval_status=?, version_history_json=?,
                    completeness_score=?, missing_fields_json=?, updated_by=?, updated_at=?
                WHERE model_id=?
                """,
                (*params, model_id),
            )
        else:
            conn.execute(
                """
                INSERT INTO model_cards (
                    model_id, description, intended_use, out_of_scope_use, training_data,
                    evaluation_datasets, performance_metrics_json, limitations, known_biases,
                    ethical_considerations, security_considerations, deployment_constraints,
                    owner, approval_status, version_history_json, completeness_score,
                    missing_fields_json, updated_by, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (model_id, *params),
            )
    record_audit_event(
        category="documentation",
        action="model_card_updated",
        actor=actor,
        actor_role=actor_role,
        resource_type="model_card",
        resource_id=model_id,
        model_id=model_id,
        resulting_state=f"completeness={score:.0%}",
        db_path=db_path,
    )
    return {"model_id": model_id, "completeness_score": score, "missing_fields": missing}


def list_model_cards(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """List all models with their Model Card status and missing fields."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT m.model_id, m.name, m.version, m.lifecycle_stage, m.owner AS model_owner,
                   c.description, c.intended_use, c.out_of_scope_use, c.training_data,
                   c.evaluation_datasets, c.limitations, c.known_biases, c.ethical_considerations,
                   c.security_considerations, c.deployment_constraints, c.owner,
                   c.completeness_score, c.missing_fields_json, c.updated_by, c.updated_at
            FROM models m
            LEFT JOIN model_cards c ON m.model_id = c.model_id
            ORDER BY m.updated_at DESC
            """
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["completeness_score"] = float(d["completeness_score"]) if d["completeness_score"] is not None else 0.0
        d["missing_fields"] = json.loads(d.pop("missing_fields_json") or json.dumps(MANDATORY_CARD_FIELDS))
        out.append(d)
    return out


# ── Governance Incidents ────────────────────────────────────────────────────────

def create_incident(
    *,
    incident_type: str,
    severity: str,
    title: str,
    description: str,
    model_id: Optional[str] = None,
    model_version: Optional[str] = None,
    policy_id: Optional[str] = None,
    assigned_to: Optional[str] = None,
    actor: str = "system",
    actor_role: str = "system",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a persistent governance/monitoring/security incident."""
    run_migrations(db_path)
    inc_id = f"inc_{uuid.uuid4().hex[:12]}"
    now = time.time()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO governance_incidents (
                incident_id, model_id, model_version, policy_id, incident_type, severity,
                title, description, status, assigned_to, created_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?)
            """,
            (inc_id, model_id, model_version, policy_id, incident_type, severity.lower(), title, description, assigned_to, actor, now, now),
        )
        conn.execute(
            """
            INSERT INTO incident_history (history_id, incident_id, actor, action, notes, created_at)
            VALUES (?, ?, ?, 'created', ?, ?)
            """,
            (f"ih_{uuid.uuid4().hex[:12]}", inc_id, actor, description, now),
        )
    record_audit_event(
        category="incident",
        action="incident_created",
        actor=actor,
        actor_role=actor_role,
        resource_type="incident",
        resource_id=inc_id,
        model_id=model_id,
        resulting_state=f"open:{severity.lower()}",
        reason=title,
        db_path=db_path,
    )
    return {"incident_id": inc_id, "status": "open", "severity": severity.lower()}


def update_incident(
    *,
    incident_id: str,
    status: str,
    assigned_to: Optional[str] = None,
    remediation_notes: str = "",
    actor: str,
    actor_role: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Update incident investigation/remediation/closure status."""
    run_migrations(db_path)
    now = time.time()
    resolved_at = now if status in {"resolved", "closed"} else None
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM governance_incidents WHERE incident_id = ?", (incident_id,)).fetchone()
        if not row:
            raise KeyError(f"Incident '{incident_id}' not found")
        conn.execute(
            """
            UPDATE governance_incidents
            SET status = ?, assigned_to = COALESCE(?, assigned_to),
                remediation_notes = CASE WHEN ? != '' THEN ? ELSE remediation_notes END,
                updated_at = ?, resolved_at = COALESCE(?, resolved_at)
            WHERE incident_id = ?
            """,
            (status, assigned_to, remediation_notes, remediation_notes, now, resolved_at, incident_id),
        )
        conn.execute(
            """
            INSERT INTO incident_history (history_id, incident_id, actor, action, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (f"ih_{uuid.uuid4().hex[:12]}", incident_id, actor, f"status->{status}", remediation_notes, now),
        )
    record_audit_event(
        category="incident",
        action="incident_updated",
        actor=actor,
        actor_role=actor_role,
        resource_type="incident",
        resource_id=incident_id,
        model_id=row["model_id"],
        previous_state=str(row["status"]),
        resulting_state=status,
        reason=remediation_notes,
        db_path=db_path,
    )
    return {"incident_id": incident_id, "status": status}


def list_incidents(status: Optional[str] = None, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """List governance incidents newest-first."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        if status and status != "all":
            rows = conn.execute(
                "SELECT * FROM governance_incidents WHERE status = ? ORDER BY created_at DESC", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM governance_incidents ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


# ── Central Governance Dashboard Overview ───────────────────────────────────────

def get_dashboard_overview(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Compute all Central Governance Dashboard metrics directly from persisted DB records."""
    bootstrap_governance(db_path)
    models = list_models(db_path)
    approvals = list_approval_requests(db_path=db_path)
    evals = list_policy_evaluations(limit=500, db_path=db_path)
    policies = list_policies(db_path)
    incidents = list_incidents(db_path=db_path)
    recent_audit = query_audit_events(limit=25, db_path=db_path)

    by_stage: Dict[str, int] = {}
    risk_dist: Dict[str, int] = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    incomplete_docs = 0
    missing_lineage = 0

    with get_connection(db_path) as conn:
        for m in models:
            st = str(m.get("lifecycle_stage", "development"))
            by_stage[st] = by_stage.get(st, 0) + 1
            rt = str(m.get("risk_tier", "medium")).lower()
            risk_dist[rt] = risk_dist.get(rt, 0) + 1
            if float(m.get("card_completeness", 0.0)) < 0.8:
                incomplete_docs += 1
            has_run = conn.execute(
                "SELECT 1 FROM training_runs WHERE model_id = ? LIMIT 1", (m["model_id"],)
            ).fetchone()
            if not has_run:
                missing_lineage += 1

    pending_approvals = [a for a in approvals if a["status"] in {"pending", "escalated", "changes_requested"}]
    expired_approvals = [a for a in approvals if a["status"] == "expired"]
    failed_evals = [e for e in evals if e["result"] != "pass"]
    models_with_failed_checks = len({e["resource_id"] for e in failed_evals})

    return {
        "kpis": {
            "total_models": len(models),
            "by_stage": by_stage,
            "awaiting_approval": len(pending_approvals),
            "failed_governance_checks": models_with_failed_checks,
            "incomplete_documentation": incomplete_docs,
            "policy_violations": len(failed_evals),
            "expired_approvals": len(expired_approvals),
            "missing_lineage": missing_lineage,
            "open_incidents": sum(1 for i in incidents if i["status"] in {"open", "investigating"}),
        },
        "risk_classification": risk_dist,
        "compliance_status": {
            "total_policies": len(policies),
            "active_policies": sum(1 for p in policies if int(p.get("active", 1)) == 1),
            "total_evaluations": len(evals),
            "passing_evaluations": sum(1 for e in evals if e["result"] == "pass"),
            "failing_evaluations": len(failed_evals),
        },
        "pending_approval_requests": pending_approvals[:15],
        "recent_activities": recent_audit[:15],
    }
