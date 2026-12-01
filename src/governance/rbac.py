"""
Configurable Role-Based Access Control (RBAC), resource-level permissions,
access request workflows, and separation-of-duties enforcement.

Supports all 10 governance roles while retaining backward compatibility with
legacy EnergyRL roles (``viewer``, ``operator``, ``auditor``, ``approver``).
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Dict, FrozenSet, List, Optional

from src.governance.audit import record_audit_event
from src.governance.db import get_connection, run_migrations

# Canonical governance permissions
ALL_PERMISSIONS: FrozenSet[str] = frozenset({
    "use_model",
    "view_observability",
    "view_drift",
    "run_drift_lab",
    "view_governance",
    "view_audit",
    "view_access_logs",
    "export_reports",
    "train_models",
    "register_models",
    "manage_model_cards",
    "review_models",
    "assess_risk",
    "manage_policies",
    "manage_raci",
    "manage_incidents",
    "approve_models",
    "reject_models",
    "deploy_models",
    "rollback_models",
    "manage_serving",
    "manage_users",
    "manage_permissions",
    "verify_audit",
})

ROLE_PERMISSIONS: Dict[str, FrozenSet[str]] = {
    # Legacy / Base roles
    "viewer": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "view_governance",
    }),
    "data_scientist": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "view_governance",
        "train_models",
        "manage_model_cards",
    }),
    "ml_engineer": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "run_drift_lab",
        "view_governance",
        "train_models",
        "register_models",
        "manage_model_cards",
        "manage_incidents",
    }),
    "ml_platform_engineer": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "run_drift_lab",
        "view_governance",
        "register_models",
        "manage_serving",
        "manage_incidents",
    }),
    "model_owner": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "view_governance",
        "register_models",
        "manage_model_cards",
        "assess_risk",
        "manage_raci",
        "manage_incidents",
    }),
    "model_reviewer": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "view_governance",
        "view_audit",
        "review_models",
        "assess_risk",
    }),
    "auditor": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "run_drift_lab",
        "view_governance",
        "view_audit",
        "view_access_logs",
        "export_reports",
        "verify_audit",
    }),
    "operator": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "run_drift_lab",
        "view_governance",
        "view_audit",
        "view_access_logs",
        "export_reports",
        "manage_incidents",
    }),
    "governance_officer": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "view_governance",
        "view_audit",
        "view_access_logs",
        "export_reports",
        "review_models",
        "assess_risk",
        "manage_policies",
        "manage_raci",
        "manage_incidents",
        "verify_audit",
    }),
    "deployment_approver": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "run_drift_lab",
        "view_governance",
        "view_audit",
        "view_access_logs",
        "export_reports",
        "review_models",
        "approve_models",
        "reject_models",
        "deploy_models",
        "rollback_models",
        "manage_serving",
    }),
    "approver": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "run_drift_lab",
        "view_governance",
        "view_audit",
        "view_access_logs",
        "export_reports",
        "review_models",
        "approve_models",
        "reject_models",
        "deploy_models",
        "rollback_models",
        "manage_serving",
    }),
    "security_admin": frozenset({
        "use_model",
        "view_observability",
        "view_drift",
        "view_governance",
        "view_audit",
        "view_access_logs",
        "export_reports",
        "manage_users",
        "manage_permissions",
        "manage_incidents",
        "verify_audit",
    }),
    "platform_admin": ALL_PERMISSIONS,
}

CANONICAL_ROLES: List[str] = [
    "data_scientist",
    "ml_engineer",
    "ml_platform_engineer",
    "model_owner",
    "model_reviewer",
    "governance_officer",
    "security_admin",
    "auditor",
    "deployment_approver",
    "platform_admin",
    "viewer",
    "operator",
    "approver",
]


def get_permissions_for_role(role: Optional[str]) -> Dict[str, bool]:
    """Return a dict mapping every known permission to True/False for ``role``."""
    perms = ROLE_PERMISSIONS.get((role or "").lower(), frozenset())
    return {p: (p in perms) for p in sorted(ALL_PERMISSIONS)}


def has_permission(
    role: Optional[str],
    permission: str,
    user_handle: Optional[str] = None,
    resource_type: Optional[str] = None,
    resource_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> bool:
    """Check whether ``role`` (or an explicit resource-level grant) allows ``permission``."""
    if permission in ROLE_PERMISSIONS.get((role or "").lower(), frozenset()):
        return True
    if user_handle and resource_type and resource_id:
        run_migrations(db_path)
        with get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT 1 FROM resource_permissions
                WHERE lower(user_handle) = lower(?)
                  AND resource_type = ?
                  AND (resource_id = ? OR resource_id = '*')
                  AND permission = ?
                  AND revoked_at IS NULL
                LIMIT 1
                """,
                (user_handle, resource_type, resource_id, permission),
            ).fetchone()
            if row is not None:
                return True
    return False


def resolve_user_role(handle: str, fallback_role: str, db_path: Optional[str] = None) -> str:
    """Resolve a user's persisted role from SQLite if present and active, else ``fallback_role``."""
    if not handle:
        return fallback_role
    run_migrations(db_path)
    norm = handle if handle.startswith("@") else f"@{handle}"
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT role, active FROM users WHERE lower(handle) = lower(?)",
            (norm,),
        ).fetchone()
    if row is None:
        return fallback_role
    if not int(row["active"]):
        return "none"
    return str(row["role"])


def upsert_user(
    *,
    handle: str,
    display_name: str,
    role: str,
    team: str = "Energy ML Team",
    actor: str = "system",
    actor_role: str = "platform_admin",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or update a user and their RBAC role assignment."""
    if role.lower() not in ROLE_PERMISSIONS:
        raise ValueError(f"Unknown role '{role}'. Must be one of: {', '.join(CANONICAL_ROLES)}")
    run_migrations(db_path)
    norm_handle = handle if handle.startswith("@") else f"@{handle}"
    now = time.time()

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM users WHERE lower(handle) = lower(?)", (norm_handle,)
        ).fetchone()
        if existing:
            prev_role = str(existing["role"])
            conn.execute(
                """
                UPDATE users SET display_name = ?, role = ?, team = ?, active = 1, updated_at = ?
                WHERE user_id = ?
                """,
                (display_name or existing["display_name"], role.lower(), team, now, existing["user_id"]),
            )
            user_id = str(existing["user_id"])
            action = "user_role_updated"
        else:
            prev_role = None
            user_id = f"usr_{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO users (user_id, handle, display_name, role, team, active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (user_id, norm_handle, display_name or norm_handle, role.lower(), team, now, now),
            )
            action = "user_created"

    record_audit_event(
        category="rbac",
        action=action,
        actor=actor,
        actor_role=actor_role,
        resource_type="user",
        resource_id=norm_handle,
        previous_state=prev_role,
        resulting_state=role.lower(),
        reason=f"Role assigned to {norm_handle}",
        db_path=db_path,
    )
    return {
        "user_id": user_id,
        "handle": norm_handle,
        "display_name": display_name or norm_handle,
        "role": role.lower(),
        "team": team,
        "active": True,
    }


def list_users(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return all registered governance users."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def grant_resource_permission(
    *,
    user_handle: str,
    resource_type: str,
    resource_id: str,
    permission: str,
    granted_by: str,
    actor_role: str = "security_admin",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Grant a resource-level permission to a user."""
    if permission not in ALL_PERMISSIONS:
        raise ValueError(f"Unknown permission '{permission}'")
    run_migrations(db_path)
    norm = user_handle if user_handle.startswith("@") else f"@{user_handle}"
    perm_id = f"perm_{uuid.uuid4().hex[:12]}"
    now = time.time()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO resource_permissions (perm_id, user_handle, resource_type, resource_id, permission, granted_by, granted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (perm_id, norm, resource_type, resource_id, permission, granted_by, now),
        )
    record_audit_event(
        category="rbac",
        action="resource_permission_granted",
        actor=granted_by,
        actor_role=actor_role,
        resource_type=resource_type,
        resource_id=resource_id,
        resulting_state=f"{norm}:{permission}",
        db_path=db_path,
    )
    return {
        "perm_id": perm_id,
        "user_handle": norm,
        "resource_type": resource_type,
        "resource_id": resource_id,
        "permission": permission,
        "granted_by": granted_by,
        "granted_at": now,
    }


def revoke_resource_permission(
    *,
    perm_id: str,
    revoked_by: str,
    actor_role: str = "security_admin",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Revoke a previously granted resource-level permission."""
    run_migrations(db_path)
    now = time.time()
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM resource_permissions WHERE perm_id = ?", (perm_id,)).fetchone()
        if not row:
            raise KeyError(f"Permission '{perm_id}' not found")
        conn.execute(
            "UPDATE resource_permissions SET revoked_at = ?, revoked_by = ? WHERE perm_id = ?",
            (now, revoked_by, perm_id),
        )
    record_audit_event(
        category="rbac",
        action="resource_permission_revoked",
        actor=revoked_by,
        actor_role=actor_role,
        resource_type=str(row["resource_type"]),
        resource_id=str(row["resource_id"]),
        previous_state=f"{row['user_handle']}:{row['permission']}",
        resulting_state="revoked",
        db_path=db_path,
    )
    return {"perm_id": perm_id, "revoked": True, "revoked_by": revoked_by, "revoked_at": now}


def list_resource_permissions(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """List active and revoked resource-level permissions."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM resource_permissions ORDER BY granted_at DESC").fetchall()
    return [dict(r) for r in rows]


def submit_access_request(
    *,
    requester_handle: str,
    requested_role: str,
    justification: str,
    resource_type: str = "platform",
    resource_id: str = "*",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Submit a formal access request for role elevation or resource access."""
    if requested_role.lower() not in ROLE_PERMISSIONS:
        raise ValueError(f"Unknown requested role '{requested_role}'")
    run_migrations(db_path)
    norm = requester_handle if requester_handle.startswith("@") else f"@{requester_handle}"
    req_id = f"acc_{uuid.uuid4().hex[:12]}"
    now = time.time()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO access_requests (
                request_id, requester_handle, requested_role, resource_type, resource_id, justification, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (req_id, norm, requested_role.lower(), resource_type, resource_id, justification, now),
        )
    record_audit_event(
        category="rbac",
        action="access_requested",
        actor=norm,
        actor_role="requester",
        resource_type=resource_type,
        resource_id=resource_id,
        resulting_state=f"pending:{requested_role.lower()}",
        reason=justification,
        db_path=db_path,
    )
    return {
        "request_id": req_id,
        "requester_handle": norm,
        "requested_role": requested_role.lower(),
        "status": "pending",
        "created_at": now,
    }


def review_access_request(
    *,
    request_id: str,
    decision: str,
    reviewer: str,
    reviewer_role: str,
    comment: str = "",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Approve or reject a pending access request (with separation of duties)."""
    if decision not in {"approved", "rejected"}:
        raise ValueError("Decision must be 'approved' or 'rejected'")
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM access_requests WHERE request_id = ?", (request_id,)).fetchone()
        if not row:
            raise KeyError(f"Access request '{request_id}' not found")
        if row["status"] != "pending":
            raise ValueError(f"Access request '{request_id}' is already {row['status']}")
        if reviewer.lower().lstrip("@") == str(row["requester_handle"]).lower().lstrip("@"):
            raise PermissionError("Separation of duties violation: requester cannot approve their own access request.")
        now = time.time()
        conn.execute(
            """
            UPDATE access_requests SET status = ?, reviewed_by = ?, review_comment = ?, reviewed_at = ?
            WHERE request_id = ?
            """,
            (decision, reviewer, comment, now, request_id),
        )
    if decision == "approved":
        upsert_user(
            handle=str(row["requester_handle"]),
            display_name=str(row["requester_handle"]).lstrip("@"),
            role=str(row["requested_role"]),
            actor=reviewer,
            actor_role=reviewer_role,
            db_path=db_path,
        )
    record_audit_event(
        category="rbac",
        action=f"access_request_{decision}",
        actor=reviewer,
        actor_role=reviewer_role,
        resource_type="access_request",
        resource_id=request_id,
        previous_state="pending",
        resulting_state=decision,
        reason=comment,
        db_path=db_path,
    )
    return {"request_id": request_id, "status": decision, "reviewed_by": reviewer}


def list_access_requests(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """List access requests newest-first."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM access_requests ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def check_separation_of_duties(
    *,
    actor: str,
    model_creator: Optional[str] = None,
    requester: Optional[str] = None,
    risk_tier: str = "medium",
) -> Optional[str]:
    """Return a violation message if ``actor`` violates separation of duties, else None."""
    norm_actor = (actor or "").strip().lstrip("@").lower()
    if not norm_actor or norm_actor in {"sandbox", "system"}:
        return None
    if requester and norm_actor == requester.strip().lstrip("@").lower():
        return f"Separation of duties: '{actor}' cannot approve their own request."
    if risk_tier.lower() in {"high", "critical"} and model_creator:
        if norm_actor == model_creator.strip().lstrip("@").lower():
            return f"Separation of duties: creator '{actor}' cannot self-approve a {risk_tier}-risk model."
    return None
