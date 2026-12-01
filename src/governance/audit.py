"""
Tamper-evident, hash-chained audit trail for MLOps Governance.

Every critical lifecycle, security, policy, approval, and administrative action is
recorded in the append-only ``audit_events`` SQLite table with a SHA-256 hash chain
linking each record to its predecessor.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import Any, Dict, List, Optional

from src.governance.db import get_connection, run_migrations

GENESIS_HASH = "0" * 64


def _compute_event_hash(
    prev_hash: str,
    event_id: str,
    timestamp_iso: str,
    category: str,
    action: str,
    actor: str,
    actor_role: str,
    resource_type: str,
    resource_id: str,
    model_id: Optional[str],
    previous_state: Optional[str],
    resulting_state: Optional[str],
    reason: str,
    correlation_id: str,
    approval_ref: Optional[str],
    outcome: str,
    details_json: str,
) -> str:
    payload = json.dumps(
        {
            "prev_hash": prev_hash,
            "event_id": event_id,
            "timestamp_iso": timestamp_iso,
            "category": category,
            "action": action,
            "actor": actor,
            "actor_role": actor_role,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "model_id": model_id,
            "previous_state": previous_state,
            "resulting_state": resulting_state,
            "reason": reason,
            "correlation_id": correlation_id,
            "approval_ref": approval_ref,
            "outcome": outcome,
            "details_json": details_json,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def record_audit_event(
    *,
    category: str,
    action: str,
    actor: str,
    actor_role: str,
    resource_type: str = "system",
    resource_id: str = "",
    model_id: Optional[str] = None,
    previous_state: Optional[str] = None,
    resulting_state: Optional[str] = None,
    reason: str = "",
    correlation_id: str = "",
    approval_ref: Optional[str] = None,
    outcome: str = "success",
    details: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Append a tamper-evident, hash-chained audit event to the governance database."""
    run_migrations(db_path)
    now = time.time()
    ts_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
    event_id = f"evt_{uuid.uuid4().hex[:16]}"
    corr_id = correlation_id or f"corr_{uuid.uuid4().hex[:12]}"
    details_json = json.dumps(details or {}, sort_keys=True, separators=(",", ":"))
    actor_val = actor or "system"
    role_val = actor_role or "system"

    with get_connection(db_path) as conn:
        last = conn.execute(
            "SELECT event_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(last["event_hash"]) if last else GENESIS_HASH

        event_hash = _compute_event_hash(
            prev_hash=prev_hash,
            event_id=event_id,
            timestamp_iso=ts_iso,
            category=category,
            action=action,
            actor=actor_val,
            actor_role=role_val,
            resource_type=resource_type,
            resource_id=resource_id,
            model_id=model_id,
            previous_state=previous_state,
            resulting_state=resulting_state,
            reason=reason,
            correlation_id=corr_id,
            approval_ref=approval_ref,
            outcome=outcome,
            details_json=details_json,
        )

        conn.execute(
            """
            INSERT INTO audit_events (
                event_id, timestamp, timestamp_iso, category, action, actor, actor_role,
                resource_type, resource_id, model_id, previous_state, resulting_state,
                reason, correlation_id, approval_ref, outcome, details_json, prev_hash, event_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                now,
                ts_iso,
                category,
                action,
                actor_val,
                role_val,
                resource_type,
                resource_id,
                model_id,
                previous_state,
                resulting_state,
                reason,
                corr_id,
                approval_ref,
                outcome,
                details_json,
                prev_hash,
                event_hash,
            ),
        )

    return {
        "event_id": event_id,
        "timestamp": now,
        "timestamp_iso": ts_iso,
        "category": category,
        "action": action,
        "actor": actor_val,
        "actor_role": role_val,
        "resource_type": resource_type,
        "resource_id": resource_id,
        "model_id": model_id,
        "previous_state": previous_state,
        "resulting_state": resulting_state,
        "reason": reason,
        "correlation_id": corr_id,
        "approval_ref": approval_ref,
        "outcome": outcome,
        "details": details or {},
        "prev_hash": prev_hash,
        "event_hash": event_hash,
    }


def verify_audit_chain(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Verify cryptographic integrity of the entire hash-chained audit trail."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_events ORDER BY seq ASC"
        ).fetchall()

    expected_prev = GENESIS_HASH
    checked = 0
    for row in rows:
        checked += 1
        if str(row["prev_hash"]) != expected_prev:
            return {
                "valid": False,
                "checked_events": checked,
                "broken_at_seq": int(row["seq"]),
                "broken_event_id": str(row["event_id"]),
                "reason": "prev_hash_mismatch",
            }
        recomputed = _compute_event_hash(
            prev_hash=str(row["prev_hash"]),
            event_id=str(row["event_id"]),
            timestamp_iso=str(row["timestamp_iso"]),
            category=str(row["category"]),
            action=str(row["action"]),
            actor=str(row["actor"]),
            actor_role=str(row["actor_role"]),
            resource_type=str(row["resource_type"]),
            resource_id=str(row["resource_id"]),
            model_id=row["model_id"],
            previous_state=row["previous_state"],
            resulting_state=row["resulting_state"],
            reason=str(row["reason"]),
            correlation_id=str(row["correlation_id"]),
            approval_ref=row["approval_ref"],
            outcome=str(row["outcome"]),
            details_json=str(row["details_json"]),
        )
        if recomputed != str(row["event_hash"]):
            return {
                "valid": False,
                "checked_events": checked,
                "broken_at_seq": int(row["seq"]),
                "broken_event_id": str(row["event_id"]),
                "reason": "event_hash_mismatch",
            }
        expected_prev = str(row["event_hash"])

    return {
        "valid": True,
        "checked_events": checked,
        "latest_hash": expected_prev,
    }


def query_audit_events(
    *,
    category: Optional[str] = None,
    model_id: Optional[str] = None,
    actor: Optional[str] = None,
    action: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 200,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query persisted audit events newest-first with structured filters."""
    run_migrations(db_path)
    clauses: List[str] = []
    params: List[Any] = []
    if category and category != "all":
        clauses.append("category = ?")
        params.append(category)
    if model_id:
        clauses.append("(model_id = ? OR resource_id = ?)")
        params.extend([model_id, model_id])
    if actor:
        clauses.append("actor LIKE ?")
        params.append(f"%{actor}%")
    if action:
        clauses.append("action LIKE ?")
        params.append(f"%{action}%")
    if search:
        like = f"%{search}%"
        clauses.append(
            "(action LIKE ? OR actor LIKE ? OR resource_id LIKE ? OR model_id LIKE ? OR reason LIKE ? OR details_json LIKE ?)"
        )
        params.extend([like, like, like, like, like, like])

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM audit_events {where} ORDER BY seq DESC LIMIT ?"
    params.append(max(1, min(int(limit), 1000)))

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()

    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            d["details"] = json.loads(d.pop("details_json", "{}"))
        except json.JSONDecodeError:
            d["details"] = {}
        out.append(d)
    return out
