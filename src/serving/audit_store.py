"""
Persistent, thread-safe audit and resource access monitoring store for Energy RL Controller.

Records:
- Resource / dashboard / API access events (user, role, resource, method, status, outcome)
- Governance & security audit events (login, logout, access denied, approval, rejection,
  activation, rollback, reload, drift evaluation)
- Real operational telemetry aggregation from serving logs, evaluator activity, and drift logs
"""
from __future__ import annotations

import collections
import csv
import io
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional


def _audit_log_file() -> str:
    return os.getenv("AUDIT_LOG_FILE", "logs/audit_events.jsonl")


def _access_log_file() -> str:
    return os.getenv("ACCESS_LOG_FILE", "logs/access_events.jsonl")


class AuditAndAccessStore:
    """Thread-safe JSONL-backed audit and resource access store."""

    def __init__(self, max_memory: int = 1000) -> None:
        self._lock = threading.RLock()
        self._audit_mem: collections.deque = collections.deque(maxlen=max_memory)
        self._access_mem: collections.deque = collections.deque(maxlen=max_memory)

    @staticmethod
    def _append_jsonl(path: str, record: Dict[str, Any]) -> None:
        try:
            parent = os.path.dirname(os.path.abspath(path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            pass

    @staticmethod
    def _read_jsonl(path: str, limit: int = 500) -> List[Dict[str, Any]]:
        if not os.path.exists(path):
            return []
        rows: List[Dict[str, Any]] = []
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return []
        return rows[-limit:]

    def record_audit_event(
        self,
        category: str,
        action: str,
        actor: str,
        role: str,
        outcome: str = "success",
        target: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record a governance, authentication, or operational audit event."""
        now = time.time()
        record: Dict[str, Any] = {
            "timestamp": now,
            "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "category": category,
            "action": action,
            "actor": actor or "anonymous",
            "role": role or "none",
            "outcome": outcome,
            "target": target,
            "details": details or {},
        }
        with self._lock:
            self._audit_mem.append(record)
            self._append_jsonl(_audit_log_file(), record)
        try:
            from src.governance.audit import record_audit_event as _gov_record_audit
            _gov_record_audit(
                category=category,
                action=action,
                actor=actor or "anonymous",
                actor_role=role or "none",
                resource_type=category,
                resource_id=target or "",
                model_id=target if category in {"registry", "governance", "model"} else None,
                outcome=outcome,
                details=details or {},
            )
        except Exception:
            pass
        return record

    def record_access_event(
        self,
        actor: str,
        role: str,
        resource: str,
        method: str,
        status_code: int,
        latency_ms: float = 0.0,
        client_ip: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record an API or dashboard resource access event."""
        now = time.time()
        if status_code == 401:
            outcome = "unauthorized"
        elif status_code == 403:
            outcome = "forbidden"
        elif status_code >= 400:
            outcome = "error"
        else:
            outcome = "allowed"

        record: Dict[str, Any] = {
            "timestamp": now,
            "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "actor": actor or "anonymous",
            "role": role or "unauthenticated",
            "resource": resource,
            "method": method,
            "status_code": int(status_code),
            "outcome": outcome,
            "latency_ms": round(float(latency_ms), 2),
            "client_ip": client_ip or "unknown",
            "correlation_id": correlation_id,
        }
        with self._lock:
            self._access_mem.append(record)
            self._append_jsonl(_access_log_file(), record)
        return record

    def get_audit_events(self, limit: int = 200, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return newest-first persisted audit events, optionally filtered by category."""
        rows = self._read_jsonl(_audit_log_file(), limit=max(limit * 2, 500))
        if not rows:
            with self._lock:
                rows = list(self._audit_mem)
        if category and category != "all":
            rows = [r for r in rows if r.get("category") == category]
        return list(reversed(rows))[:limit]

    def get_access_events(self, limit: int = 200) -> List[Dict[str, Any]]:
        """Return newest-first persisted resource access events."""
        rows = self._read_jsonl(_access_log_file(), limit=max(limit * 2, 500))
        if not rows:
            with self._lock:
                rows = list(self._access_mem)
        return list(reversed(rows))[:limit]

    def get_access_summary(self, limit: int = 500) -> Dict[str, Any]:
        """Compute access counts by role, outcome, and top resources from real access logs."""
        events = self.get_access_events(limit=limit)
        by_role: Dict[str, int] = {}
        by_outcome: Dict[str, int] = {}
        by_resource: Dict[str, int] = {}
        unique_actors = set()

        for ev in events:
            role = str(ev.get("role", "unauthenticated"))
            outcome = str(ev.get("outcome", "allowed"))
            res = str(ev.get("resource", "/"))
            actor = str(ev.get("actor", "anonymous"))
            by_role[role] = by_role.get(role, 0) + 1
            by_outcome[outcome] = by_outcome.get(outcome, 0) + 1
            by_resource[res] = by_resource.get(res, 0) + 1
            if actor != "anonymous":
                unique_actors.add(actor)

        top_resources = [
            {"resource": k, "count": v}
            for k, v in sorted(by_resource.items(), key=lambda kv: kv[1], reverse=True)[:10]
        ]
        return {
            "total_events": len(events),
            "unique_authenticated_users": len(unique_actors),
            "denied_count": by_outcome.get("unauthorized", 0) + by_outcome.get("forbidden", 0),
            "by_role": by_role,
            "by_outcome": by_outcome,
            "top_resources": top_resources,
        }


audit_store = AuditAndAccessStore()


def read_recent_jsonl(path: str, limit: int = 100) -> List[Dict[str, Any]]:
    """Read newest-first records from a JSONL log file."""
    if not os.path.exists(path):
        return []
    rows: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return list(reversed(rows[-limit:]))


def export_audit_csv(rows: List[Dict[str, Any]]) -> str:
    """Serialize unified audit rows to RFC 4180 CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["timestamp_iso", "category", "action", "actor", "role", "outcome", "target", "details"])
    for r in rows:
        writer.writerow([
            r.get("timestamp_iso", ""),
            r.get("category", ""),
            r.get("action", ""),
            r.get("actor", ""),
            r.get("role", ""),
            r.get("outcome", ""),
            r.get("target", "") or "",
            json.dumps(r.get("details", {}), separators=(",", ":")),
        ])
    return buf.getvalue()

