"""
Persistent SQLite database engine, connection management, and versioned schema migrations
for the MLOps Governance platform.

Uses Python's built-in ``sqlite3`` with WAL journaling, foreign-key enforcement, and
append-only triggers on ``audit_events`` so governance records survive restarts and
cannot be silently altered.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Iterator, List, Optional, Tuple

DEFAULT_DB_PATH = "logs/governance.db"
_DB_LOCK = threading.RLock()


def get_db_path() -> str:
    """Return the configured governance SQLite database path."""
    return os.getenv("GOVERNANCE_DB_PATH", DEFAULT_DB_PATH)


def _connect(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = db_path or get_db_path()
    if path != ":memory:":
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def get_connection(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """Yield a thread-safe SQLite connection with automatic commit/rollback."""
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


# ── Versioned Schema Migrations ────────────────────────────────────────────────

MIGRATION_001_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at REAL NOT NULL
);

-- 1. Model Identity, Registry & Lifecycle History
CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    owner TEXT NOT NULL,
    team TEXT NOT NULL DEFAULT 'Energy ML Team',
    creator TEXT NOT NULL,
    lifecycle_stage TEXT NOT NULL DEFAULT 'development',
    deployment_status TEXT NOT NULL DEFAULT 'not_deployed',
    risk_tier TEXT NOT NULL DEFAULT 'medium',
    architecture TEXT NOT NULL DEFAULT 'SAC',
    framework TEXT NOT NULL DEFAULT 'Stable-Baselines3 2.0.0 / PyTorch',
    source_repo TEXT NOT NULL DEFAULT 'Dilraj07/MLPOS',
    commit_hash TEXT NOT NULL DEFAULT '',
    parent_model_id TEXT,
    retired_at REAL,
    retirement_reason TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    FOREIGN KEY (parent_model_id) REFERENCES models(model_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    version_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    version TEXT NOT NULL,
    artifact_path TEXT,
    artifact_sha256 TEXT,
    lifecycle_stage TEXT NOT NULL DEFAULT 'development',
    deployment_status TEXT NOT NULL DEFAULT 'not_deployed',
    evaluation_summary_json TEXT NOT NULL DEFAULT '{}',
    training_config_json TEXT NOT NULL DEFAULT '{}',
    created_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(model_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS lifecycle_transitions (
    transition_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    from_stage TEXT NOT NULL,
    to_stage TEXT NOT NULL,
    actor TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    approval_ref TEXT,
    policy_check_passed INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(model_id) ON DELETE CASCADE
);

-- 2. Reproducibility & Experiment Lineage
CREATE TABLE IF NOT EXISTS training_runs (
    run_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    experiment_id TEXT NOT NULL DEFAULT '',
    git_commit TEXT NOT NULL DEFAULT '',
    git_dirty INTEGER NOT NULL DEFAULT 0,
    dataset_ref TEXT NOT NULL DEFAULT '',
    dataset_version TEXT NOT NULL DEFAULT '',
    dataset_sha256 TEXT NOT NULL DEFAULT '',
    feature_config_json TEXT NOT NULL DEFAULT '{}',
    hyperparameters_json TEXT NOT NULL DEFAULT '{}',
    random_seeds_json TEXT NOT NULL DEFAULT '[]',
    script_entrypoint TEXT NOT NULL DEFAULT '',
    framework_versions_json TEXT NOT NULL DEFAULT '{}',
    python_version TEXT NOT NULL DEFAULT '',
    system_env_json TEXT NOT NULL DEFAULT '{}',
    container_digest TEXT NOT NULL DEFAULT '',
    hardware_info_json TEXT NOT NULL DEFAULT '{}',
    training_logs_ref TEXT NOT NULL DEFAULT '',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    artifact_path TEXT NOT NULL DEFAULT '',
    artifact_sha256 TEXT NOT NULL DEFAULT '',
    reproducibility_status TEXT NOT NULL DEFAULT 'partial',
    reproducibility_notes TEXT NOT NULL DEFAULT '',
    started_by TEXT NOT NULL DEFAULT 'system',
    created_at REAL NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(model_id) ON DELETE CASCADE
);

-- 3. Tamper-Evident Hash-Chained Audit Trail (Append-Only)
CREATE TABLE IF NOT EXISTS audit_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT UNIQUE NOT NULL,
    timestamp REAL NOT NULL,
    timestamp_iso TEXT NOT NULL,
    category TEXT NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    resource_type TEXT NOT NULL DEFAULT 'system',
    resource_id TEXT NOT NULL DEFAULT '',
    model_id TEXT,
    previous_state TEXT,
    resulting_state TEXT,
    reason TEXT NOT NULL DEFAULT '',
    correlation_id TEXT NOT NULL DEFAULT '',
    approval_ref TEXT,
    outcome TEXT NOT NULL DEFAULT 'success',
    details_json TEXT NOT NULL DEFAULT '{}',
    prev_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS audit_events_no_update
BEFORE UPDATE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit_events is append-only: updates are prohibited');
END;

CREATE TRIGGER IF NOT EXISTS audit_events_no_delete
BEFORE DELETE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit_events is append-only: deletions are prohibited');
END;

-- 4. RBAC, Users, Resource Permissions & Access Requests
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    handle TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'viewer',
    team TEXT NOT NULL DEFAULT 'General',
    active INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS resource_permissions (
    perm_id TEXT PRIMARY KEY,
    user_handle TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    permission TEXT NOT NULL,
    granted_by TEXT NOT NULL,
    granted_at REAL NOT NULL,
    revoked_at REAL,
    revoked_by TEXT
);

CREATE TABLE IF NOT EXISTS access_requests (
    request_id TEXT PRIMARY KEY,
    requester_handle TEXT NOT NULL,
    requested_role TEXT NOT NULL,
    resource_type TEXT NOT NULL DEFAULT 'platform',
    resource_id TEXT NOT NULL DEFAULT '*',
    justification TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    reviewed_by TEXT,
    review_comment TEXT,
    created_at REAL NOT NULL,
    reviewed_at REAL
);

-- 5. RACI Accountability Matrix
CREATE TABLE IF NOT EXISTS raci_assignments (
    assignment_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL DEFAULT '*',
    stage TEXT NOT NULL,
    responsible TEXT NOT NULL DEFAULT '',
    accountable TEXT NOT NULL DEFAULT '',
    consulted TEXT NOT NULL DEFAULT '',
    informed TEXT NOT NULL DEFAULT '',
    due_at REAL,
    completed_at REAL,
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at REAL NOT NULL,
    UNIQUE(model_id, stage)
);

-- 6. Authoritative Governance Policies & Enforcement Evaluations
CREATE TABLE IF NOT EXISTS governance_policies (
    policy_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT NOT NULL,
    source_type TEXT NOT NULL,
    issuing_authority TEXT NOT NULL,
    reference_url TEXT NOT NULL DEFAULT '',
    jurisdiction TEXT NOT NULL DEFAULT 'Global',
    section_article TEXT NOT NULL DEFAULT '',
    version TEXT NOT NULL DEFAULT '1.0',
    publication_date TEXT NOT NULL DEFAULT '',
    effective_date TEXT NOT NULL DEFAULT '',
    mandatory_status TEXT NOT NULL DEFAULT 'mandatory',
    applicability_conditions TEXT NOT NULL DEFAULT '',
    adoption_reason TEXT NOT NULL DEFAULT '',
    internal_requirements TEXT NOT NULL DEFAULT '',
    technical_control TEXT NOT NULL DEFAULT '',
    compliance_evidence TEXT NOT NULL DEFAULT '',
    owner TEXT NOT NULL DEFAULT 'Governance Officer',
    approval_status TEXT NOT NULL DEFAULT 'approved',
    review_date TEXT NOT NULL DEFAULT '',
    active INTEGER NOT NULL DEFAULT 1,
    rule_type TEXT NOT NULL DEFAULT 'manual',
    rule_config_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS policy_versions (
    version_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_id TEXT NOT NULL,
    version TEXT NOT NULL,
    changed_by TEXT NOT NULL,
    change_summary TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY (policy_id) REFERENCES governance_policies(policy_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS policy_evaluations (
    eval_id TEXT PRIMARY KEY,
    policy_id TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    action TEXT NOT NULL,
    result TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '',
    failure_reason TEXT NOT NULL DEFAULT '',
    required_remediation TEXT NOT NULL DEFAULT '',
    evaluator TEXT NOT NULL DEFAULT 'governance_engine',
    evaluated_at REAL NOT NULL,
    FOREIGN KEY (policy_id) REFERENCES governance_policies(policy_id) ON DELETE CASCADE
);

-- 7. Human-in-the-Loop Approval Workflows
CREATE TABLE IF NOT EXISTS approval_requests (
    approval_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    model_version TEXT NOT NULL DEFAULT '1.0.0',
    requested_action TEXT NOT NULL,
    requester TEXT NOT NULL,
    requester_role TEXT NOT NULL,
    justification TEXT NOT NULL,
    evaluation_evidence_json TEXT NOT NULL DEFAULT '{}',
    risk_summary_json TEXT NOT NULL DEFAULT '{}',
    policy_checks_json TEXT NOT NULL DEFAULT '[]',
    required_approver_role TEXT NOT NULL DEFAULT 'deployment_approver',
    assigned_approver TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    decision_by TEXT,
    decision_role TEXT,
    decision_comments TEXT,
    submitted_at REAL NOT NULL,
    decided_at REAL,
    expires_at REAL,
    FOREIGN KEY (model_id) REFERENCES models(model_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS approval_actions (
    action_id TEXT PRIMARY KEY,
    approval_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    action TEXT NOT NULL,
    comments TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    FOREIGN KEY (approval_id) REFERENCES approval_requests(approval_id) ON DELETE CASCADE
);

-- 8. Model Risk Management & Risk Register
CREATE TABLE IF NOT EXISTS risk_assessments (
    assessment_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    overall_tier TEXT NOT NULL DEFAULT 'medium',
    purpose_and_use TEXT NOT NULL DEFAULT '',
    incorrect_prediction_impact TEXT NOT NULL DEFAULT '',
    data_sensitivity TEXT NOT NULL DEFAULT 'internal',
    privacy_risk TEXT NOT NULL DEFAULT '',
    fairness_bias_notes TEXT NOT NULL DEFAULT '',
    explainability_notes TEXT NOT NULL DEFAULT '',
    security_vulnerabilities TEXT NOT NULL DEFAULT '',
    robustness_notes TEXT NOT NULL DEFAULT '',
    data_quality_notes TEXT NOT NULL DEFAULT '',
    operational_risks TEXT NOT NULL DEFAULT '',
    regulatory_applicability TEXT NOT NULL DEFAULT '',
    assessed_by TEXT NOT NULL,
    assessed_at REAL NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(model_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS risk_register (
    risk_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    description TEXT NOT NULL,
    severity TEXT NOT NULL,
    likelihood TEXT NOT NULL,
    impact TEXT NOT NULL,
    risk_owner TEXT NOT NULL,
    mitigation TEXT NOT NULL DEFAULT '',
    evidence TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    review_history_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(model_id) ON DELETE CASCADE
);

-- 9. Structured Model Cards
CREATE TABLE IF NOT EXISTS model_cards (
    model_id TEXT PRIMARY KEY,
    description TEXT NOT NULL DEFAULT '',
    intended_use TEXT NOT NULL DEFAULT '',
    out_of_scope_use TEXT NOT NULL DEFAULT '',
    training_data TEXT NOT NULL DEFAULT '',
    evaluation_datasets TEXT NOT NULL DEFAULT '',
    performance_metrics_json TEXT NOT NULL DEFAULT '{}',
    limitations TEXT NOT NULL DEFAULT '',
    known_biases TEXT NOT NULL DEFAULT '',
    ethical_considerations TEXT NOT NULL DEFAULT '',
    security_considerations TEXT NOT NULL DEFAULT '',
    deployment_constraints TEXT NOT NULL DEFAULT '',
    owner TEXT NOT NULL DEFAULT '',
    approval_status TEXT NOT NULL DEFAULT 'unapproved',
    version_history_json TEXT NOT NULL DEFAULT '[]',
    completeness_score REAL NOT NULL DEFAULT 0.0,
    missing_fields_json TEXT NOT NULL DEFAULT '[]',
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at REAL NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(model_id) ON DELETE CASCADE
);

-- 10. Monitoring, Drift & Governance Incidents
CREATE TABLE IF NOT EXISTS governance_incidents (
    incident_id TEXT PRIMARY KEY,
    model_id TEXT,
    model_version TEXT,
    policy_id TEXT,
    incident_type TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'medium',
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    assigned_to TEXT,
    created_by TEXT NOT NULL DEFAULT 'system',
    remediation_notes TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    resolved_at REAL,
    FOREIGN KEY (model_id) REFERENCES models(model_id) ON DELETE SET NULL,
    FOREIGN KEY (policy_id) REFERENCES governance_policies(policy_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS incident_history (
    history_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    FOREIGN KEY (incident_id) REFERENCES governance_incidents(incident_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_events(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_audit_model ON audit_events(model_id);
CREATE INDEX IF NOT EXISTS idx_policy_eval_res ON policy_evaluations(resource_id, evaluated_at DESC);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON approval_requests(status, submitted_at DESC);
CREATE INDEX IF NOT EXISTS idx_incidents_status ON governance_incidents(status, created_at DESC);
"""

MIGRATIONS: List[Tuple[int, str, str]] = [
    (1, "initial_governance_schema", MIGRATION_001_SQL),
]


def run_migrations(db_path: Optional[str] = None) -> List[str]:
    """Apply any pending SQLite schema migrations idempotently."""
    applied: List[str] = []
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at REAL NOT NULL
            )
            """
        )
        rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
        done = {int(r["version"]) for r in rows}
        for ver, name, sql in MIGRATIONS:
            if ver in done:
                continue
            conn.executescript(sql)
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (ver, name, time.time()),
            )
            applied.append(f"{ver:03d}_{name}")
    return applied
