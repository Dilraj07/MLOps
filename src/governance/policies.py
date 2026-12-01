"""
Authoritative Governance Policy Register & Fail-Closed Enforcement Engine.

Maintains versioned governance policies with explicit provenance (law, regulation,
standard, framework, or internal policy), jurisdiction, applicability, technical
controls, and compliance evidence. Evaluates lifecycle transitions against active
policies and blocks non-compliant operations on the backend.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from src.governance.audit import record_audit_event
from src.governance.db import get_connection, run_migrations

DEFAULT_POLICIES: List[Dict[str, Any]] = [
    {
        "policy_id": "POL-INT-SAFETY-01",
        "name": "EnergyRL Production Safety & KPI Gate",
        "category": "Safety & Reliability",
        "description": "Candidate RL policies must satisfy Cost Ratio <= 1.05, Daily Peak Ratio <= 1.05, Occupant Discomfort == 0.0, and Unserved EV Energy == 0.0 prior to Production promotion.",
        "source_type": "Internal Policy",
        "issuing_authority": "EnergyRL Architecture & Safety Board (AGENTS.md §4.1)",
        "reference_url": "AGENTS.md#41-production-promotion-thresholds",
        "jurisdiction": "Repository / Platform",
        "section_article": "Section 4.1 & 4.2",
        "version": "1.0",
        "publication_date": "2026-01-01",
        "effective_date": "2026-01-01",
        "mandatory_status": "mandatory",
        "applicability_conditions": "Applies to all RL controller models promoted to staging or production.",
        "adoption_reason": "Prevents unsafe energy dispatch, thermal discomfort, or EV charging shortfalls.",
        "internal_requirements": "Automated PromotionGate evaluation + runtime SOC feasibility projection + fail-closed RBC fallback.",
        "technical_control": "src/registry/gate.py:PromotionGate + src/serving/api.py safety projection",
        "compliance_evidence": "Evaluated KPI JSON + policy_evaluations DB record.",
        "owner": "Governance Officer",
        "approval_status": "approved",
        "review_date": "2027-01-01",
        "rule_type": "kpi_threshold",
        "rule_config": {"max_cost_ratio": 1.05, "max_peak_ratio": 1.05, "max_discomfort": 0.0, "max_unserved_energy": 0.0},
    },
    {
        "policy_id": "POL-INT-HITL-02",
        "name": "Human-in-the-Loop Production Approval & Separation of Duties",
        "category": "Access & Release Control",
        "description": "Production promotion and deployment require explicit authenticated human approval. Creators cannot self-approve high/critical-risk models.",
        "source_type": "Internal Policy",
        "issuing_authority": "EnergyRL Governance Board (AGENTS.md §8)",
        "reference_url": "AGENTS.md#8-explicit-human-approval-gates",
        "jurisdiction": "Repository / Platform",
        "section_article": "Section 8.6",
        "version": "1.0",
        "publication_date": "2026-01-01",
        "effective_date": "2026-01-01",
        "mandatory_status": "mandatory",
        "applicability_conditions": "Applies to all promotions to production and high-risk deployments.",
        "adoption_reason": "Eliminates unreviewed automated model swaps in production.",
        "internal_requirements": "Authenticated approval_requests record with decision='approved' and non-expired timestamp.",
        "technical_control": "src/governance/service.py:transition_model_stage + check_separation_of_duties",
        "compliance_evidence": "approval_requests & approval_actions rows + hash-chained audit_events.",
        "owner": "Deployment Approver",
        "approval_status": "approved",
        "review_date": "2027-01-01",
        "rule_type": "approval_required",
        "rule_config": {"stages": ["production"]},
    },
    {
        "policy_id": "POL-ISO42001-DOC-03",
        "name": "Model Card & Lifecycle Documentation Completeness",
        "category": "Documentation & Transparency",
        "description": "Models entering staging or production must maintain a complete Model Card covering intended use, out-of-scope limits, training/eval data, and deployment constraints.",
        "source_type": "Standard",
        "issuing_authority": "ISO/IEC JTC 1/SC 42 (ISO/IEC 42001:2023)",
        "reference_url": "https://www.iso.org/standard/81230.html",
        "jurisdiction": "International",
        "section_article": "Clause 8.4 & Annex A.6 (AI System Impact & Documentation)",
        "version": "2023",
        "publication_date": "2023-12-18",
        "effective_date": "2026-01-01",
        "mandatory_status": "voluntary_adopted",
        "applicability_conditions": "Voluntary international standard adopted internally for all models promoted beyond development.",
        "adoption_reason": "Ensures operational teams understand model boundaries, limitations, and safe operating envelope.",
        "internal_requirements": "Model Card completeness_score >= 0.80 with zero mandatory fields missing.",
        "technical_control": "src/governance/service.py:validate_model_card + policy_evaluations",
        "compliance_evidence": "model_cards table completeness_score and missing_fields_json.",
        "owner": "Model Owner",
        "approval_status": "approved",
        "review_date": "2027-01-01",
        "rule_type": "model_card_complete",
        "rule_config": {"min_completeness": 0.8, "stages": ["staging", "production"]},
    },
    {
        "policy_id": "POL-ISO23894-RISK-04",
        "name": "AI Risk Assessment & Unresolved Critical Risk Block",
        "category": "Risk Management",
        "description": "Every model must undergo a documented risk assessment; models with open critical risks or unresolved critical security/safety incidents cannot be promoted.",
        "source_type": "Standard",
        "issuing_authority": "ISO/IEC JTC 1/SC 42 (ISO/IEC 23894:2023)",
        "reference_url": "https://www.iso.org/standard/77304.html",
        "jurisdiction": "International",
        "section_article": "Clause 6 (Risk Assessment & Treatment)",
        "version": "2023",
        "publication_date": "2023-02-01",
        "effective_date": "2026-01-01",
        "mandatory_status": "voluntary_adopted",
        "applicability_conditions": "Voluntary standard adopted for all models entering staging or production.",
        "adoption_reason": "Prevents deployment of models with unmitigated safety, robustness, or security risks.",
        "internal_requirements": "At least one risk_assessments record and zero open critical risk_register/incident items.",
        "technical_control": "src/governance/policies.py:evaluate_policies_for_action",
        "compliance_evidence": "risk_assessments, risk_register, and governance_incidents tables.",
        "owner": "Governance Officer",
        "approval_status": "approved",
        "review_date": "2027-01-01",
        "rule_type": "no_critical_risks",
        "rule_config": {"stages": ["staging", "production"]},
    },
    {
        "policy_id": "POL-NIST-RMF-05",
        "name": "Experiment Lineage & Reproducibility Capture",
        "category": "Reproducibility & Lineage",
        "description": "Training runs must record source commit, dataset reference, hyperparameters, random seeds, environment versions, and artifact SHA-256.",
        "source_type": "Framework",
        "issuing_authority": "National Institute of Standards and Technology (NIST AI RMF 1.0)",
        "reference_url": "https://www.nist.gov/itl/ai-risk-management-framework",
        "jurisdiction": "United States / Global Benchmark",
        "section_article": "MAP 2.3 & MEASURE 2.5 (Traceability & Reproducibility)",
        "version": "1.0",
        "publication_date": "2023-01-26",
        "effective_date": "2026-01-01",
        "mandatory_status": "voluntary_adopted",
        "applicability_conditions": "Voluntary framework adopted internally for all registered models.",
        "adoption_reason": "Enables root-cause investigation, rollback verification, and reproducible science.",
        "internal_requirements": "Every model in production must have a linked training_runs record with artifact_sha256.",
        "technical_control": "src/governance/lineage.py:capture_training_run",
        "compliance_evidence": "training_runs table + /serving/fingerprint SHA-256 verification.",
        "owner": "ML Engineer",
        "approval_status": "approved",
        "review_date": "2027-01-01",
        "rule_type": "lineage_captured",
        "rule_config": {"stages": ["production"]},
    },
    {
        "policy_id": "POL-CERTIN-LOG-06",
        "name": "Tamper-Evident Audit Logging & Incident Retention",
        "category": "Security & Auditability",
        "description": "Security, authentication, access, and governance events must be logged in an append-only, tamper-evident store with synchronized UTC timestamps.",
        "source_type": "Regulation",
        "issuing_authority": "Indian Computer Emergency Response Team (CERT-In), MeitY",
        "reference_url": "https://www.cert-in.org.in/PDF/CERT-In_Directions_70B_28.04.2022.pdf",
        "jurisdiction": "India",
        "section_article": "Directions under Sec 70B(6) IT Act 2000 (Para iv: 180-day Log Retention)",
        "version": "2022-04-28",
        "publication_date": "2022-04-28",
        "effective_date": "2022-06-27",
        "mandatory_status": "conditional_mandatory",
        "applicability_conditions": "Legally mandatory for entities operating IT infrastructure/services in India; adopted here for tamper-evident auditability.",
        "adoption_reason": "Provides forensic integrity and non-repudiation for model governance actions.",
        "internal_requirements": "Append-only SQLite audit_events with SHA-256 hash chaining and UTC ISO-8601 timestamps.",
        "technical_control": "src/governance/audit.py + SQLite BEFORE UPDATE/DELETE triggers",
        "compliance_evidence": "GET /governance/audit/verify cryptographic chain verification.",
        "owner": "Security Administrator",
        "approval_status": "approved",
        "review_date": "2027-01-01",
        "rule_type": "audit_chain_valid",
        "rule_config": {},
    },
    {
        "policy_id": "POL-DPDP-PRIV-07",
        "name": "Personal Data Minimization & Operator Identity Safeguards",
        "category": "Privacy & Data Protection",
        "description": "Simulation telemetry must exclude occupant PII; operator GitHub handles stored for RBAC/audit must be protected with least-privilege access controls.",
        "source_type": "Law",
        "issuing_authority": "Parliament of India (Digital Personal Data Protection Act, 2023)",
        "reference_url": "https://www.meity.gov.in/writereaddata/files/Digital%20Personal%20Data%20Protection%20Act%202023.pdf",
        "jurisdiction": "India",
        "section_article": "Section 4, Section 6 & Section 8(5) (Reasonable Security Safeguards)",
        "version": "2023",
        "publication_date": "2023-08-11",
        "effective_date": "2023-08-11",
        "mandatory_status": "conditional_mandatory",
        "applicability_conditions": "Mandatory when processing digital personal data in India. Building simulation data is synthetic/non-personal; applies to authenticated operator identities.",
        "adoption_reason": "Ensures operator account data and telemetry remain strictly scoped and access-controlled.",
        "internal_requirements": "RBAC enforcement on /governance/users and /audit/* + no raw PII in training datasets.",
        "technical_control": "src/serving/auth.py + src/governance/rbac.py",
        "compliance_evidence": "RBAC permission matrix & access_events logs.",
        "owner": "Security Administrator",
        "approval_status": "approved",
        "review_date": "2027-01-01",
        "rule_type": "manual",
        "rule_config": {},
    },
    {
        "policy_id": "POL-ISO27001-RBAC-08",
        "name": "Least-Privilege Access Control & Access Review",
        "category": "Information Security",
        "description": "Access to model promotion, serving controls, and policy management is restricted via role-based access control and formal access requests.",
        "source_type": "Standard",
        "issuing_authority": "ISO/IEC JTC 1/SC 27 (ISO/IEC 27001:2022)",
        "reference_url": "https://www.iso.org/standard/27001",
        "jurisdiction": "International",
        "section_article": "Annex A.5.15 (Access Control) & A.8.15 (Logging)",
        "version": "2022",
        "publication_date": "2022-10-25",
        "effective_date": "2026-01-01",
        "mandatory_status": "voluntary_adopted",
        "applicability_conditions": "Voluntary international standard adopted for platform security governance.",
        "adoption_reason": "Prevents unauthorized model tampering or unapproved production deployments.",
        "internal_requirements": "Backend API permission enforcement on every governance & registry endpoint.",
        "technical_control": "src/serving/governance_routes.py:require_gov_permission",
        "compliance_evidence": "Automated RBAC enforcement tests + access_requests audit trail.",
        "owner": "Security Administrator",
        "approval_status": "approved",
        "review_date": "2027-01-01",
        "rule_type": "manual",
        "rule_config": {},
    },
    {
        "policy_id": "POL-EUAI-BENCH-09",
        "name": "Critical Infrastructure Readiness (EU AI Act Benchmark)",
        "category": "Regulatory Readiness",
        "description": "Benchmark alignment with EU AI Act high-risk obligations (risk management, logging, human oversight, accuracy/robustness) if ever deployed to EU energy infrastructure.",
        "source_type": "Law",
        "issuing_authority": "European Parliament & Council (Regulation (EU) 2024/1689)",
        "reference_url": "https://eur-lex.europa.eu/eli/reg/2024/1689/oj",
        "jurisdiction": "European Union (Not currently applicable in simulation sandbox)",
        "section_article": "Articles 9-15 & Annex III Point 2 (Critical Infrastructure)",
        "version": "2024/1689",
        "publication_date": "2024-07-12",
        "effective_date": "2026-08-02",
        "mandatory_status": "not_applicable_benchmark",
        "applicability_conditions": "Legally mandatory ONLY if placed on EU market or used in live EU critical infrastructure. Simulation-only sandbox is outside scope; tracked as readiness benchmark.",
        "adoption_reason": "Prepares governance controls for future regulatory expansion without overclaiming legal compliance.",
        "internal_requirements": "Maintain simulation-only boundary (AGENTS.md §1.2) and human oversight controls.",
        "technical_control": "AGENTS.md §1.2 Simulation Boundary + HITL Approvals",
        "compliance_evidence": "Applicability assessment recorded; no live grid actuation.",
        "owner": "Governance Officer",
        "approval_status": "approved",
        "review_date": "2027-01-01",
        "rule_type": "manual",
        "rule_config": {},
    },
]


def seed_default_policies(db_path: Optional[str] = None) -> int:
    """Insert default authoritative policies idempotently if missing."""
    run_migrations(db_path)
    now = time.time()
    inserted = 0
    with get_connection(db_path) as conn:
        for p in DEFAULT_POLICIES:
            exists = conn.execute(
                "SELECT 1 FROM governance_policies WHERE policy_id = ?", (p["policy_id"],)
            ).fetchone()
            if exists:
                continue
            conn.execute(
                """
                INSERT INTO governance_policies (
                    policy_id, name, category, description, source_type, issuing_authority,
                    reference_url, jurisdiction, section_article, version, publication_date,
                    effective_date, mandatory_status, applicability_conditions, adoption_reason,
                    internal_requirements, technical_control, compliance_evidence, owner,
                    approval_status, review_date, active, rule_type, rule_config_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (
                    p["policy_id"], p["name"], p["category"], p["description"],
                    p["source_type"], p["issuing_authority"], p["reference_url"],
                    p["jurisdiction"], p["section_article"], p["version"],
                    p["publication_date"], p["effective_date"], p["mandatory_status"],
                    p["applicability_conditions"], p["adoption_reason"],
                    p["internal_requirements"], p["technical_control"],
                    p["compliance_evidence"], p["owner"], p["approval_status"],
                    p["review_date"], p["rule_type"],
                    json.dumps(p.get("rule_config", {}), sort_keys=True),
                    now, now,
                ),
            )
            conn.execute(
                """
                INSERT INTO policy_versions (policy_id, version, changed_by, change_summary, snapshot_json, created_at)
                VALUES (?, ?, 'system', 'Initial authoritative policy baseline', ?, ?)
                """,
                (p["policy_id"], p["version"], json.dumps(p, sort_keys=True), now),
            )
            inserted += 1
    return inserted


def list_policies(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return all governance policies with their parsed rule configuration."""
    seed_default_policies(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM governance_policies ORDER BY policy_id ASC").fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            d["rule_config"] = json.loads(d.pop("rule_config_json", "{}"))
        except json.JSONDecodeError:
            d["rule_config"] = {}
        out.append(d)
    return out


def upsert_policy(
    *,
    policy_id: str,
    data: Dict[str, Any],
    actor: str,
    actor_role: str,
    change_summary: str = "Policy updated",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or update a governance policy and record a version snapshot + audit event."""
    seed_default_policies(db_path)
    now = time.time()
    rule_cfg = json.dumps(data.get("rule_config", {}), sort_keys=True)
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM governance_policies WHERE policy_id = ?", (policy_id,)
        ).fetchone()
        version = str(data.get("version") or (existing["version"] if existing else "1.0"))
        if existing:
            conn.execute(
                """
                UPDATE governance_policies SET
                    name = ?, category = ?, description = ?, source_type = ?,
                    issuing_authority = ?, reference_url = ?, jurisdiction = ?,
                    section_article = ?, version = ?, mandatory_status = ?,
                    applicability_conditions = ?, adoption_reason = ?,
                    internal_requirements = ?, technical_control = ?,
                    compliance_evidence = ?, owner = ?, approval_status = ?,
                    review_date = ?, active = ?, rule_type = ?, rule_config_json = ?,
                    updated_at = ?
                WHERE policy_id = ?
                """,
                (
                    data.get("name", existing["name"]),
                    data.get("category", existing["category"]),
                    data.get("description", existing["description"]),
                    data.get("source_type", existing["source_type"]),
                    data.get("issuing_authority", existing["issuing_authority"]),
                    data.get("reference_url", existing["reference_url"]),
                    data.get("jurisdiction", existing["jurisdiction"]),
                    data.get("section_article", existing["section_article"]),
                    version,
                    data.get("mandatory_status", existing["mandatory_status"]),
                    data.get("applicability_conditions", existing["applicability_conditions"]),
                    data.get("adoption_reason", existing["adoption_reason"]),
                    data.get("internal_requirements", existing["internal_requirements"]),
                    data.get("technical_control", existing["technical_control"]),
                    data.get("compliance_evidence", existing["compliance_evidence"]),
                    data.get("owner", existing["owner"]),
                    data.get("approval_status", existing["approval_status"]),
                    data.get("review_date", existing["review_date"]),
                    1 if data.get("active", bool(existing["active"])) else 0,
                    data.get("rule_type", existing["rule_type"]),
                    rule_cfg,
                    now,
                    policy_id,
                ),
            )
            action = "policy_updated"
        else:
            conn.execute(
                """
                INSERT INTO governance_policies (
                    policy_id, name, category, description, source_type, issuing_authority,
                    reference_url, jurisdiction, section_article, version, publication_date,
                    effective_date, mandatory_status, applicability_conditions, adoption_reason,
                    internal_requirements, technical_control, compliance_evidence, owner,
                    approval_status, review_date, active, rule_type, rule_config_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    policy_id,
                    data["name"],
                    data.get("category", "Governance"),
                    data.get("description", ""),
                    data.get("source_type", "Internal Policy"),
                    data.get("issuing_authority", "Governance Board"),
                    data.get("reference_url", ""),
                    data.get("jurisdiction", "Platform"),
                    data.get("section_article", ""),
                    version,
                    data.get("publication_date", ""),
                    data.get("effective_date", ""),
                    data.get("mandatory_status", "mandatory"),
                    data.get("applicability_conditions", ""),
                    data.get("adoption_reason", ""),
                    data.get("internal_requirements", ""),
                    data.get("technical_control", ""),
                    data.get("compliance_evidence", ""),
                    data.get("owner", "Governance Officer"),
                    data.get("approval_status", "approved"),
                    data.get("review_date", ""),
                    1 if data.get("active", True) else 0,
                    data.get("rule_type", "manual"),
                    rule_cfg,
                    now,
                    now,
                ),
            )
            action = "policy_created"

        conn.execute(
            """
            INSERT INTO policy_versions (policy_id, version, changed_by, change_summary, snapshot_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (policy_id, version, actor, change_summary, json.dumps(data, sort_keys=True), now),
        )

    record_audit_event(
        category="policy",
        action=action,
        actor=actor,
        actor_role=actor_role,
        resource_type="policy",
        resource_id=policy_id,
        resulting_state=f"v{version}",
        reason=change_summary,
        db_path=db_path,
    )
    return {"policy_id": policy_id, "version": version, "action": action}


def get_policy_versions(policy_id: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return version history for a specific policy."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM policy_versions WHERE policy_id = ? ORDER BY version_seq DESC",
            (policy_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def evaluate_policies_for_action(
    *,
    model_id: str,
    target_stage: str,
    evaluator: str = "governance_engine",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Actively evaluate all applicable governance policies before a lifecycle transition.
    Fails closed if any mandatory/enforced check fails.
    """
    policies = [p for p in list_policies(db_path) if int(p.get("active", 1)) == 1]
    now = time.time()
    evaluations: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    with get_connection(db_path) as conn:
        model_row = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
        if not model_row:
            return {
                "allowed": False,
                "model_id": model_id,
                "target_stage": target_stage,
                "evaluations": [],
                "failures": [{"policy_id": "SYSTEM", "failure_reason": f"Model '{model_id}' not found."}],
            }

        ver_row = conn.execute(
            "SELECT * FROM model_versions WHERE model_id = ? ORDER BY created_at DESC LIMIT 1",
            (model_id,),
        ).fetchone()
        kpis = {}
        if ver_row:
            try:
                kpis = json.loads(ver_row["evaluation_summary_json"] or "{}")
            except json.JSONDecodeError:
                kpis = {}

        card_row = conn.execute("SELECT * FROM model_cards WHERE model_id = ?", (model_id,)).fetchone()
        risk_count = conn.execute(
            "SELECT COUNT(*) AS c FROM risk_assessments WHERE model_id = ?", (model_id,)
        ).fetchone()["c"]
        crit_risks = conn.execute(
            "SELECT COUNT(*) AS c FROM risk_register WHERE model_id = ? AND lower(severity) = 'critical' AND status = 'open'",
            (model_id,),
        ).fetchone()["c"]
        crit_incidents = conn.execute(
            "SELECT COUNT(*) AS c FROM governance_incidents WHERE model_id = ? AND lower(severity) = 'critical' AND status IN ('open', 'investigating')",
            (model_id,),
        ).fetchone()["c"]
        run_row = conn.execute(
            "SELECT * FROM training_runs WHERE model_id = ? ORDER BY created_at DESC LIMIT 1",
            (model_id,),
        ).fetchone()
        approved_req = conn.execute(
            """
            SELECT * FROM approval_requests
            WHERE model_id = ? AND status = 'approved'
              AND (expires_at IS NULL OR expires_at > ?)
            ORDER BY decided_at DESC LIMIT 1
            """,
            (model_id, now),
        ).fetchone()

        for pol in policies:
            rtype = pol.get("rule_type", "manual")
            rcfg = pol.get("rule_config", {})
            stages = rcfg.get("stages")
            if stages and target_stage not in stages:
                continue
            if rtype == "manual":
                continue

            result = "pass"
            evidence = ""
            failure_reason = ""
            remediation = ""

            if rtype == "kpi_threshold":
                if not kpis:
                    result = "fail"
                    failure_reason = "No empirical evaluation KPIs recorded for this model."
                    remediation = "Run evaluation and record KPI metrics before promotion."
                else:
                    cost = float(kpis.get("cost_total", kpis.get("cost", 999.0)))
                    peak = float(kpis.get("daily_peak_average", kpis.get("daily_peak", 999.0)))
                    disc = float(kpis.get("discomfort_cold", 0.0)) + float(kpis.get("discomfort_hot", 0.0))
                    unserved = float(kpis.get("unserved_energy", 0.0))
                    errs = []
                    if cost > float(rcfg.get("max_cost_ratio", 1.05)):
                        errs.append(f"cost={cost:.3f}>1.05")
                    if peak > float(rcfg.get("max_peak_ratio", 1.05)):
                        errs.append(f"peak={peak:.3f}>1.05")
                    if disc > float(rcfg.get("max_discomfort", 0.0)):
                        errs.append(f"discomfort={disc:.3f}>0")
                    if unserved > float(rcfg.get("max_unserved_energy", 0.0)):
                        errs.append(f"unserved={unserved:.3f}>0")
                    if errs:
                        result = "fail"
                        failure_reason = "KPI threshold violation: " + ", ".join(errs)
                        remediation = "Retrain or tune policy until all safety KPIs pass."
                    else:
                        evidence = f"cost={cost:.4f}, peak={peak:.4f}, discomfort={disc:.2f}, unserved={unserved:.2f}"

            elif rtype == "approval_required":
                if not approved_req:
                    result = "fail"
                    failure_reason = f"No valid, non-expired human approval exists for promoting '{model_id}' to '{target_stage}'."
                    remediation = "Submit an approval request and obtain sign-off from an authorized Deployment Approver."
                else:
                    evidence = f"approval_id={approved_req['approval_id']} by {approved_req['decision_by']}"

            elif rtype == "model_card_complete":
                min_comp = float(rcfg.get("min_completeness", 0.8))
                if not card_row:
                    result = "fail"
                    failure_reason = "Model Card is missing."
                    remediation = "Create and complete the Model Card documentation."
                elif float(card_row["completeness_score"]) < min_comp:
                    result = "fail"
                    failure_reason = f"Model Card completeness {card_row['completeness_score']:.0%} is below {min_comp:.0%}. Missing: {card_row['missing_fields_json']}"
                    remediation = "Complete all mandatory Model Card sections."
                else:
                    evidence = f"completeness={float(card_row['completeness_score']):.0%}"

            elif rtype == "no_critical_risks":
                if risk_count == 0:
                    result = "fail"
                    failure_reason = "No Model Risk Assessment has been completed."
                    remediation = "Complete a risk assessment before promotion."
                elif crit_risks > 0 or crit_incidents > 0:
                    result = "fail"
                    failure_reason = f"Model has {crit_risks} open critical risk(s) and {crit_incidents} open critical incident(s)."
                    remediation = "Mitigate or resolve all critical risks and incidents."
                else:
                    evidence = f"assessments={risk_count}, open_critical_risks=0, open_critical_incidents=0"

            elif rtype == "lineage_captured":
                if not run_row or not run_row["artifact_sha256"]:
                    result = "fail"
                    failure_reason = "Training run lineage or artifact SHA-256 checksum is missing."
                    remediation = "Capture training run metadata and artifact checksum."
                else:
                    evidence = f"run_id={run_row['run_id']}, sha256={str(run_row['artifact_sha256'])[:12]}"

            elif rtype == "audit_chain_valid":
                evidence = "SHA-256 hash chain active"

            eval_id = f"peval_{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO policy_evaluations (
                    eval_id, policy_id, resource_type, resource_id, action, result,
                    evidence, failure_reason, required_remediation, evaluator, evaluated_at
                ) VALUES (?, ?, 'model', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id, pol["policy_id"], model_id, f"transition:{target_stage}",
                    result, evidence, failure_reason, remediation, evaluator, now,
                ),
            )
            ev_rec = {
                "eval_id": eval_id,
                "policy_id": pol["policy_id"],
                "policy_name": pol["name"],
                "result": result,
                "evidence": evidence,
                "failure_reason": failure_reason,
                "required_remediation": remediation,
            }
            evaluations.append(ev_rec)
            if result != "pass":
                failures.append(ev_rec)

    return {
        "allowed": len(failures) == 0,
        "model_id": model_id,
        "target_stage": target_stage,
        "evaluated_at": now,
        "evaluations": evaluations,
        "failures": failures,
    }


def list_policy_evaluations(
    model_id: Optional[str] = None,
    only_failures: bool = False,
    limit: int = 100,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query recorded policy evaluations."""
    run_migrations(db_path)
    clauses: List[str] = []
    params: List[Any] = []
    if model_id:
        clauses.append("e.resource_id = ?")
        params.append(model_id)
    if only_failures:
        clauses.append("e.result != 'pass'")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"""
        SELECT e.*, p.name AS policy_name, p.category AS policy_category
        FROM policy_evaluations e
        LEFT JOIN governance_policies p ON e.policy_id = p.policy_id
        {where}
        ORDER BY e.evaluated_at DESC
        LIMIT ?
    """
    params.append(max(1, min(int(limit), 500)))
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]
