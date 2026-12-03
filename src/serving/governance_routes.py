"""
FastAPI Governance Router (``/governance/*``) exposing persistent, enforceable,
auditable MLOps governance APIs with backend RBAC enforcement.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.governance import audit as gov_audit
from src.governance import lineage as gov_lineage
from src.governance import policies as gov_policies
from src.governance import rbac as gov_rbac
from src.governance import service as gov_service
from src.governance import wandb_sync as gov_wandb
from src.serving.auth import AuthUser, require_permission


def _actor_handle(user: Optional[AuthUser]) -> str:
    return user.handle if user is not None else "sandbox_admin"


def _actor_role(user: Optional[AuthUser]) -> str:
    return user.role if user is not None else "platform_admin"


# ── Pydantic Request Models ─────────────────────────────────────────────────────

class RegisterModelRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str = Field(..., min_length=2, max_length=100)
    name: str = Field(..., min_length=2, max_length=160)
    version: str = "1.0.0"
    owner: str = "@Dilraj07"
    team: str = "Energy ML Team"
    architecture: str = "SAC"
    framework: str = "Stable-Baselines3 2.0.0 / PyTorch"
    risk_tier: str = "medium"
    artifact_path: str = ""
    dataset_ref: str = "MultiAssetConditionedEnv (configs/descriptors/*.yaml)"
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    random_seeds: List[int] = Field(default_factory=list)
    evaluation_summary: Dict[str, Any] = Field(default_factory=dict)


class TransitionStageRequest(BaseModel):
    target_stage: str
    reason: str = ""
    approval_ref: Optional[str] = None


class RetireModelRequest(BaseModel):
    reason: str = Field(..., min_length=3)


class CaptureRunRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str
    experiment_id: str = ""
    dataset_ref: str = "MultiAssetConditionedEnv"
    dataset_version: str = "v3"
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    random_seeds: List[int] = Field(default_factory=list)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    artifact_path: str = ""


class UpsertUserRequest(BaseModel):
    handle: str
    display_name: str = ""
    role: str
    team: str = "Energy ML Team"


class GrantPermissionRequest(BaseModel):
    user_handle: str
    resource_type: str = "model"
    resource_id: str
    permission: str


class AccessRequestCreate(BaseModel):
    requested_role: str
    justification: str = Field(..., min_length=3)
    resource_type: str = "platform"
    resource_id: str = "*"


class AccessRequestReview(BaseModel):
    decision: str
    comment: str = ""


class UpsertRaciRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str = "*"
    stage: str
    responsible: str
    accountable: str
    consulted: str = ""
    informed: str = ""
    due_at: Optional[float] = None
    completed: bool = False


class UpsertPolicyRequest(BaseModel):
    policy_id: str
    name: str
    category: str = "Governance"
    description: str = ""
    source_type: str = "Internal Policy"
    issuing_authority: str = "EnergyRL Governance Board"
    reference_url: str = ""
    jurisdiction: str = "Platform"
    section_article: str = ""
    version: str = "1.0"
    mandatory_status: str = "mandatory"
    applicability_conditions: str = ""
    adoption_reason: str = ""
    internal_requirements: str = ""
    technical_control: str = ""
    compliance_evidence: str = ""
    owner: str = "Governance Officer"
    approval_status: str = "approved"
    review_date: str = ""
    active: bool = True
    rule_type: str = "manual"
    rule_config: Dict[str, Any] = Field(default_factory=dict)
    change_summary: str = "Policy updated"


class SubmitApprovalRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str
    requested_action: str = "promote_to_production"
    justification: str = Field(..., min_length=3)
    required_approver_role: str = "deployment_approver"
    assigned_approver: Optional[str] = None


class ApprovalActionRequest(BaseModel):
    action: str
    comments: str = ""
    escalate_to: Optional[str] = None


class RiskAssessmentRequest(BaseModel):
    overall_tier: str
    purpose_and_use: str = ""
    incorrect_prediction_impact: str = ""
    data_sensitivity: str = "internal"
    privacy_risk: str = ""
    fairness_bias_notes: str = ""
    explainability_notes: str = ""
    security_vulnerabilities: str = ""
    robustness_notes: str = ""
    data_quality_notes: str = ""
    operational_risks: str = ""
    regulatory_applicability: str = ""


class RiskItemRequest(BaseModel):
    description: str = Field(..., min_length=3)
    severity: str
    likelihood: str
    impact: str
    risk_owner: str
    mitigation: str = ""
    evidence: str = ""


class RiskItemUpdateRequest(BaseModel):
    status: str
    mitigation: Optional[str] = None
    evidence: Optional[str] = None


class ModelCardRequest(BaseModel):
    description: str = ""
    intended_use: str = ""
    out_of_scope_use: str = ""
    training_data: str = ""
    evaluation_datasets: str = ""
    performance_metrics: Dict[str, Any] = Field(default_factory=dict)
    limitations: str = ""
    known_biases: str = ""
    ethical_considerations: str = ""
    security_considerations: str = ""
    deployment_constraints: str = ""
    owner: str = ""
    approval_status: str = "unapproved"


class CreateIncidentRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    incident_type: str
    severity: str = "medium"
    title: str = Field(..., min_length=3)
    description: str = Field(..., min_length=3)
    model_id: Optional[str] = None
    model_version: Optional[str] = None
    policy_id: Optional[str] = None
    assigned_to: Optional[str] = None


class UpdateIncidentRequest(BaseModel):
    status: str
    assigned_to: Optional[str] = None
    remediation_notes: str = ""


def build_governance_router(get_policy_snapshot: Callable[[], tuple[Any, Dict[str, Any]]]) -> APIRouter:
    """Create the ``/governance`` FastAPI router."""
    router = APIRouter(prefix="/governance", tags=["governance"])

    # ── 1. Central Governance Overview ──────────────────────────────────────────
    @router.get("/overview")
    async def overview(user: Optional[AuthUser] = Depends(require_permission("view_governance"))) -> Dict[str, Any]:
        return gov_service.get_dashboard_overview()

    @router.get("/policy-explainability")
    def policy_explainability(
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        """Explain the active policy's requested actions on a residential battery replay."""
        from src.serving.governance_explain import explain_battery_policy

        model, model_info = get_policy_snapshot()
        if model is None:
            raise HTTPException(status_code=503, detail="No active policy is loaded.")
        try:
            return {"model_id": model_info.get("model_id"), **explain_battery_policy(model)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # ── 2. Model Identity, Registry & Lifecycle History ─────────────────────────
    @router.get("/models")
    async def list_models(user: Optional[AuthUser] = Depends(require_permission("view_governance"))) -> Dict[str, Any]:
        gov_service.bootstrap_governance()
        return {"models": gov_service.list_models()}

    @router.post("/models")
    async def register_model(
        req: RegisterModelRequest,
        user: Optional[AuthUser] = Depends(require_permission("register_models")),
    ) -> Dict[str, Any]:
        try:
            return gov_service.register_model(
                model_id=req.model_id,
                name=req.name,
                version=req.version,
                owner=req.owner,
                team=req.team,
                creator=_actor_handle(user),
                architecture=req.architecture,
                framework=req.framework,
                risk_tier=req.risk_tier,
                artifact_path=req.artifact_path,
                dataset_ref=req.dataset_ref,
                hyperparameters=req.hyperparameters,
                random_seeds=req.random_seeds,
                evaluation_summary=req.evaluation_summary,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/models/{model_id}/history")
    async def model_history(
        model_id: str,
        user: Optional[AuthUser] = Depends(require_permission("view_governance", "model", "model_id")),
    ) -> Dict[str, Any]:
        gov_service.bootstrap_governance()
        try:
            return gov_service.get_model_history(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @router.post("/models/{model_id}/transition")
    async def transition_stage(
        model_id: str,
        req: TransitionStageRequest,
        user: Optional[AuthUser] = Depends(require_permission("deploy_models", "model", "model_id")),
    ) -> Dict[str, Any]:
        try:
            res = gov_service.transition_model_stage(
                model_id=model_id,
                target_stage=req.target_stage,
                actor=_actor_handle(user),
                actor_role=_actor_role(user),
                reason=req.reason,
                approval_ref=req.approval_ref,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not res.get("allowed"):
            raise HTTPException(status_code=403, detail={"message": "Governance policy check failed", "failures": res.get("failures", [])})
        return res

    @router.post("/models/{model_id}/retire")
    async def retire_model(
        model_id: str,
        req: RetireModelRequest,
        user: Optional[AuthUser] = Depends(require_permission("deploy_models", "model", "model_id")),
    ) -> Dict[str, Any]:
        try:
            res = gov_service.retire_model(
                model_id=model_id,
                actor=_actor_handle(user),
                actor_role=_actor_role(user),
                reason=req.reason,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        if not res.get("allowed"):
            raise HTTPException(status_code=403, detail={"message": "Retirement blocked by policy", "failures": res.get("failures", [])})
        return res

    # ── 3. Tamper-Evident Audit Trail ───────────────────────────────────────────
    @router.get("/audit")
    async def audit_events(
        category: str = "all",
        model_id: Optional[str] = None,
        actor: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 200,
        user: Optional[AuthUser] = Depends(require_permission("view_audit")),
    ) -> Dict[str, Any]:
        events = gov_audit.query_audit_events(
            category=category, model_id=model_id, actor=actor, search=search, limit=limit
        )
        return {"events": events, "count": len(events)}

    @router.get("/audit/verify")
    async def verify_audit(user: Optional[AuthUser] = Depends(require_permission("verify_audit"))) -> Dict[str, Any]:
        return gov_audit.verify_audit_chain()

    # ── 4. Reproducibility & Lineage ────────────────────────────────────────────
    @router.get("/lineage/{model_id}")
    async def get_lineage(
        model_id: str,
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        gov_service.bootstrap_governance()
        return gov_lineage.get_model_lineage(model_id)

    @router.post("/lineage/capture")
    async def capture_lineage(
        req: CaptureRunRequest,
        user: Optional[AuthUser] = Depends(require_permission("train_models")),
    ) -> Dict[str, Any]:
        try:
            return gov_lineage.capture_training_run(
                model_id=req.model_id,
                experiment_id=req.experiment_id,
                dataset_ref=req.dataset_ref,
                dataset_version=req.dataset_version,
                hyperparameters=req.hyperparameters,
                random_seeds=req.random_seeds,
                metrics=req.metrics,
                artifact_path=req.artifact_path,
                started_by=_actor_handle(user),
                actor_role=_actor_role(user),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/lineage/compare/{model_a}/{model_b}")
    async def compare_lineage(
        model_a: str,
        model_b: str,
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        gov_service.bootstrap_governance()
        return gov_lineage.compare_models_lineage(model_a, model_b)

    # ── 5. RBAC, Users, Resource Permissions & Access Requests ──────────────────
    @router.get("/rbac/matrix")
    async def rbac_matrix(user: Optional[AuthUser] = Depends(require_permission("view_governance"))) -> Dict[str, Any]:
        return {
            "roles": gov_rbac.CANONICAL_ROLES,
            "permissions": sorted(gov_rbac.ALL_PERMISSIONS),
            "matrix": {r: sorted(gov_rbac.ROLE_PERMISSIONS[r]) for r in gov_rbac.CANONICAL_ROLES},
        }

    @router.get("/users")
    async def list_users(user: Optional[AuthUser] = Depends(require_permission("manage_users"))) -> Dict[str, Any]:
        return {"users": gov_rbac.list_users()}

    @router.post("/users")
    async def upsert_user(
        req: UpsertUserRequest,
        user: Optional[AuthUser] = Depends(require_permission("manage_users")),
    ) -> Dict[str, Any]:
        try:
            return gov_rbac.upsert_user(
                handle=req.handle,
                display_name=req.display_name,
                role=req.role,
                team=req.team,
                actor=_actor_handle(user),
                actor_role=_actor_role(user),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/permissions")
    async def list_perms(user: Optional[AuthUser] = Depends(require_permission("manage_permissions"))) -> Dict[str, Any]:
        return {"permissions": gov_rbac.list_resource_permissions()}

    @router.post("/permissions/grant")
    async def grant_perm(
        req: GrantPermissionRequest,
        user: Optional[AuthUser] = Depends(require_permission("manage_permissions")),
    ) -> Dict[str, Any]:
        try:
            return gov_rbac.grant_resource_permission(
                user_handle=req.user_handle,
                resource_type=req.resource_type,
                resource_id=req.resource_id,
                permission=req.permission,
                granted_by=_actor_handle(user),
                actor_role=_actor_role(user),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/permissions/{perm_id}/revoke")
    async def revoke_perm(
        perm_id: str,
        user: Optional[AuthUser] = Depends(require_permission("manage_permissions")),
    ) -> Dict[str, Any]:
        try:
            return gov_rbac.revoke_resource_permission(
                perm_id=perm_id,
                revoked_by=_actor_handle(user),
                actor_role=_actor_role(user),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @router.get("/access-requests")
    async def list_access_reqs(user: Optional[AuthUser] = Depends(require_permission("view_governance"))) -> Dict[str, Any]:
        return {"requests": gov_rbac.list_access_requests()}

    @router.post("/access-requests")
    async def create_access_req(
        req: AccessRequestCreate,
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        try:
            return gov_rbac.submit_access_request(
                requester_handle=_actor_handle(user),
                requested_role=req.requested_role,
                justification=req.justification,
                resource_type=req.resource_type,
                resource_id=req.resource_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/access-requests/{request_id}/review")
    async def review_access_req(
        request_id: str,
        req: AccessRequestReview,
        user: Optional[AuthUser] = Depends(require_permission("manage_permissions")),
    ) -> Dict[str, Any]:
        try:
            return gov_rbac.review_access_request(
                request_id=request_id,
                decision=req.decision,
                reviewer=_actor_handle(user),
                reviewer_role=_actor_role(user),
                comment=req.comment,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ── 6. RACI Matrix ──────────────────────────────────────────────────────────
    @router.get("/raci")
    async def get_raci(
        model_id: Optional[str] = None,
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        gov_service.bootstrap_governance()
        return gov_service.list_raci(model_id=model_id)

    @router.post("/raci")
    async def upsert_raci(
        req: UpsertRaciRequest,
        user: Optional[AuthUser] = Depends(require_permission("manage_raci")),
    ) -> Dict[str, Any]:
        try:
            return gov_service.upsert_raci_assignment(
                model_id=req.model_id,
                stage=req.stage,
                responsible=req.responsible,
                accountable=req.accountable,
                consulted=req.consulted,
                informed=req.informed,
                due_at=req.due_at,
                completed=req.completed,
                actor=_actor_handle(user),
                actor_role=_actor_role(user),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ── 7. Policies & Enforcement Engine ────────────────────────────────────────
    @router.get("/policies")
    async def list_policies(user: Optional[AuthUser] = Depends(require_permission("view_governance"))) -> Dict[str, Any]:
        return {"policies": gov_policies.list_policies()}

    @router.post("/policies")
    async def upsert_policy(
        req: UpsertPolicyRequest,
        user: Optional[AuthUser] = Depends(require_permission("manage_policies")),
    ) -> Dict[str, Any]:
        return gov_policies.upsert_policy(
            policy_id=req.policy_id,
            data=req.model_dump(exclude={"policy_id", "change_summary"}),
            actor=_actor_handle(user),
            actor_role=_actor_role(user),
            change_summary=req.change_summary,
        )

    @router.get("/policies/{policy_id}/versions")
    async def policy_versions(
        policy_id: str,
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        return {"versions": gov_policies.get_policy_versions(policy_id)}

    @router.get("/violations")
    async def list_violations(
        model_id: Optional[str] = None,
        only_failures: bool = True,
        limit: int = 100,
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        return {
            "evaluations": gov_policies.list_policy_evaluations(
                model_id=model_id, only_failures=only_failures, limit=limit
            )
        }

    # ── 8. HITL Approval Workflows ──────────────────────────────────────────────
    @router.get("/approvals")
    async def list_approvals(
        status: str = "all",
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        return {"approvals": gov_service.list_approval_requests(status=status)}

    @router.post("/approvals")
    async def submit_approval(
        req: SubmitApprovalRequest,
        user: Optional[AuthUser] = Depends(require_permission("register_models")),
    ) -> Dict[str, Any]:
        try:
            return gov_service.submit_approval_request(
                model_id=req.model_id,
                requested_action=req.requested_action,
                requester=_actor_handle(user),
                requester_role=_actor_role(user),
                justification=req.justification,
                required_approver_role=req.required_approver_role,
                assigned_approver=req.assigned_approver,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @router.post("/approvals/{approval_id}/action")
    async def approval_action(
        approval_id: str,
        req: ApprovalActionRequest,
        user: Optional[AuthUser] = Depends(require_permission("approve_models")),
    ) -> Dict[str, Any]:
        try:
            return gov_service.act_on_approval_request(
                approval_id=approval_id,
                action=req.action,
                actor=_actor_handle(user),
                actor_role=_actor_role(user),
                comments=req.comments,
                escalate_to=req.escalate_to,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ── 9. Risk Management & Risk Register ──────────────────────────────────────
    @router.get("/risks")
    async def get_risks(
        model_id: Optional[str] = None,
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        return gov_service.list_risks(model_id=model_id)

    @router.post("/risks/{model_id}/assess")
    async def assess_risk(
        model_id: str,
        req: RiskAssessmentRequest,
        user: Optional[AuthUser] = Depends(require_permission("assess_risk")),
    ) -> Dict[str, Any]:
        try:
            return gov_service.submit_risk_assessment(
                model_id=model_id,
                overall_tier=req.overall_tier,
                fields=req.model_dump(exclude={"overall_tier"}),
                actor=_actor_handle(user),
                actor_role=_actor_role(user),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/risks/{model_id}/items")
    async def add_risk(
        model_id: str,
        req: RiskItemRequest,
        user: Optional[AuthUser] = Depends(require_permission("assess_risk")),
    ) -> Dict[str, Any]:
        return gov_service.add_risk_item(
            model_id=model_id,
            description=req.description,
            severity=req.severity,
            likelihood=req.likelihood,
            impact=req.impact,
            risk_owner=req.risk_owner,
            mitigation=req.mitigation,
            evidence=req.evidence,
            actor=_actor_handle(user),
            actor_role=_actor_role(user),
        )

    @router.post("/risks/items/{risk_id}")
    async def update_risk(
        risk_id: str,
        req: RiskItemUpdateRequest,
        user: Optional[AuthUser] = Depends(require_permission("assess_risk")),
    ) -> Dict[str, Any]:
        try:
            return gov_service.update_risk_item(
                risk_id=risk_id,
                status=req.status,
                mitigation=req.mitigation,
                evidence=req.evidence,
                actor=_actor_handle(user),
                actor_role=_actor_role(user),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ── 10. Model Cards & Documentation ─────────────────────────────────────────
    @router.get("/cards")
    async def get_cards(user: Optional[AuthUser] = Depends(require_permission("view_governance"))) -> Dict[str, Any]:
        gov_service.bootstrap_governance()
        return {"cards": gov_service.list_model_cards()}

    @router.post("/cards/{model_id}")
    async def upsert_card(
        model_id: str,
        req: ModelCardRequest,
        user: Optional[AuthUser] = Depends(require_permission("manage_model_cards")),
    ) -> Dict[str, Any]:
        try:
            return gov_service.upsert_model_card(
                model_id=model_id,
                card_data=req.model_dump(),
                actor=_actor_handle(user),
                actor_role=_actor_role(user),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ── 11. Monitoring, Drift & Governance Incidents ────────────────────────────
    @router.get("/incidents")
    async def get_incidents(
        status: str = "all",
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        return {"incidents": gov_service.list_incidents(status=status)}

    @router.post("/incidents")
    async def create_incident(
        req: CreateIncidentRequest,
        user: Optional[AuthUser] = Depends(require_permission("manage_incidents")),
    ) -> Dict[str, Any]:
        return gov_service.create_incident(
            incident_type=req.incident_type,
            severity=req.severity,
            title=req.title,
            description=req.description,
            model_id=req.model_id,
            model_version=req.model_version,
            policy_id=req.policy_id,
            assigned_to=req.assigned_to,
            actor=_actor_handle(user),
            actor_role=_actor_role(user),
        )

    @router.post("/incidents/{incident_id}")
    async def update_incident(
        incident_id: str,
        req: UpdateIncidentRequest,
        user: Optional[AuthUser] = Depends(require_permission("manage_incidents")),
    ) -> Dict[str, Any]:
        try:
            return gov_service.update_incident(
                incident_id=incident_id,
                status=req.status,
                assigned_to=req.assigned_to,
                remediation_notes=req.remediation_notes,
                actor=_actor_handle(user),
                actor_role=_actor_role(user),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ── 12. W&B Governance Sync ─────────────────────────────────────────────────
    @router.get("/wandb/status")
    async def wandb_status(user: Optional[AuthUser] = Depends(require_permission("view_governance"))) -> Dict[str, Any]:
        return gov_wandb.get_wandb_config()

    @router.post("/wandb/sync")
    async def wandb_sync(
        limit: int = 25,
        user: Optional[AuthUser] = Depends(require_permission("register_models")),
    ) -> Dict[str, Any]:
        return gov_wandb.sync_from_wandb(
            actor=_actor_handle(user), actor_role=_actor_role(user), limit=limit
        )

    # ── 13. IBM AI Fairness 360 Bias Audit & Reweighing ────────────────────────
    @router.get("/fairness")
    async def fairness_audit(
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        from src.governance.fairness import run_aif360_bias_audit
        return run_aif360_bias_audit()

    @router.post("/fairness/debias")
    async def fairness_debias(
        user: Optional[AuthUser] = Depends(require_permission("view_governance")),
    ) -> Dict[str, Any]:
        """Return the reweighing report and record the run in the audit chain."""
        from src.governance.fairness import run_aif360_bias_audit
        report = run_aif360_bias_audit()
        gov_audit.record_audit_event(
            category="governance",
            action="aif360_reweighing_audit",
            actor=_actor_handle(user),
            actor_role=_actor_role(user),
            resource_type="fairness_report",
            resulting_state=report.get("status", "reweighed"),
            details={
                "library": report.get("library"),
                "data_source": report.get("data_source"),
                "sample_count": report.get("sample_count"),
                "spd_before": (report.get("before") or {}).get("statistical_parity_difference"),
                "spd_after": (report.get("after") or {}).get("statistical_parity_difference"),
            },
        )
        return report

    return router
