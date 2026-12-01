"""
HTTP routes for the Model Visibility & Reusability workspace (``/intel/*``).

Served to the ControlOps web app as a dedicated model-intelligence dashboard. Every
endpoint reads the repository's own artifacts or runs the real compatibility checker
via :mod:`src.serving.model_intelligence`; none fabricate performance or transfer
results.
"""
import os
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.serving import model_intelligence as mi
from src.serving.audit_store import audit_store
from src.serving.auth import AuthUser, require_role


class CompatibilityRequest(BaseModel):
    """Run the live compatibility checker for one target descriptor."""
    model_config = ConfigDict(protected_namespaces=())
    descriptor_path: str
    model_id: Optional[str] = None


class EvidenceRequest(BaseModel):
    """Fetch recorded empirical transfer evidence for one target descriptor."""
    descriptor_path: str


class RegisterTransferRequest(BaseModel):
    """Register a transferred model as a new lineage version."""
    source_model_id: str
    descriptor_path: str
    strategy: str
    fine_tune_steps: int = Field(0, ge=0, le=100000)
    note: str = Field("", max_length=240)


def _validate_descriptor_path(path: str) -> str:
    """Reject anything outside the descriptor directory (no traversal, must be .yaml)."""
    norm = os.path.normpath(path)
    if os.path.dirname(norm) != os.path.normpath(mi.DESCRIPTOR_DIR) or not norm.endswith(".yaml"):
        raise HTTPException(status_code=400,
                            detail=f"descriptor_path must be a .yaml file in {mi.DESCRIPTOR_DIR}")
    if not os.path.exists(norm):
        raise HTTPException(status_code=404, detail=f"Descriptor not found: {path}")
    return norm


def build_model_intelligence_router() -> APIRouter:
    """Create the ``/intel`` router for the Model Visibility & Reusability dashboard."""
    router = APIRouter(prefix="/intel", tags=["model intelligence"])

    @router.get("/landscape")
    async def landscape(user: Optional[AuthUser] = Depends(require_role("viewer"))):
        """All models the platform owns, with a measured performance ranking."""
        return mi.model_landscape()

    @router.get("/model/{model_id}")
    async def model_detail(model_id: str, user: Optional[AuthUser] = Depends(require_role("viewer"))):
        """Full profile for one model: per-asset KPIs, replays and training config."""
        try:
            return mi.model_profile(model_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Unknown model '{model_id}'")

    @router.get("/utilization")
    async def utilization(user: Optional[AuthUser] = Depends(require_role("viewer"))):
        """Model-level usage and value: most valuable, under-used, and usage over time."""
        return mi.model_utilization()

    @router.get("/assets")
    async def assets(user: Optional[AuthUser] = Depends(require_role("viewer"))):
        """Selectable target-asset catalogue plus the list of models to reuse."""
        return mi.asset_catalogue()

    @router.post("/compatibility")
    async def compatibility(req: CompatibilityRequest,
                            user: Optional[AuthUser] = Depends(require_role("viewer"))):
        """Live 5-dimension compatibility assessment for a target asset."""
        path = _validate_descriptor_path(req.descriptor_path)
        return mi.compatibility_report(path, model_id=req.model_id)

    @router.post("/transfer/evidence")
    async def evidence(req: EvidenceRequest,
                       user: Optional[AuthUser] = Depends(require_role("viewer"))):
        """Recorded zero-shot and few-shot transfer evidence for a target asset."""
        path = _validate_descriptor_path(req.descriptor_path)
        return mi.transfer_evidence(path)

    @router.get("/transfers")
    async def transfers(user: Optional[AuthUser] = Depends(require_role("viewer"))):
        """Previously registered transferred-model lineage records."""
        return {"transfers": mi.list_transferred_models()}

    @router.post("/transfer/register")
    def register(req: RegisterTransferRequest,
                 user: Optional[AuthUser] = Depends(require_role("viewer"))):
        """Record a transferred model as a new version referencing source + target dataset."""
        path = _validate_descriptor_path(req.descriptor_path)
        record = mi.register_transferred_model(
            source_model_id=req.source_model_id,
            descriptor_path=path,
            strategy=req.strategy,
            fine_tune_steps=req.fine_tune_steps,
            note=req.note,
        )
        audit_store.record_audit_event(
            category="model_intelligence",
            action="register_transferred_model",
            actor=user.handle if user else "sandbox",
            role=user.role if user else "sandbox",
            outcome=record["provenance"],
            target=record["model_id"],
            details={"source_model_id": req.source_model_id, "strategy": req.strategy,
                     "verdict": record["compatibility_verdict"]},
        )
        return record

    return router
