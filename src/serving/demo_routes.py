"""
HTTP routes for the presentation simulator (``/demo/*``), mounted by ``src.serving.api``.

Demo replays call the loaded model directly instead of going through ``POST /predict``
so that presentation traffic does not enter the live drift-monitor buffer or the
production inference metrics.
"""
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.serving import demo
from src.serving.audit_store import audit_store
from src.serving.auth import AuthUser, require_role


class ReplayRequest(BaseModel):
    """24-hour storage replay request."""
    scenario_id: str = "training_day"
    descriptor_path: str = "configs/descriptors/residential_battery_10kwh.yaml"
    initial_soc: float = Field(0.5, ge=0.0, le=1.0)


class TransferDemoRequest(BaseModel):
    """Zero-shot asset swap request; overrides create an unseen variant of a descriptor."""
    descriptor_path: str
    overrides: Optional[Dict[str, float]] = None
    scenario_id: str = "training_day"


class DriftRunRequest(BaseModel):
    """Drift lab run: which drift to inject, how much of the window, and the window seed."""
    mode: str = "none"
    severity: float = Field(0.6, ge=0.0, le=1.0)
    seed: int = Field(42, ge=0, le=100000)


class ProjectionRequest(BaseModel):
    """Safety projection probe: a raw controller output at a given state of charge."""
    descriptor_path: str = "configs/descriptors/residential_battery_10kwh.yaml"
    soc: float = Field(0.5, ge=0.0, le=1.0)
    requested_action: float = Field(1.0, ge=-100.0, le=100.0)


def build_demo_router(get_model: Callable[[], Any], get_model_info: Callable[[], Dict[str, Any]]) -> APIRouter:
    """Create the ``/demo`` router.

    Args:
        get_model: Returns the loaded SB3 model (loading it if needed); may raise.
        get_model_info: Returns metadata about the active model.

    Returns:
        A FastAPI router with scenario, replay, transfer and projection endpoints.
    """
    router = APIRouter(prefix="/demo", tags=["presentation simulator"])

    def _policy() -> Optional[demo.PolicyFn]:
        try:
            model = get_model()
        except Exception:
            return None
        if model is None or getattr(model.observation_space, "shape", (0,))[0] != 9 + demo.STATE_DIM:
            return None
        return demo.make_policy_fn(model)

    def _model_block(policy: Optional[demo.PolicyFn]) -> Dict[str, Any]:
        info = dict(get_model_info())
        return {
            "model_id": info.get("model_id"),
            "model_path": info.get("model_path"),
            "available": policy is not None,
        }

    @router.get("/scenarios")
    async def scenarios(user: Optional[AuthUser] = Depends(require_role("viewer"))) -> Dict[str, Any]:
        """List synthetic scenario days and their 24 h input profiles."""
        return {"scenarios": demo.list_scenarios()}

    @router.get("/assets")
    async def assets(user: Optional[AuthUser] = Depends(require_role("viewer"))) -> Dict[str, Any]:
        """List asset descriptors with training-set membership."""
        return {"assets": demo.list_assets(), "training_descriptors": demo.TRAINING_DESCRIPTORS}

    @router.post("/replay")
    def replay(
        req: ReplayRequest,
        user: Optional[AuthUser] = Depends(require_role("viewer")),
    ) -> Dict[str, Any]:
        """Replay a 24 h scenario for a storage asset under NoControl, TOU RBC and the RL policy."""
        if req.scenario_id not in demo.SCENARIOS:
            raise HTTPException(status_code=404, detail=f"Unknown scenario '{req.scenario_id}'")
        try:
            desc, _ = demo.build_descriptor(req.descriptor_path)
        except (ValueError, OSError) as e:
            raise HTTPException(status_code=400, detail=str(e))
        if desc.family not in demo.STORAGE_FAMILIES:
            raise HTTPException(status_code=400, detail=f"Replay needs a storage asset, got '{desc.family}'")
        policy = _policy()
        result = demo.replay_storage(desc, req.scenario_id, policy, initial_soc=req.initial_soc)
        result["model"] = _model_block(policy)
        return result

    @router.post("/transfer")
    def transfer(
        req: TransferDemoRequest,
        user: Optional[AuthUser] = Depends(require_role("viewer")),
    ) -> Dict[str, Any]:
        """Compatibility check plus zero-shot replay for a (possibly unseen) asset."""
        if req.scenario_id not in demo.SCENARIOS:
            raise HTTPException(status_code=404, detail=f"Unknown scenario '{req.scenario_id}'")
        try:
            desc, in_training = demo.build_descriptor(req.descriptor_path, req.overrides)
        except (ValueError, OSError) as e:
            raise HTTPException(status_code=400, detail=str(e))
        policy = _policy()
        result = demo.transfer_demo(desc, in_training, policy, req.scenario_id)
        result["model"] = _model_block(policy)
        return result

    @router.get("/drift/catalogue")
    async def drift_catalogue(user: Optional[AuthUser] = Depends(require_role("viewer"))) -> Dict[str, Any]:
        """Drift modes (with what each injects), monitored features and window sizes."""
        from src.monitor import drift_lab
        return drift_lab.catalogue()

    @router.post("/drift/run")
    def drift_run(
        req: DriftRunRequest,
        user: Optional[AuthUser] = Depends(require_role("auditor")),
    ) -> Dict[str, Any]:
        """Inject a drift into a fresh monitoring window and detect it against the reference."""
        from src.monitor import drift_lab
        if req.mode not in drift_lab.MODES:
            raise HTTPException(status_code=404, detail=f"Unknown drift mode '{req.mode}'")
        report = drift_lab.run(req.mode, req.severity, req.seed, policy_fn=_policy())
        report["model"] = _model_block(_policy())
        audit_store.record_audit_event(
            category="drift",
            action="drift_lab_run",
            actor=user.handle if user else "sandbox",
            role=user.role if user else "sandbox",
            outcome=report.get("status", "unknown"),
            target=req.mode,
            details={"severity": req.severity, "seed": req.seed, "domain_auc": report.get("domain_auc")},
        )
        return report

    @router.get("/drift/latest")
    async def drift_latest(user: Optional[AuthUser] = Depends(require_role("viewer"))) -> Dict[str, Any]:
        """The most recent drift lab report from this server, or an empty marker."""
        from src.monitor import drift_lab
        return drift_lab.latest() or {"status": None}

    @router.get("/drift/evidently-report")
    async def drift_evidently_report(user: Optional[AuthUser] = Depends(require_role("auditor"))):
        """The Evidently HTML report of the latest drift lab run."""
        import os

        from fastapi.responses import FileResponse

        from src.monitor import drift_lab
        if not os.path.isfile(drift_lab.EVIDENTLY_REPORT):
            raise HTTPException(status_code=404, detail="No Evidently report yet. Run the drift lab first.")
        return FileResponse(drift_lab.EVIDENTLY_REPORT, media_type="text/html")

    @router.get("/drift/history")
    async def drift_history(
        limit: int = 50,
        user: Optional[AuthUser] = Depends(require_role("viewer")),
    ) -> Dict[str, Any]:
        """Summaries of past drift lab runs, newest first."""
        from src.monitor import drift_lab
        return {"runs": drift_lab.history(limit)}

    @router.get("/pipeline")
    async def pipeline(user: Optional[AuthUser] = Depends(require_role("viewer"))) -> Dict[str, Any]:
        """End-to-end pipeline with what each step holds now (live) or records."""
        return demo.pipeline_overview(dict(get_model_info()))

    @router.get("/versions")
    async def versions(user: Optional[AuthUser] = Depends(require_role("viewer"))) -> Dict[str, Any]:
        """List trained generalist seeds with their measured KPIs, plus the registry's Production entry."""
        return demo.list_versions()

    @router.post("/safety/project")
    async def project(
        req: ProjectionRequest,
        user: Optional[AuthUser] = Depends(require_role("viewer")),
    ) -> Dict[str, Any]:
        """Show how the output bound and SOC feasibility projection handle a raw action."""
        try:
            desc, _ = demo.build_descriptor(req.descriptor_path)
        except (ValueError, OSError) as e:
            raise HTTPException(status_code=400, detail=str(e))
        if desc.family not in demo.STORAGE_FAMILIES:
            raise HTTPException(status_code=400, detail="Projection probe needs a storage asset")
        return demo.project_storage_action(desc, req.soc, req.requested_action)

    return router
