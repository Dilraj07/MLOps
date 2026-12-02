"""
HTTP routes for the presentation simulator (``/demo/*``), mounted by ``src.serving.api``.

Demo replays call the loaded model directly instead of going through ``POST /predict``
so that presentation traffic does not enter the live drift-monitor buffer or the
production inference metrics.
"""
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.serving import demo
from src.serving.audit_store import audit_store
from src.serving.auth import AuthUser, require_role


class ReplayRequest(BaseModel):
    """24-hour storage replay request."""
    scenario_id: str = "training_day"
    descriptor_path: str = "configs/descriptors/residential_battery_10kwh.yaml"
    initial_soc: float = Field(0.5, ge=0.0, le=1.0)


class TransferDemoRequest(BaseModel):
    """Zero-shot asset swap with optional descriptor overrides and storage start charge."""
    model_config = ConfigDict(protected_namespaces=())
    descriptor_path: str
    overrides: Optional[Dict[str, float]] = None
    scenario_id: str = "training_day"
    model_id: Optional[str] = None
    initial_soc: Optional[float] = Field(None, ge=0.0, le=1.0)


class DriftRunRequest(BaseModel):
    """Drift lab run: which drift(s) to inject, how much of the window, and the window seed."""
    mode: str = "none"
    severity: float = Field(0.6, ge=0.0, le=1.0)
    seed: int = Field(42, ge=0, le=100000)
    injections: Optional[List[Dict[str, Any]]] = None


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

    def _policy(model_id: Optional[str] = None) -> Tuple[Optional[demo.PolicyFn], Dict[str, Any]]:
        info = dict(get_model_info())
        if model_id and model_id != info.get("model_id"):
            import os
            cand_path = os.path.join("models", f"{model_id}.zip")
            if not os.path.exists(cand_path):
                # Gracefully fall back to the active loaded model when a historical/DVC checkpoint is absent
                try:
                    fallback_model = get_model()
                except Exception:
                    fallback_model = None
                if fallback_model is not None and getattr(fallback_model.observation_space, "shape", (0,))[0] == 9 + demo.STATE_DIM:
                    return demo.make_policy_fn(fallback_model), {
                        "model_id": info.get("model_id"),
                        "requested_model_id": model_id,
                        "model_path": info.get("model_path"),
                        "available": True,
                        "warning": f"Checkpoint '{cand_path}' not on disk; using active '{info.get('model_id')}'.",
                    }
                return None, {
                    "model_id": model_id,
                    "model_path": cand_path,
                    "available": False,
                    "error": f"Checkpoint '{cand_path}' not found on disk.",
                }
            try:
                from stable_baselines3 import SAC

                from src.serving.model_compat import load_sb3_model
                m = load_sb3_model(SAC, cand_path)
                if getattr(m.observation_space, "shape", (0,))[0] != 9 + demo.STATE_DIM:
                    return None, {
                        "model_id": model_id,
                        "model_path": cand_path,
                        "available": False,
                        "error": f"Checkpoint '{model_id}' observation dim mismatch.",
                    }
                return demo.make_policy_fn(m), {
                    "model_id": model_id,
                    "model_path": cand_path,
                    "available": True,
                }
            except Exception as e:
                return None, {
                    "model_id": model_id,
                    "model_path": cand_path,
                    "available": False,
                    "error": str(e),
                }
        try:
            model = get_model()
        except Exception as e:
            return None, {
                "model_id": info.get("model_id"),
                "model_path": info.get("model_path"),
                "available": False,
                "error": str(e),
            }
        if model is None or getattr(model.observation_space, "shape", (0,))[0] != 9 + demo.STATE_DIM:
            return None, {
                "model_id": info.get("model_id"),
                "model_path": info.get("model_path"),
                "available": False,
                "error": "Active model is unloaded or incompatible with 51-dim observation.",
            }
        return demo.make_policy_fn(model), {
            "model_id": info.get("model_id"),
            "model_path": info.get("model_path"),
            "available": True,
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
        policy, model_info = _policy()
        result = demo.replay_storage(desc, req.scenario_id, policy, initial_soc=req.initial_soc)
        result["model"] = model_info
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
        policy, model_info = _policy(req.model_id)
        result = demo.transfer_demo(desc, in_training, policy, req.scenario_id, initial_soc=req.initial_soc)
        result["model"] = model_info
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
        if req.injections:
            for item in req.injections:
                m = str(item.get("mode", "none"))
                if m not in drift_lab.MODES:
                    raise HTTPException(status_code=404, detail=f"Unknown drift mode '{m}'")
        elif req.mode not in drift_lab.MODES:
            raise HTTPException(status_code=404, detail=f"Unknown drift mode '{req.mode}'")
        policy, model_info = _policy()
        report = drift_lab.run(req.mode, req.severity, req.seed, policy_fn=policy, injections=req.injections)
        report["model"] = model_info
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
