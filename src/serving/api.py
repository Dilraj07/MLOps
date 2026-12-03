"""
FastAPI server for policy inference and transfer evaluation.
Exports Prometheus-compatible metrics for monitoring, enforces safety projections,
and provides persistent structured logging and automated feedback loop triggers.
"""
import asyncio
import faulthandler
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Union

import numpy as np
from fastapi import Body, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, RedirectResponse, Response

from src.monitor.continuous_monitor import LiveTrafficDriftMonitor
from src.registry.gate import PromotionGate
from src.serving.audit_store import audit_store, export_audit_csv, read_recent_jsonl
from src.serving.auth import (
    ROLE_HIERARCHY,
    AuthUser,
    build_auth_router,
    get_auth_settings,
    require_role,
    require_role_or_api_key,
    try_get_authenticated_user,
)
from src.serving.demo_routes import build_demo_router
from src.serving.governance_routes import build_governance_router
from src.serving.logger import LOG_FILE, logger
from src.serving.model_intelligence_routes import build_model_intelligence_router
from src.serving.shadow_mode import ShadowDeploymentManager, ShadowModeGateway, TelemetryFrame
from src.training.train_generalist_runner import train_and_save_generalist

faulthandler.enable()

try:
    import torch
    torch.set_num_threads(2)
except Exception:
    pass

# ── Incident Audit Storage ──
INCIDENTS_LOG_FILE = os.getenv("INCIDENTS_LOG_FILE", "logs/drift_incidents.jsonl")


def record_drift_incident(record: Dict[str, Any]):
    """Persist structured drift incident record into immutable JSONL log."""
    try:
        if "timestamp_iso" not in record:
            record["timestamp_iso"] = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ",
                time.gmtime(record.get("timestamp", time.time()))
            )
        os.makedirs(os.path.dirname(os.path.abspath(INCIDENTS_LOG_FILE)), exist_ok=True)
        with open(INCIDENTS_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        try:
            from src.governance.service import create_incident
            create_incident(
                incident_type="drift",
                severity=str(record.get("severity", "high")),
                title=f"Drift detected on {record.get('dataset_name', 'telemetry')}",
                description=f"Drifted features: {', '.join(record.get('drifted_features', [])) or 'unspecified'}",
                model_id=str(_active_model_info.get("model_id") or "") or None,
                actor=str(record.get("source", "monitor")),
                actor_role="system",
            )
        except Exception:
            pass
    except Exception as e:
        logger.warning(f"Could not persist drift incident to {INCIDENTS_LOG_FILE}: {e}")

# ── Prometheus Metrics ──
INFERENCE_COUNT = Counter(
    "inference_requests_total", "Total inference requests", ["asset_family"]
)
INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds", "Inference latency in seconds"
)
CONSTRAINT_VIOLATIONS = Counter(
    "constraint_violations_total", "Actions that violated safety constraints",
    ["violation_type"]
)
TRANSFER_ATTEMPTS = Counter(
    "transfer_attempts_total", "Transfer learning attempts", ["verdict"]
)
SHADOW_INFERENCES = Counter(
    "shadow_inferences_total", "Total shadow mode inferences", ["is_fallback"]
)
FALLBACK_INVOCATIONS = Counter(
    "fallback_invocations_total", "Fail-closed fallback invocations", ["reason"]
)
DISTRICT_COORDINATIONS = Counter(
    "district_coordinations_total", "Total district coordination dispatches", ["is_constrained"]
)
AUTONOMOUS_RETRAIN_TOTAL = Counter(
    "autonomous_retrain_total", "Drift-triggered retraining outcomes (candidates are staged, never auto-promoted)", ["status"]
)
ALERT_DISPATCHES = Counter(
    "alert_dispatches_total", "Total alerts processed by serving webhook", ["source"]
)

# ── Shadow Gateway & Champion-Challenger Deployment Manager ──
_shadow_gateway = ShadowModeGateway()
_shadow_manager = ShadowDeploymentManager()

# ── Continuous Traffic Drift Monitor ──
_live_drift_monitor = LiveTrafficDriftMonitor(
    window_size=200,
    min_samples=20,
    psi_threshold=0.20,
)

# ── Model Loading State ──
_loaded_model = None
_model_algorithm = "SAC"
_active_model_info: Dict[str, Any] = {
    "model_id": "unloaded",
    "model_path": None,
    "algorithm": "SAC",
    "loaded_at": None,
}
_startup_time = time.time()
_model_lock = threading.RLock()
_retrain_lock = threading.Lock()
_retrain_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retrain_worker")


def execute_autonomous_retrain(
    reason: str = "drift_detected",
    drifted_features: Optional[List[str]] = None,
    retrain_timesteps: int = 500,
) -> Dict[str, Any]:
    """
    Drift-triggered retraining pipeline (human-in-the-loop promotion):
    1. Acquires _retrain_lock to prevent concurrent retrain collisions.
    2. Trains a candidate generalist model.
    3. Measures candidate KPIs empirically. If evaluation fails, the candidate
       is rejected -- no placeholder KPIs are ever substituted.
    4. Audits the measured KPIs through PromotionGate and stages the candidate in
       the registry as PENDING_APPROVAL (gate passed) or REJECTED (gate failed).
    5. Never changes the Production pointer or the serving model. A human must
       approve a staged candidate via POST /registry/approve (AGENTS.md §8.6, §9).

    Args:
        reason: Trigger source recorded in the audit trail.
        drifted_features: Feature names flagged by the drift detector.
        retrain_timesteps: SAC training budget for the candidate (environment steps).

    Returns:
        Dict with ``status`` in {RETRAIN_ALREADY_IN_PROGRESS, RETRAIN_FAILED,
        RETRAIN_EVALUATION_FAILED, RETRAIN_PENDING_APPROVAL, RETRAIN_REJECTED_BY_GATE}.
    """
    if not _retrain_lock.acquire(blocking=False):
        logger.warning(
            f"[closed-loop] Retraining already in progress. Skipping duplicate trigger (reason: {reason})"
        )
        return {
            "status": "RETRAIN_ALREADY_IN_PROGRESS",
            "reason": reason,
            "skipped": True,
        }

    try:
        candidate_id = f"retrained_sac_{int(time.time())}"
        candidate_path = f"models/{candidate_id}.zip"
        os.makedirs("models", exist_ok=True)

        logger.info(
            f"[closed-loop] Initiating drift-triggered retraining: {candidate_id} (reason: {reason})",
            extra={"extra_data": {"candidate_id": candidate_id, "reason": reason, "drifted_features": drifted_features}},
        )
        try:
            import inspect
            train_kwargs: Dict[str, Any] = {
                "output_path": candidate_path,
                "total_timesteps": retrain_timesteps,
            }
            if "base_model_path" in inspect.signature(train_and_save_generalist).parameters:
                for cand_base in (
                    _active_model_info.get("model_path"),
                    "models/generalist_v3_s44.zip",
                    "models/generalist_sac.zip",
                ):
                    if cand_base and os.path.exists(cand_base):
                        train_kwargs["base_model_path"] = cand_base
                        break
            train_and_save_generalist(**train_kwargs)
        except Exception as e:
            logger.error(f"[closed-loop] Retraining execution failed: {e}")
            AUTONOMOUS_RETRAIN_TOTAL.labels(status="failed").inc()
            return {"status": "RETRAIN_FAILED", "error": str(e), "model_id": candidate_id}

        # Measure candidate KPIs empirically; a failed evaluation rejects the candidate.
        try:
            from src.training.train_generalist_runner import evaluate_generalist_kpis
            kpis = evaluate_generalist_kpis(candidate_path, n_eval_episodes=2, steps_per_episode=24)
            logger.info(f"[closed-loop] Empirical evaluation KPIs: {kpis}", extra={"extra_data": kpis})
        except Exception as e:
            logger.error(f"[closed-loop] Candidate {candidate_id} evaluation failed; rejecting: {e}")
            AUTONOMOUS_RETRAIN_TOTAL.labels(status="evaluation_failed").inc()
            return {
                "status": "RETRAIN_EVALUATION_FAILED",
                "model_id": candidate_id,
                "model_path": candidate_path,
                "gate_decision": "NOT_EVALUATED",
                "error": str(e),
            }

        gate = PromotionGate()
        staging_result = gate.stage_candidate(
            candidate_id=candidate_id,
            kpis=kpis,
            model_path=candidate_path,
            metadata={"reason": reason, "drifted_features": drifted_features or []},
        )

        if staging_result.get("decision") == "PASS":
            AUTONOMOUS_RETRAIN_TOTAL.labels(status="pending_approval").inc()
            logger.warning(
                f"[closed-loop] Candidate {candidate_id} passed the safety gate and awaits human approval "
                f"(POST /registry/approve). Production model unchanged.",
                extra={"extra_data": staging_result},
            )
            return {
                "status": "RETRAIN_PENDING_APPROVAL",
                "model_id": candidate_id,
                "model_path": candidate_path,
                "gate_decision": "PASS",
                "staging_details": staging_result,
                "active_model": dict(_active_model_info),
            }

        AUTONOMOUS_RETRAIN_TOTAL.labels(status="rejected").inc()
        logger.warning(
            f"[closed-loop] Model {candidate_id} rejected by safety gate: {staging_result.get('violations')}",
            extra={"extra_data": staging_result},
        )
        return {
            "status": "RETRAIN_REJECTED_BY_GATE",
            "model_id": candidate_id,
            "model_path": candidate_path,
            "gate_decision": "FAIL",
            "staging_details": staging_result,
        }
    finally:
        _retrain_lock.release()


# Wire continuous drift monitor callback to autonomous retrain via dedicated background thread
def _handle_continuous_drift(rep: Dict[str, Any]):
    _retrain_executor.submit(
        execute_autonomous_retrain,
        reason="continuous_traffic_drift",
        drifted_features=rep.get("drifted_features", []),
    )


_live_drift_monitor.on_drift_callback = _handle_continuous_drift



def resolve_active_production_model() -> tuple[Optional[str], str, Optional[str]]:
    """
    Dynamically resolve the production model path and metadata:
    Priority 1: models/registry_state.json active production entry (if path exists on disk)
    Priority 2: SERVE_MODEL_PATH environment variable (if path exists on disk)
    Priority 3: Default well-known model locations: models/generalist_sac.zip, models/sac_cz1.zip
    Returns: (model_path, algorithm, model_id)
    """
    # 1. Registry state resolution
    reg_file = os.getenv("REGISTRY_FILE", "models/registry_state.json")
    if os.path.exists(reg_file):
        try:
            with open(reg_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            prod = state.get("production")
            if prod and prod.get("model_path") and os.path.exists(prod["model_path"]):
                return prod["model_path"], "SAC", prod.get("model_id")
        except Exception as e:
            logger.warning(f"Warning reading {reg_file}: {e}")

    # 2. Environment variable override
    env_path = os.getenv("SERVE_MODEL_PATH")
    if env_path and os.path.exists(env_path):
        return env_path, os.getenv("SERVE_MODEL_ALGO", "SAC"), os.path.splitext(os.path.basename(env_path))[0]

    # 3. Known production checkpoints
    for candidate in ["models/generalist_sac.zip", "models/sac_cz1.zip"]:
        if os.path.exists(candidate):
            return candidate, "SAC", os.path.splitext(os.path.basename(candidate))[0]

    return None, "SAC", None


def _runtime_framework_label() -> str:
    """Return the actual runtime Stable-Baselines3 and PyTorch versions."""
    sb3_ver = "unknown"
    torch_ver = "unknown"
    try:
        import stable_baselines3
        sb3_ver = getattr(stable_baselines3, "__version__", "unknown")
    except Exception:
        pass
    try:
        import torch
        torch_ver = getattr(torch, "__version__", "unknown")
    except Exception:
        pass
    return f"Stable-Baselines3 {sb3_ver} / PyTorch {torch_ver}"


def _shadow_policy_fn(obs: np.ndarray) -> List[float]:
    """Thread-safe shadow policy adapter backed by the active loaded RL model."""
    with _model_lock:
        m = _loaded_model
    if m is None:
        return [0.0]
    act, _ = m.predict(obs, deterministic=True)
    return act.tolist() if hasattr(act, "tolist") else [float(act)]


def _load_sb3_model(model_path: str, algorithm: str = "SAC"):
    """Load an SB3 policy from disk without allocating a full training replay buffer."""
    from stable_baselines3 import PPO, SAC

    from src.serving.model_compat import load_sb3_model

    alg_class = SAC if algorithm == "SAC" else PPO
    custom_objects: Optional[Dict[str, Any]] = {"buffer_size": 1} if algorithm == "SAC" else None
    return load_sb3_model(alg_class, model_path, custom_objects=custom_objects)


def load_model(model_path: Optional[str] = None, algorithm: str = "SAC", model_id: Optional[str] = None):
    """Load a trained model for serving, with dynamic resolution fallback and thread-safety."""
    global _loaded_model, _model_algorithm, _active_model_info
    is_bootstrap = False
    if model_path is None:
        resolved_path, resolved_algo, resolved_id = resolve_active_production_model()
        if resolved_path is None or not os.path.exists(resolved_path):
            logger.warning("No model checkpoint found on disk; bootstrapping 300-step fallback policy.")
            os.makedirs("models", exist_ok=True)
            from src.training.train_generalist_runner import train_and_save_generalist
            bootstrap_path = "models/generalist_sac.zip"
            train_and_save_generalist(output_path=bootstrap_path, total_timesteps=300)
            resolved_path = bootstrap_path
            resolved_algo = "SAC"
            resolved_id = "generalist_sac"
            is_bootstrap = True
        model_path = resolved_path
        algorithm = resolved_algo
        model_id = resolved_id

    new_model = _load_sb3_model(model_path, algorithm)
    with _model_lock:
        now_ts = time.time()
        _loaded_model = new_model
        _model_algorithm = algorithm
        obs_dim = (
            int(new_model.observation_space.shape[0])
            if hasattr(new_model, "observation_space") and hasattr(new_model.observation_space, "shape")
            else 51
        )
        _active_model_info.clear()
        _active_model_info.update({
            "model_id": model_id or os.path.splitext(os.path.basename(model_path))[0],
            "model_path": model_path,
            "algorithm": algorithm,
            "framework": _runtime_framework_label(),
            "description": f"Active production policy ({algorithm}) serving real-time inferences with Box([-1.0, 1.0]) safety projection and fail-closed zero-action fallback safeguards.",
            "action_space": "Continuous Box([-1.0], [1.0])",
            "observation_dim": obs_dim,
            "is_bootstrap": is_bootstrap,
            "loaded_at": now_ts,
            "loaded_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts)),
        })
    _shadow_gateway.policy_fn = _shadow_policy_fn
    _shadow_gateway.expected_obs_dim = obs_dim
    return _loaded_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager replacing deprecated @app.on_event handlers."""
    global _startup_time
    _startup_time = time.time()
    try:
        from src.governance.service import bootstrap_governance
        bootstrap_governance()
    except Exception as e:
        logger.warning(f"Governance bootstrap warning: {e}")
    try:
        load_model()
        logger.info(
            f"Successfully auto-loaded active model {_active_model_info.get('model_id')}",
            extra={"extra_data": _active_model_info},
        )
    except Exception as e:
        logger.warning(f"Could not auto-load production model on startup: {e}")

    # Launch continuous live-traffic drift monitoring background service
    try:
        if _live_drift_monitor.baseline_data is None:
            rng = np.random.default_rng(42)
            hours = np.arange(200) % 24
            prices = np.where((hours >= 6) & (hours <= 9) | (hours >= 17) & (hours <= 21), 0.28,
                              np.where((hours >= 10) & (hours <= 16), 0.14, 0.07))
            ref_mat = np.column_stack([
                rng.uniform(0.20, 0.85, size=200),
                prices + rng.normal(0.0, 0.01, size=200),
                2.5 + 1.5 * np.sin(np.pi * hours / 12.0) + rng.normal(0.0, 0.15, size=200),
                np.sin(2.0 * np.pi * hours / 24.0),
                np.cos(2.0 * np.pi * hours / 24.0),
            ]).astype(np.float32)
            _live_drift_monitor.set_baseline(
                ref_mat,
                feature_names=["soc", "price_usd_kwh", "building_load_kw", "hour_sin", "hour_cos"],
            )
        drift_check_interval = float(os.getenv("DRIFT_CHECK_INTERVAL_SEC", "30.0"))
        _live_drift_monitor.start_background_service(interval_seconds=drift_check_interval)
    except Exception as e:
        logger.warning(f"Warning starting continuous drift background service: {e}")

    yield

    try:
        _live_drift_monitor.stop_background_service()
    except Exception as e:
        logger.warning(f"Warning stopping drift service on shutdown: {e}")
    logger.info("Serving API shutting down cleanly.")


app = FastAPI(
    title="Energy RL Controller API",
    version="2.0.0",
    lifespan=lifespan,
)

# Production CORS: allow localhost ports, Docker internal networks, and configured deploy origins
ALLOWED_ORIGINS = [
    "http://localhost:3000",   # Grafana
    "http://127.0.0.1:3000",
    "http://localhost:8501",   # Streamlit UI
    "http://127.0.0.1:8501",
    "http://localhost:8000",   # Serving API
    "http://127.0.0.1:8000",
] + [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def combined_logging_and_security_middleware(request: Request, call_next):
    """Production request pipeline: handles API key / JWT session verification, tracing, access audit, and structured logging."""
    configured_key = os.getenv("API_KEY")
    authed_user: Optional[AuthUser] = None
    used_api_key = False
    try:
        authed_user = try_get_authenticated_user(request)
    except HTTPException as exc:
        return Response(
            content=json.dumps({"detail": exc.detail}),
            status_code=exc.status_code,
            media_type="application/json",
        )

    if configured_key:
        exempt_paths = [
            "/health",
            "/ready",
            "/metrics",
            "/docs",
            "/openapi.json",
            "/auth/config",
            "/auth/github/login",
            "/auth/github/callback",
        ]
        # The app pages and static assets carry no sensitive data; /demo/* and API endpoints stay protected.
        is_public_asset = (
            request.url.path in {"/", "/sim", "/app"}
            or request.url.path.startswith("/app/")
            or request.url.path.startswith("/static/")
        )
        if request.url.path not in exempt_paths and not is_public_asset:
            client_key = request.headers.get("X-API-Key")
            if client_key == configured_key:
                used_api_key = True
            elif authed_user is None:
                return Response(
                    content=json.dumps({"detail": "Unauthorized: Invalid or missing credentials"}),
                    status_code=401,
                    media_type="application/json",
                )
    elif request.headers.get("X-API-Key") and os.getenv("API_KEY"):
        used_api_key = True

    corr_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
    t_start = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - t_start) * 1000
    response.headers["X-Correlation-ID"] = corr_id
    response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"

    path = request.url.path
    if not path.startswith("/static/") and path not in {"/health", "/ready", "/metrics", "/favicon.ico", "/ops/services"}:
        actor = authed_user.handle if authed_user else ("api_key" if used_api_key else "anonymous")
        role = authed_user.role if authed_user else ("service" if used_api_key else "unauthenticated")
        client_ip = request.client.host if request.client else "unknown"
        audit_store.record_access_event(
            actor=actor,
            role=role,
            resource=path,
            method=request.method,
            status_code=response.status_code,
            latency_ms=duration_ms,
            client_ip=client_ip,
            correlation_id=corr_id,
        )

    if path not in ["/metrics"]:
        logger.info(
            f"{request.method} {path} [{response.status_code}] {duration_ms:.2f}ms",
            extra={
                "correlation_id": corr_id,
                "extra_data": {
                    "path": path,
                    "method": request.method,
                    "status_code": response.status_code,
                    "duration_ms": round(duration_ms, 2),
                },
            },
        )
    return response


# ── Request/Response Models ──
class InferenceRequest(BaseModel):
    observation: List[float]
    asset_descriptor: List[float]
    asset_family: str = "unknown"
    soc: Optional[float] = None


class InferenceResponse(BaseModel):
    action: List[float]
    raw_action: Optional[List[float]] = None
    is_safe: bool
    was_projected: bool = False
    explanation: str
    latency_ms: float
    shadow: Optional[Dict[str, Any]] = None


class TransferRequest(BaseModel):
    descriptor_path: str
    target_scenario: str
    target_scenario_config: dict


class CompatibilityRequest(BaseModel):
    descriptor_path: str
    training_descriptor_paths: List[str]


class DiagnoseRequest(BaseModel):
    descriptor_path: str
    training_descriptor_paths: List[str]
    eval_kpis: dict
    actions: Optional[List[float]] = None
    states: Optional[List[List[float]]] = None


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    status: str
    model_loaded: bool
    model_algorithm: str


class ReadyResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    ready: bool
    model_loaded: bool
    model_id: Optional[str] = None
    model_path: Optional[str] = None
    model_algorithm: str = "SAC"
    uptime_seconds: float = 0.0


class MetadataResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    service_name: str
    version: str
    schema_version: str
    supported_asset_families: List[str]
    active_model: Dict[str, Any]
    registry_production_entry: Optional[Dict[str, Any]] = None


class DriftAlertRequest(BaseModel):
    alert_source: str = "evidently"
    dataset_name: str = "citylearn_telemetry"
    n_drifted_columns: int = 1
    drifted_features: List[str] = []
    severity: str = "high"
    trigger_retrain: bool = True


class ShadowTelemetryRequest(BaseModel):
    timestamp: float
    asset_id: str
    sensor_readings: Dict[str, float]
    schema_version: str = "1.0"
    descriptor_path: str = "configs/descriptors/residential_battery_10kwh.yaml"


class DistrictCoordinateRequest(BaseModel):
    hour: int = 18
    feeder_capacity_kw: float = 55.0
    requested_actions: Optional[Dict[str, float]] = None


# ── Endpoints ──
@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy",
        model_loaded=_loaded_model is not None,
        model_algorithm=_model_algorithm,
    )


@app.get("/ops/services")
def ops_services() -> Dict[str, bool]:
    """Server-side health probe for optional local observability stack services."""
    import urllib.request

    def _probe(url: str) -> bool:
        try:
            with urllib.request.urlopen(url, timeout=0.4) as resp:
                return 200 <= resp.status < 400
        except Exception:
            return False

    prom_url = os.environ.get("PROMETHEUS_URL", "http://127.0.0.1:9090").rstrip("/") + "/-/ready"
    graf_url = os.environ.get("GRAFANA_URL", "http://127.0.0.1:3000").rstrip("/") + "/api/health"
    return {
        "API": True,
        "Prometheus": _probe(prom_url),
        "Grafana": _probe(graf_url),
    }


@app.get("/ready", response_model=ReadyResponse)
async def ready():
    """Kubernetes/Docker readiness probe confirming model is loaded and ready for traffic."""
    global _loaded_model
    if _loaded_model is None:
        try:
            load_model()
        except Exception as e:
            raise HTTPException(
                status_code=503,
                detail=f"Service not ready: No production policy could be loaded: {e}",
            )
    uptime = time.time() - _startup_time
    return ReadyResponse(
        ready=True,
        model_loaded=True,
        model_id=_active_model_info.get("model_id"),
        model_path=_active_model_info.get("model_path"),
        model_algorithm=_model_algorithm,
        uptime_seconds=round(uptime, 2),
    )


@app.get("/metadata", response_model=MetadataResponse)
async def metadata(user: Optional[AuthUser] = Depends(require_role_or_api_key("viewer"))):
    """Inspect active serving runtime metadata, supported asset families, and schema contract."""
    from src.registry.gate import PromotionGate
    gate = PromotionGate()
    prod_entry = gate.get_production_model()
    return MetadataResponse(
        service_name="Energy RL Controller Serving API",
        version="2.0.0",
        schema_version="1.0",
        supported_asset_families=[
            "battery_storage",
            "ev_charging",
            "thermal_storage",
            "water_heater",
            "deferrable_load",
            "district_feeder",
        ],
        active_model=_active_model_info,
        registry_production_entry=prod_entry,
    )


class ApproveCandidateRequest(BaseModel):
    """Human sign-off for promoting a staged retraining candidate."""
    candidate_id: str
    approved_by: Optional[str] = None


class RejectCandidateRequest(BaseModel):
    """Human rejection for a staged retraining candidate."""
    candidate_id: str
    rejected_by: Optional[str] = None
    reason: str = ""


@app.get("/registry/candidates")
async def list_candidates_endpoint(
    limit: int = 100,
    user: Optional[AuthUser] = Depends(require_role("auditor")),
):
    """Return staged candidates with current approval eligibility, newest first."""
    gate = PromotionGate()
    return {"candidates": gate.list_candidates(limit=limit)}


@app.post("/registry/approve")
async def approve_candidate_endpoint(
    request: ApproveCandidateRequest,
    user: Optional[AuthUser] = Depends(require_role("approver")),
):
    """
    Promote a PENDING_APPROVAL candidate to Production after explicit human approval,
    then hot-reload it and return the serving fingerprints before and after approval.
    """
    def capture_fingerprint() -> Dict[str, Any]:
        try:
            return serving_fingerprint()
        except Exception:
            logger.warning("Could not capture serving fingerprint for approval", exc_info=True)
            return {}

    approver = user.handle if user is not None else (request.approved_by or "")
    gate = PromotionGate()
    before = capture_fingerprint()
    result = gate.approve_candidate(request.candidate_id, approver)
    if result.get("status") == "APPROVAL_FAILED":
        raise HTTPException(status_code=400, detail=result.get("reason", "Approval failed"))
    if not result.get("promoted"):
        raise HTTPException(
            status_code=400,
            detail=f"Candidate failed the safety gate on re-audit: {result.get('violations')}",
        )
    try:
        load_model()
    except Exception as e:
        logger.error(f"Approved candidate {request.candidate_id} promoted but reload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Promoted but failed to load model: {e}")
    after = capture_fingerprint()
    audit_store.record_audit_event(
        category="governance",
        action="candidate_approved",
        actor=approver,
        role=user.role if user else "approver",
        outcome="promoted",
        target=request.candidate_id,
        details={"kpis": result.get("kpis_evaluated", {})},
    )
    logger.warning(
        f"Candidate {request.candidate_id} promoted to Production by {approver}",
        extra={"extra_data": {"candidate_id": request.candidate_id, "approved_by": approver}},
    )
    return {
        "status": "APPROVED_AND_PROMOTED",
        "active_model": _active_model_info,
        "promotion": result,
        "action": "approve",
        "approved_by": approver.strip(),
        "from": before.get("model_id"),
        "to": request.candidate_id,
        "before": before,
        "after": after,
    }


@app.post("/registry/reject")
async def reject_candidate_endpoint(
    request: RejectCandidateRequest,
    user: Optional[AuthUser] = Depends(require_role("approver")),
):
    """Reject a staged PENDING_APPROVAL candidate with an auditable reason."""
    actor = user.handle if user is not None else (request.rejected_by or "")
    gate = PromotionGate()
    result = gate.reject_candidate(request.candidate_id, actor, request.reason)
    if result.get("status") == "REJECTION_FAILED":
        raise HTTPException(status_code=400, detail=result.get("reason", "Rejection failed"))
    audit_store.record_audit_event(
        category="governance",
        action="candidate_rejected",
        actor=actor,
        role=user.role if user else "approver",
        outcome="rejected",
        target=request.candidate_id,
        details={"reason": result.get("reason", "")},
    )
    return result


@app.post("/reload")
async def reload_model_endpoint(user: Optional[AuthUser] = Depends(require_role("approver"))):
    """Hot-reload the active production model from the registry without restarting the server."""
    try:
        load_model()
        audit_store.record_audit_event(
            category="governance",
            action="model_reloaded",
            actor=user.handle if user else "sandbox",
            role=user.role if user else "approver",
            outcome="success",
            target=str(_active_model_info.get("model_id", "")),
        )
        return {
            "status": "RELOAD_SUCCESSFUL",
            "active_model": _active_model_info,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {e}")


class ActivateRequest(BaseModel):
    """Switch Production to a measured version (or roll back), with a named approver."""
    model_config = ConfigDict(protected_namespaces=())
    model_id: Optional[str] = None
    approved_by: Optional[str] = None
    reason: str = ""


def serving_fingerprint() -> Dict[str, Any]:
    """Evidence of which model is loaded in memory right now.

    Returns the active model id and file, the file's SHA-256, the actions it outputs for
    8 fixed probe inputs (seeded), and its cost ratio on a 24 h battery replay. All values
    are computed from the in-memory model, so they change when the model changes.
    """
    import hashlib

    from src.assets.schema import AssetDescriptor
    from src.serving import demo

    with _model_lock:
        model = _loaded_model
        info = dict(_active_model_info)
    if model is None:
        return {"loaded": False}
    path = info.get("model_path")
    sha = None
    if path and os.path.exists(path):
        with open(path, "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()
    dim = int(model.observation_space.shape[0])
    probes = np.random.RandomState(2024).normal(0.0, 1.0, size=(8, dim)).astype(np.float32)
    actions = [round(float(np.asarray(model.predict(p, deterministic=True)[0]).flatten()[0]), 4) for p in probes]
    replay = None
    if dim == 9 + demo.STATE_DIM:
        desc = AssetDescriptor.load_yaml("configs/descriptors/residential_battery_10kwh.yaml")
        res = demo.replay_storage(desc, "heatwave_peak", demo.make_policy_fn(model))
        replay = {"scenario": "heatwave_peak", **{k: res["controllers"]["rl_policy"]["summary"][k]
                                                  for k in ("cost_ratio", "peak_ratio")}}
    return {"loaded": True, "model_id": info.get("model_id"), "model_path": path, "sha256": sha,
            "loaded_at_iso": info.get("loaded_at_iso"), "probe_actions": actions, "heatwave_replay": replay}


@app.get("/serving/fingerprint")
def fingerprint_endpoint(user: Optional[AuthUser] = Depends(require_role("viewer"))):
    """Prove which model is serving: file hash, probe outputs and a live replay from memory."""
    return serving_fingerprint()


def _switch_production(model_id: str, approved_by: str, reason: str, action: str, actor_role: str = "approver") -> Dict[str, Any]:
    gate = PromotionGate()
    before = serving_fingerprint()
    result = gate.activate(model_id, approved_by, reason, action=action)
    if result["status"] != "ACTIVATED":
        audit_store.record_audit_event(
            category="governance",
            action=f"{action}_refused",
            actor=approved_by or "unknown",
            role=actor_role,
            outcome="refused",
            target=model_id,
            details={"reason": result.get("reason", "")},
        )
        raise HTTPException(status_code=400, detail=result["reason"])
    load_model()
    after = serving_fingerprint()
    audit_store.record_audit_event(
        category="governance",
        action=action,
        actor=approved_by,
        role=actor_role,
        outcome="success",
        target=model_id,
        details={"from": result.get("from"), "to": result.get("to"), "reason": reason},
    )
    logger.warning(
        f"Production switched {result['from']} -> {result['to']} by {approved_by} ({action})",
        extra={"extra_data": {"from": result["from"], "to": result["to"], "by": approved_by, "reason": reason}},
    )
    return {**result, "before": before, "after": after}


@app.post("/registry/activate")
def activate_endpoint(
    request: ActivateRequest,
    user: Optional[AuthUser] = Depends(require_role("approver")),
):
    """Make a measured, gate-passing version Production and hot-load it."""
    if not request.model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    approver = user.handle if user is not None else (request.approved_by or "")
    return _switch_production(request.model_id, approver, request.reason, "activate", user.role if user else "approver")


@app.post("/registry/rollback-previous")
def rollback_previous_endpoint(
    request: ActivateRequest,
    user: Optional[AuthUser] = Depends(require_role("approver")),
):
    """Roll back to the most recent earlier Production version that was measured and passes the gate."""
    target = PromotionGate().previous_measured()
    if target is None:
        raise HTTPException(status_code=400, detail="No earlier measured Production version that passes the gate. "
                                                    "Choose a version to activate instead.")
    approver = user.handle if user is not None else (request.approved_by or "")
    return _switch_production(target, approver, request.reason, "rollback", user.role if user else "approver")


@app.get("/registry/rollback-status")
def rollback_status_endpoint(user: Optional[AuthUser] = Depends(require_role("auditor"))):
    """Report current production model, rollback target eligibility, and measured KPIs."""
    gate = PromotionGate()
    prod = gate.get_production_model() or {}
    target_id = gate.previous_measured()
    target_eval = None
    if target_id:
        eval_path = os.path.join("models", f"{target_id}_eval.json")
        if os.path.exists(eval_path):
            try:
                with open(eval_path, "r", encoding="utf-8") as fh:
                    target_eval = json.load(fh)
            except Exception:
                target_eval = None
    return {
        "current_production": prod,
        "eligible": target_id is not None,
        "target_model_id": target_id,
        "target_evaluation": target_eval,
        "reason": (
            f"Ready to roll back from {prod.get('model_id', 'unknown')} to measured gate-passing version {target_id}."
            if target_id
            else "No earlier measured Production version passing the safety gate is available on disk."
        ),
    }


@app.get("/registry/events")
def registry_events(
    limit: int = 50,
    user: Optional[AuthUser] = Depends(require_role("auditor")),
):
    """Recent activation, approval, rejection, and rollback events (including refusals), newest first."""
    return {"events": PromotionGate().events(limit)}


@app.post("/rollback")
async def rollback_model_endpoint(user: Optional[AuthUser] = Depends(require_role("approver"))):
    """
    Automated or manual rollback to the previous production model in the registry.
    Restores the previous model pointer in registry_state.json and immediately hot-reloads it.
    """
    from src.registry.gate import PromotionGate
    gate = PromotionGate()
    result = gate.rollback()
    if result.get("status") == "ROLLBACK_SUCCESSFUL":
        reload_ok = True
        reload_err = None
        try:
            load_model()
            audit_store.record_audit_event(
                category="governance",
                action="rollback",
                actor=user.handle if user else "sandbox",
                role=user.role if user else "approver",
                outcome="success",
                target=str(result.get("active_production", "")),
                details={"from": result.get("rolled_back_from")},
            )
            logger.warning(
                f"Production model rolled back cleanly: active model is now {_active_model_info.get('model_id')}",
                extra={"extra_data": result},
            )
        except Exception as e:
            reload_ok = False
            reload_err = str(e)
            logger.warning(f"Warning loading rolled-back model: {e}")
        resp_body = {
            "status": "ROLLBACK_SUCCESSFUL",
            "reloaded": reload_ok,
            "active_model": _active_model_info,
            "registry_rollback_result": result,
        }
        if reload_err:
            resp_body["reload_warning"] = reload_err
        return resp_body
    else:
        raise HTTPException(status_code=400, detail=result.get("reason", "Rollback failed"))


@app.post("/alerts/drift")
async def drift_alert_webhook(
    raw_request: Request,
    user: Optional[AuthUser] = Depends(require_role_or_api_key("auditor")),
):
    """
    Automated feedback loop receiver: handles incoming drift notifications
    from Evidently, continuous traffic monitor, or Prometheus Alertmanager,
    triggers candidate retraining and a safety gate audit. Candidates are staged for
    human approval (POST /registry/approve); the production model is never swapped here.
    Persists all incident records into immutable on-disk storage (logs/drift_incidents.jsonl).
    """
    try:
        payload = await raw_request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    if isinstance(payload, dict) and "alerts" in payload:
        # Native Prometheus Alertmanager webhook payload
        alerts = payload.get("alerts", [])
        alert_names = [a.get("labels", {}).get("alertname", "unknown") for a in alerts]
        firing = [a for a in alerts if a.get("status") == "firing"]
        should_retrain = any("drift" in name.lower() for name in alert_names)
        retrain_result = None
        if should_retrain and firing:
            retrain_result = await asyncio.to_thread(
                execute_autonomous_retrain,
                reason=f"alertmanager_{','.join(alert_names)}",
                drifted_features=alert_names,
            )

        ALERT_DISPATCHES.labels(source="alertmanager").inc()
        return {
            "status": "ALERTMANAGER_PROCESSED",
            "firing_alerts": len(firing),
            "retrain_triggered": should_retrain and bool(firing),
            "retrain_result": retrain_result,
        }

    # Standard DriftAlertRequest or dict
    if isinstance(payload, dict):
        req = DriftAlertRequest(**payload)
    else:
        req = DriftAlertRequest()

    retrain_job_id = None
    retrain_result = None
    if req.trigger_retrain:
        retrain_job_id = f"retrain_{int(time.time())}_{req.dataset_name}"
        retrain_result = await asyncio.to_thread(
            execute_autonomous_retrain,
            reason=req.alert_source,
            drifted_features=req.drifted_features,
        )

    alert_record = {
        "timestamp": time.time(),
        "source": req.alert_source,
        "dataset_name": req.dataset_name,
        "drifted_features": req.drifted_features,
        "n_drifted": req.n_drifted_columns,
        "severity": req.severity,
        "status": "RECEIVED",
        "action_taken": (
            "retrained_pending_approval"
            if (retrain_result and retrain_result.get("status") == "RETRAIN_PENDING_APPROVAL")
            else ("retraining_scheduled" if req.trigger_retrain else "logged_only")
        ),
        "retrain_job_id": retrain_job_id,
    }

    # Persist received incident to on-disk audit log
    record_drift_incident(alert_record)

    if req.trigger_retrain:
        try:
            async def _dispatch_remediation():
                logger.warning(
                    f"Automated drift remediation triggered for '{req.dataset_name}' (severity={req.severity})",
                    extra={
                        "correlation_id": retrain_job_id,
                        "extra_data": {
                            "drifted_features": req.drifted_features,
                            "n_drifted": req.n_drifted_columns,
                            "severity": req.severity,
                        },
                    },
                )
                remediation_event = {
                    "timestamp": time.time(),
                    "retrain_job_id": retrain_job_id,
                    "dataset_name": req.dataset_name,
                    "status": "REMEDIATION_DISPATCHED",
                    "action": "finetune_or_recalibrate_triggered",
                }
                record_drift_incident(remediation_event)

            asyncio.create_task(_dispatch_remediation())
        except Exception as e:
            logger.warning(f"Warning creating async remediation task: {e}")

    ALERT_DISPATCHES.labels(source=req.alert_source).inc()
    return {
        "status": "ALERT_PROCESSED",
        "retrain_triggered": req.trigger_retrain,
        "retrain_job_id": retrain_job_id,
        "retrain_result": retrain_result,
        "alert_summary": alert_record,
    }


@app.get("/monitor/drift/status")
async def get_drift_monitor_status(user: Optional[AuthUser] = Depends(require_role("viewer"))):
    """Retrieve telemetry status and recent distribution stats from the continuous monitor."""
    return _live_drift_monitor.get_status()


@app.post("/monitor/drift/evaluate")
async def force_drift_evaluation(user: Optional[AuthUser] = Depends(require_role("auditor"))):
    """Manually force evaluation of the rolling traffic buffer against baseline."""
    report = _live_drift_monitor.evaluate_drift(force=True)
    audit_store.record_audit_event(
        category="drift",
        action="continuous_drift_evaluate",
        actor=user.handle if user else "sandbox",
        role=user.role if user else "auditor",
        outcome=str(report.get("status", "unknown")).lower(),
        target="live_traffic_buffer",
        details={"drift_detected": report.get("drift_detected"), "n_samples": report.get("n_samples")},
    )
    return report


@app.get("/alerts/drift/history")
async def drift_alert_history(
    limit: int = 50,
    user: Optional[AuthUser] = Depends(require_role("auditor")),
):
    """Retrieve audit history of processed drift incidents from persistent on-disk storage."""
    if not os.path.exists(INCIDENTS_LOG_FILE):
        return {"total_incidents": 0, "incidents": []}
    incidents = []
    try:
        with open(INCIDENTS_LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    incidents.append(json.loads(line))
    except Exception as e:
        logger.warning(f"Error reading {INCIDENTS_LOG_FILE}: {e}")
    return {
        "total_incidents": len(incidents),
        "incidents": incidents[-limit:],
    }


@app.post("/predict", response_model=InferenceResponse)
async def predict(
    request: InferenceRequest,
    user: Optional[AuthUser] = Depends(require_role_or_api_key("viewer")),
):
    """
    Get safe control action for current observation + asset descriptor.
    Enforces strict dimension validation, NaN/Inf fail-closed fallback,
    and runtime physical action bounding [-1.0, 1.0].
    """
    global _loaded_model
    with _model_lock:
        model_ref = _loaded_model
        active_model_id = _active_model_info.get("model_id")
    if model_ref is None:
        try:
            model_ref = load_model()
            with _model_lock:
                active_model_id = _active_model_info.get("model_id")
        except Exception:
            raise HTTPException(status_code=503, detail="Model not loaded. POST /load or POST /reload first.")

    t0 = time.time()
    full_obs = np.array(request.asset_descriptor + request.observation, dtype=np.float32)

    # 1. Dimension Validation
    expected_dim = model_ref.observation_space.shape[0]
    actual_dim = full_obs.shape[0]
    if actual_dim != expected_dim:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Observation dimension mismatch: Model '{active_model_id}' "
                f"expects {expected_dim} features, but received {actual_dim} "
                f"({len(request.asset_descriptor)} descriptor + {len(request.observation)} observation)."
            ),
        )

    # 2. Sensor Corruption & Fail-Closed Fallback (NaN / Inf Check)
    if np.isnan(full_obs).any() or np.isinf(full_obs).any():
        latency = (time.time() - t0) * 1000
        FALLBACK_INVOCATIONS.labels(reason="nan_input").inc()
        action_dim = model_ref.action_space.shape[0] if hasattr(model_ref.action_space, "shape") else 1
        fallback_action = [0.0] * action_dim
        logger.warning(
            "Fail-closed fallback invoked: NaN/Inf detected in sensor telemetry",
            extra={"extra_data": {"reason": "nan_inf_sensor_corruption", "asset_family": request.asset_family}},
        )
        return InferenceResponse(
            action=fallback_action,
            raw_action=fallback_action,
            is_safe=False,
            was_projected=True,
            explanation="Fail-closed fallback: NaN or Inf detected in sensor telemetry. Safe zero-hold applied.",
            latency_ms=round(latency, 2),
        )

    # 3. Continuous Traffic Drift Buffer Ingestion
    try:
        _live_drift_monitor.record_observation(request.observation, asset_family=request.asset_family)
    except Exception as e:
        print(f"[serving] Warning recording live observation into drift monitor: {e}")

    # 4. Model Inference
    action, _ = model_ref.predict(full_obs, deterministic=True)
    latency = (time.time() - t0) * 1000

    INFERENCE_COUNT.labels(asset_family=request.asset_family).inc()
    INFERENCE_LATENCY.observe(latency / 1000)

    # 5. Strict Safety Filter & Physical Projection Layer (Rule 1.2 / 4.2 in AGENTS.md)
    raw_action = action.tolist() if hasattr(action, "tolist") else [float(action)]
    a_low, a_high = -1.0, 1.0
    if len(request.asset_descriptor) >= 5:
        a_low = max(-1.0, float(request.asset_descriptor[3]))
        a_high = min(1.0, float(request.asset_descriptor[4]))
        if a_low > a_high:
            a_low, a_high = -1.0, 1.0

    # State-dependent SOC feasibility projection when SOC is supplied (AGENTS.md §4.2)
    if request.soc is not None and len(request.asset_descriptor) >= 3:
        cap = max(1e-3, float(request.asset_descriptor[0]))
        p_lim = max(1e-3, float(request.asset_descriptor[1]))
        eff = float(np.clip(request.asset_descriptor[2], 0.1, 1.0))
        eta = float(np.sqrt(eff))
        soc_val = float(np.clip(request.soc, 0.0, 1.0))
        max_chg_frac = max(0.0, (0.95 - soc_val) * cap / (1.0 * eta * p_lim))
        max_dis_frac = max(0.0, (soc_val - 0.10) * cap / (1.0 / eta * p_lim))
        a_high = min(a_high, max_chg_frac)
        a_low = max(a_low, -max_dis_frac)
        if a_low > a_high:
            a_low = a_high = 0.0

    clamped_action = np.clip(action, a_low, a_high)
    safe_action = clamped_action.tolist() if hasattr(clamped_action, "tolist") else [float(clamped_action)]
    was_projected = not np.allclose(action, clamped_action, atol=1e-5)

    if was_projected:
        CONSTRAINT_VIOLATIONS.labels(violation_type="action_clamped").inc()
        logger.warning(
            "Safety constraint projection engaged: Action projected to safe physical boundaries",
            extra={"extra_data": {"raw_action": raw_action, "safe_action": safe_action, "bounds": [a_low, a_high]}},
        )
        explanation = f"Raw action projected onto feasible physical boundaries [{a_low:.3f}, {a_high:.3f}]."
    else:
        explanation = "Action within normal physical operating parameters."

    try:
        from src.monitor.activity_logger import activity_logger
        activity_logger.log_inference_event(
            asset_family=request.asset_family,
            scenario_preset="live_api_request",
            inputs={"obs_dim": actual_dim},
            action=safe_action,
            is_safe=True,
            was_projected=was_projected,
            latency_ms=round(latency, 2),
            explanation=explanation,
        )
    except Exception:
        pass

    shadow_res = None
    if _shadow_manager.is_active:
        shadow_res = _shadow_manager.evaluate_shadow(
            full_obs,
            raw_action,
            safe_action,
            a_low,
            a_high,
            asset_family=request.asset_family,
        )

    return InferenceResponse(
        action=safe_action,
        raw_action=raw_action,
        is_safe=True,
        was_projected=was_projected,
        explanation=explanation,
        latency_ms=round(latency, 2),
        shadow=shadow_res,
    )


@app.post("/compatibility/check")
async def check_compatibility(
    request: CompatibilityRequest,
    user: Optional[AuthUser] = Depends(require_role_or_api_key("viewer")),
):
    """Run compatibility assessment for a new asset."""
    from src.assets.schema import AssetDescriptor
    from src.compatibility.checker import CompatibilityChecker
    from src.compatibility.report import format_report

    target = AssetDescriptor.load_yaml(_validate_safe_path(request.descriptor_path, ("configs",)))
    train_descs = [AssetDescriptor.load_yaml(_validate_safe_path(p, ("configs",))) for p in request.training_descriptor_paths]

    checker = CompatibilityChecker(train_descs)
    report = checker.assess(target)

    return {
        "verdict": report.verdict.value,
        "overall_score": report.overall_score,
        "dimension_scores": report.dimension_scores,
        "warnings": report.warnings,
        "recommendations": report.recommendations,
        "nearest_train_asset": report.nearest_train_asset,
        "predicted_transfer_gap": report.predicted_transfer_gap,
        "confidence_score": report.confidence_score,
        "report_text": format_report(report),
    }


@app.post("/transfer/diagnose")
async def diagnose_transfer_failure(
    request: DiagnoseRequest,
    user: Optional[AuthUser] = Depends(require_role_or_api_key("viewer")),
):
    """Diagnose transfer failure root-causes and generate an Asset Optimization Plan."""
    from src.assets.schema import AssetDescriptor
    from src.compatibility.checker import CompatibilityChecker
    from src.transfer.diagnosis import TransferFailureDiagnoser

    target = AssetDescriptor.load_yaml(_validate_safe_path(request.descriptor_path, ("configs",)))
    train_descs = [AssetDescriptor.load_yaml(_validate_safe_path(p, ("configs",))) for p in request.training_descriptor_paths]

    checker = CompatibilityChecker(train_descs)
    compat_report = checker.assess(target)

    actions = np.array(request.actions, dtype=np.float32) if request.actions else np.zeros((24, 1), dtype=np.float32)
    states = (
        np.array(request.states, dtype=np.float32)
        if request.states
        else np.zeros((len(actions), 10), dtype=np.float32)
    )

    diagnoser = TransferFailureDiagnoser()
    diagnosis = diagnoser.diagnose(
        compatibility_report=compat_report,
        eval_kpis=request.eval_kpis,
        action_log=actions,
        state_log=states,
        target_descriptor=target,
    )
    return diagnosis.to_dict()


@app.post("/transfer/evaluate")
async def evaluate_transfer(
    request: TransferRequest,
    user: Optional[AuthUser] = Depends(require_role_or_api_key("viewer")),
):
    """Run zero-shot transfer evaluation."""
    TRANSFER_ATTEMPTS.labels(verdict="attempted").inc()

    from src.pipeline.flows import onboard_new_asset
    with _model_lock:
        active_model_path = _active_model_info.get("model_path")
    if not active_model_path or not os.path.exists(active_model_path):
        resolved_path, _, _ = resolve_active_production_model()
        active_model_path = resolved_path or "models/generalist_sac.zip"

    result = onboard_new_asset(
        descriptor_path=request.descriptor_path,
        generalist_model_path=active_model_path,
        target_scenario=request.target_scenario,
        target_scenario_config=request.target_scenario_config,
        training_descriptors_paths=[
            "configs/descriptors/residential_battery_10kwh.yaml",
            "configs/descriptors/commercial_chiller_50kw.yaml",
            "configs/descriptors/fleet_ev_charger_7kw.yaml",
        ],
    )

    TRANSFER_ATTEMPTS.labels(verdict=result.get("status", "unknown")).inc()
    return result


@app.post("/load")
async def load_model_endpoint(
    model_path: str = "models/generalist_sac.zip",
    algorithm: str = "SAC",
    user: Optional[AuthUser] = Depends(require_role("approver")),
):
    """Load or reload a model for serving."""
    safe_path = _validate_safe_path(model_path, ("models",))
    try:
        load_model(safe_path, algorithm)
        return {"status": "loaded", "model_path": safe_path, "algorithm": algorithm}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")


@app.post("/shadow/telemetry")
async def shadow_telemetry_endpoint(
    request: ShadowTelemetryRequest,
    user: Optional[AuthUser] = Depends(require_role_or_api_key("viewer")),
):
    """
    Sandboxed shadow-mode inference evaluating edge telemetry frame.
    Enforces freshness (>300s), NaN check, fail-closed RBC, and latency SLA (<50ms).
    """
    from src.assets.schema import AssetDescriptor
    desc = AssetDescriptor.load_yaml(_validate_safe_path(request.descriptor_path, ("configs",)))

    frame = TelemetryFrame(
        timestamp=request.timestamp,
        asset_id=request.asset_id,
        sensor_readings=request.sensor_readings,
        schema_version=request.schema_version,
        asset_family=desc.family,
    )

    res = _shadow_gateway.process_telemetry(frame, desc)
    SHADOW_INFERENCES.labels(is_fallback=str(res.is_fallback)).inc()
    if res.is_fallback:
        # Keep Prometheus label cardinality strictly bounded (AGENTS.md §5.2)
        raw_reason = (res.fallback_reason or "").lower()
        if "stale" in raw_reason:
            bounded_reason = "stale_telemetry"
        elif "schema" in raw_reason:
            bounded_reason = "unsupported_schema"
        elif "nan" in raw_reason or "inf" in raw_reason or "corrupted" in raw_reason:
            bounded_reason = "nan_input"
        else:
            bounded_reason = "unknown"
        FALLBACK_INVOCATIONS.labels(reason=bounded_reason).inc()

    return {
        "timestamp": res.timestamp,
        "asset_id": res.asset_id,
        "policy_action": res.policy_action,
        "baseline_action": res.baseline_action,
        "action_divergence": res.action_divergence,
        "is_fallback": res.is_fallback,
        "fallback_reason": res.fallback_reason,
        "latency_ms": res.latency_ms,
        "is_safe": res.is_safe,
        "warnings": res.warnings,
    }


@app.get("/shadow/benchmarks")
async def shadow_benchmarks_endpoint(user: Optional[AuthUser] = Depends(require_role("viewer"))):
    """Return latency SLA benchmarks (P50, P95, P99) and fallback rates."""
    return _shadow_gateway.get_benchmarks()


class ShadowDeployRequest(BaseModel):
    """Deploy a candidate or checkpoint model into the live shadow slot alongside Production."""
    model_config = ConfigDict(protected_namespaces=())
    model_id: Optional[str] = None
    model_path: Optional[str] = None
    algorithm: str = "SAC"
    reason: str = ""


class ShadowPromoteRequest(BaseModel):
    """Promote the currently active shadow model to Production."""
    model_config = ConfigDict(protected_namespaces=())
    approved_by: Optional[str] = None
    reason: str = "Promoted from shadow mode"


def _resolve_shadow_target(model_id: Optional[str], model_path: Optional[str]) -> tuple[str, str]:
    """Resolve and validate (model_id, safe_model_path) for shadow deployment."""
    if model_path:
        safe_path = _validate_safe_path(model_path, ("models",))
        resolved_id = model_id or os.path.splitext(os.path.basename(safe_path))[0]
        return resolved_id, safe_path

    if not model_id:
        raise HTTPException(status_code=400, detail="Either model_id or model_path is required.")

    # Check staged candidates first in case their weights live outside the default filename
    for cand in PromotionGate().list_candidates(limit=100):
        if cand.get("model_id") == model_id and cand.get("model_path"):
            safe_path = _validate_safe_path(cand["model_path"], ("models",))
            return model_id, safe_path

    safe_path = _validate_safe_path(os.path.join("models", f"{model_id}.zip"), ("models",))
    return model_id, safe_path


@app.post("/shadow/deploy")
async def shadow_deploy_endpoint(
    request: ShadowDeployRequest,
    user: Optional[AuthUser] = Depends(require_role("approver")),
):
    """Load a challenger model into shadow mode to mirror live /predict traffic."""
    resolved_id, safe_path = _resolve_shadow_target(request.model_id, request.model_path)
    if not os.path.exists(safe_path):
        raise HTTPException(status_code=404, detail=f"Shadow model weights not found at {safe_path}")

    with _model_lock:
        prod_id = _active_model_info.get("model_id")
    if resolved_id == prod_id:
        raise HTTPException(status_code=400, detail=f"Model '{resolved_id}' is already serving as Production.")

    try:
        shadow_model = _load_sb3_model(safe_path, request.algorithm)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load shadow model: {exc}")

    actor = user.handle if user is not None else "approver"
    status = _shadow_manager.deploy(
        shadow_model,
        model_id=resolved_id,
        model_path=safe_path.replace(os.sep, "/"),
        algorithm=request.algorithm,
        deployed_by=actor,
        reason=request.reason,
    )
    audit_store.record_audit_event(
        category="governance",
        action="shadow_deployed",
        actor=actor,
        role=user.role if user else "approver",
        outcome="active",
        target=resolved_id,
        details={"model_path": safe_path, "reason": request.reason},
    )
    return {
        "status": "SHADOW_DEPLOYED",
        "production_model_id": prod_id,
        "shadow": status,
    }


@app.get("/shadow/status")
async def shadow_status_endpoint(user: Optional[AuthUser] = Depends(require_role("viewer"))):
    """Return active shadow model status, live comparison metrics, and promotion eligibility."""
    status = _shadow_manager.get_status()
    with _model_lock:
        prod_id = _active_model_info.get("model_id")
    shadow_id = status.get("shadow_model_id")
    can_promote = False
    promote_block_reason = None
    if shadow_id:
        gate = PromotionGate()
        pending_match = next(
            (c for c in gate.list_candidates(limit=100) if c.get("model_id") == shadow_id and c.get("status") == "PENDING_APPROVAL"),
            None,
        )
        if pending_match:
            can_promote = pending_match.get("gate_decision") == "PASS"
            if not can_promote:
                promote_block_reason = "Pending candidate failed PromotionGate checks."
        else:
            eval_path = os.path.join("models", f"{shadow_id}_eval.json")
            if os.path.exists(eval_path):
                try:
                    with open(eval_path, encoding="utf-8") as fh:
                        ev = json.load(fh)
                    kpis = {
                        k: ev.get("kpis", {}).get(k)
                        for k in ("cost_total", "daily_peak_average", "discomfort_cold", "discomfort_hot", "unserved_energy")
                    }
                    audit = gate.evaluate_candidate(shadow_id, kpis)
                    can_promote = audit["decision"] == "PASS"
                    if not can_promote:
                        promote_block_reason = "; ".join(audit["violations"])
                except Exception as exc:
                    promote_block_reason = f"Failed to read evaluation file: {exc}"
            else:
                promote_block_reason = f"No measured evaluation file found at {eval_path}."

    return {
        **status,
        "production_model_id": prod_id,
        "can_promote": can_promote,
        "promote_block_reason": promote_block_reason,
    }


@app.post("/shadow/stop")
async def shadow_stop_endpoint(user: Optional[AuthUser] = Depends(require_role("approver"))):
    """Stop shadow mode inference and unload the challenger model."""
    stopped_id = _shadow_manager.stop()
    if stopped_id is None:
        return {"status": "NO_ACTIVE_SHADOW", "stopped_model_id": None}
    actor = user.handle if user is not None else "approver"
    audit_store.record_audit_event(
        category="governance",
        action="shadow_stopped",
        actor=actor,
        role=user.role if user else "approver",
        outcome="stopped",
        target=stopped_id,
    )
    return {"status": "SHADOW_STOPPED", "stopped_model_id": stopped_id}


@app.post("/shadow/promote")
async def shadow_promote_endpoint(
    request: ShadowPromoteRequest,
    user: Optional[AuthUser] = Depends(require_role("approver")),
):
    """Promote the currently active shadow challenger model to Production (enforcing PromotionGate)."""
    shadow_id = _shadow_manager.active_model_id
    if not shadow_id:
        raise HTTPException(status_code=400, detail="No active shadow model to promote.")

    approver = user.handle if user is not None else (request.approved_by or "")
    actor_role = user.role if user else "approver"
    shadow_snapshot = _shadow_manager.get_status()

    gate = PromotionGate()
    pending_match = next(
        (c for c in gate.list_candidates(limit=100) if c.get("model_id") == shadow_id and c.get("status") == "PENDING_APPROVAL"),
        None,
    )
    if pending_match:
        result = gate.approve_candidate(shadow_id, approver)
        if result.get("status") == "APPROVAL_FAILED":
            raise HTTPException(status_code=400, detail=result.get("reason", "Approval failed"))
        if not result.get("promoted"):
            raise HTTPException(status_code=400, detail=f"Shadow model failed safety gate: {result.get('violations')}")
        try:
            load_model()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Promoted but failed to load model: {exc}")
        promotion_info = result
    else:
        promotion_info = _switch_production(
            shadow_id,
            approver,
            request.reason,
            "promote_from_shadow",
            actor_role,
        )

    _shadow_manager.stop()
    audit_store.record_audit_event(
        category="governance",
        action="shadow_promoted",
        actor=approver or "approver",
        role=actor_role,
        outcome="promoted",
        target=shadow_id,
        details={
            "reason": request.reason,
            "shadow_metrics": shadow_snapshot.get("metrics", {}),
        },
    )
    return {
        "status": "SHADOW_PROMOTED_TO_PRODUCTION",
        "promoted_model_id": shadow_id,
        "shadow_metrics": shadow_snapshot.get("metrics", {}),
        "active_model": _active_model_info,
        "promotion": promotion_info,
    }


@app.post("/district/coordinate")
async def district_coordinate_endpoint(
    request: DistrictCoordinateRequest,
    user: Optional[AuthUser] = Depends(require_role_or_api_key("viewer")),
):
    """
    Multi-building district microgrid coordination under feeder constraints.
    """
    from src.assets.schema import AssetDescriptor
    from src.envs.district_coordinator import BuildingNode, DistrictGridCoordinator

    # Load representative building fleet
    descs = [
        AssetDescriptor.load_yaml("configs/descriptors/residential_battery_10kwh.yaml"),
        AssetDescriptor.load_yaml("configs/descriptors/commercial_chiller_50kw.yaml"),
        AssetDescriptor.load_yaml("configs/descriptors/fleet_ev_charger_7kw.yaml"),
    ]

    buildings = [
        BuildingNode(
            building_id="bldg_residential_01", building_type="residential",
            descriptors=[descs[0]],
            base_load_profile=[2.0 + np.sin(h / 3) * 1.5 for h in range(24)],
            pv_generation_profile=[max(0.0, 15.0 * np.sin(np.pi * (h - 6) / 12)) if 6 <= h <= 18 else 0.0 for h in range(24)],
            priority_weight=1.0,
        ),
        BuildingNode(
            building_id="bldg_commercial_02", building_type="commercial",
            descriptors=[descs[1]],
            base_load_profile=[18.0 if 9 <= h <= 18 else 4.0 for h in range(24)],
            pv_generation_profile=[0.0] * 24,
            priority_weight=1.2,
        ),
        BuildingNode(
            building_id="bldg_ev_depot_03", building_type="ev_depot",
            descriptors=[descs[2]],
            base_load_profile=[1.0] * 24,
            pv_generation_profile=[0.0] * 24,
            priority_weight=1.5,
        ),
    ]

    coordinator = DistrictGridCoordinator(buildings, feeder_capacity_kw=request.feeder_capacity_kw)
    result = coordinator.dispatch_timestep(request.hour, request.requested_actions)
    DISTRICT_COORDINATIONS.labels(is_constrained=str(result.is_constrained).lower()).inc()

    return {
        "hour": int(result.hour),
        "uncoordinated_demand_kw": float(result.uncoordinated_demand_kw),
        "coordinated_demand_kw": float(result.coordinated_demand_kw),
        "feeder_capacity_kw": float(result.feeder_capacity_kw),
        "curtailment_kw": float(result.curtailment_kw),
        "is_constrained": bool(result.is_constrained),
        "building_dispatches": {
            b_id: {k: float(val) for k, val in b_dict.items()}
            for b_id, b_dict in result.building_dispatches.items()
        },
        "voltage_stability_pu": float(result.voltage_stability_pu),
        "carbon_emissions_kg": float(result.carbon_emissions_kg),
        "district_cost_inr": float(result.district_cost_inr),
    }


def _read_prometheus_counter_totals(counter: Counter) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    try:
        for metric in counter.collect():
            for sample in metric.samples:
                if sample.name.endswith("_total"):
                    label_key = ",".join(f"{k}={v}" for k, v in sorted(sample.labels.items())) or "total"
                    totals[label_key] = float(sample.value)
    except Exception:
        pass
    return totals


def _compute_latency_stats(latencies: List[float]) -> Dict[str, float]:
    if not latencies:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }


@app.get("/observability/summary")
async def observability_summary(user: Optional[AuthUser] = Depends(require_role("viewer"))) -> Dict[str, Any]:
    """Real-time Model Operations & Observability summary backed by live telemetry and logs."""
    from src.monitor.activity_logger import ACTIVITY_LOG_FILE, activity_logger
    from src.serving import demo

    gate = PromotionGate()
    prod_entry = gate.get_production_model()
    candidates = gate.list_candidates(limit=100)
    pending_count = sum(1 for c in candidates if c.get("status") == "PENDING_APPROVAL")

    # Merge in-memory ring buffer and persistent JSONL activity log
    mem_acts = list(reversed(activity_logger.get_recent_activities(limit=50)))
    disk_acts = read_recent_jsonl(ACTIVITY_LOG_FILE, limit=100)
    seen_ts = set()
    executions: List[Dict[str, Any]] = []
    for row in mem_acts + disk_acts:
        key = (row.get("timestamp"), row.get("asset_family"), tuple(row.get("action", [])))
        if key in seen_ts:
            continue
        seen_ts.add(key)
        executions.append(row)
    executions.sort(key=lambda r: float(r.get("timestamp", 0)), reverse=True)
    recent_executions = executions[:40]

    # Compute latency & safety stats from real execution logs + Prometheus counters
    inf_by_family_raw = _read_prometheus_counter_totals(INFERENCE_COUNT)
    by_family: Dict[str, int] = {}
    for k, v in inf_by_family_raw.items():
        fam = k.split("=", 1)[1] if "=" in k else k
        by_family[fam] = by_family.get(fam, 0) + int(v)
    if not by_family and executions:
        for ex in executions:
            fam = str(ex.get("asset_family", "unknown"))
            by_family[fam] = by_family.get(fam, 0) + 1

    prom_total = sum(by_family.values())
    total_inferences = max(prom_total, len(executions))

    violation_totals = _read_prometheus_counter_totals(CONSTRAINT_VIOLATIONS)
    fallback_totals = _read_prometheus_counter_totals(FALLBACK_INVOCATIONS)
    projected_prom = int(sum(violation_totals.values()))
    fallback_prom = int(sum(fallback_totals.values()))

    projected_exec = sum(1 for ex in executions if ex.get("was_projected"))
    unsafe_exec = sum(1 for ex in executions if ex.get("is_safe") is False)

    projected_count = max(projected_prom, projected_exec)
    fallback_count = max(fallback_prom, unsafe_exec)
    safe_count = max(0, total_inferences - fallback_count)
    safe_rate_pct = round(100.0 * safe_count / total_inferences, 2) if total_inferences else 100.0

    shadow_bench = _shadow_gateway.get_benchmarks()
    exec_latencies = [float(ex["latency_ms"]) for ex in executions if ex.get("latency_ms") is not None]
    latency_stats = _compute_latency_stats(exec_latencies)
    if shadow_bench.get("total_evaluations", 0) > 0 and not exec_latencies:
        latency_stats = {
            "p50_ms": shadow_bench.get("p50_ms", 0.0),
            "p95_ms": shadow_bench.get("p95_ms", 0.0),
            "p99_ms": shadow_bench.get("p99_ms", 0.0),
            "mean_ms": shadow_bench.get("mean_ms", 0.0),
        }

    # Recent warnings/errors from serving.log and drift incidents
    serving_warnings: List[Dict[str, Any]] = []
    for entry in read_recent_jsonl(LOG_FILE, limit=120):
        lvl = str(entry.get("level", "")).upper()
        if lvl in {"WARNING", "ERROR", "CRITICAL"}:
            serving_warnings.append({
                "timestamp_iso": entry.get("timestamp", ""),
                "level": lvl,
                "source": "serving_api",
                "message": entry.get("message", ""),
            })
        if len(serving_warnings) >= 20:
            break

    drift_incidents = read_recent_jsonl(INCIDENTS_LOG_FILE, limit=20)
    drift_status = _live_drift_monitor.get_status()
    versions_info = demo.list_versions()
    role_level = ROLE_HIERARCHY.get(user.role, 0) if user else 3

    return {
        "health": {
            "status": "healthy" if _loaded_model is not None else "degraded",
            "model_loaded": _loaded_model is not None,
            "uptime_seconds": round(time.time() - _startup_time, 1),
            "active_model": dict(_active_model_info),
            "drift_monitor": drift_status,
        },
        "metrics": {
            "total_inferences": total_inferences,
            "safe_inferences": safe_count,
            "safe_rate_pct": safe_rate_pct,
            "projected_count": projected_count,
            "fallback_count": fallback_count,
            "fallback_breakdown": fallback_totals,
            "by_asset_family": by_family,
            "shadow_benchmarks": shadow_bench,
            "latency": latency_stats,
        },
        "latency_series": [
            {
                "timestamp_iso": ex.get("timestamp_iso", ""),
                "latency_ms": ex.get("latency_ms", 0.0),
                "asset_family": ex.get("asset_family", "unknown"),
                "was_projected": bool(ex.get("was_projected")),
                "is_safe": bool(ex.get("is_safe", True)),
            }
            for ex in reversed(recent_executions[:25])
        ],
        "recent_executions": recent_executions,
        "errors_and_alerts": {
            "serving_warnings": serving_warnings,
            "drift_incidents": drift_incidents,
        },
        "governance_summary": {
            "pending_approvals": pending_count,
            "production_model": prod_entry,
            "versions_count": len(versions_info.get("versions", [])),
            "recent_events": (
                (
                    gate.events(10)
                    or [
                        {
                            "event": ev.get("action", "governance_event"),
                            "model_id": ev.get("target") or "–",
                            "by": ev.get("actor", "system"),
                            "reason": ev.get("outcome", ""),
                            "at_iso": ev.get("timestamp_iso", ""),
                        }
                        for ev in audit_store.get_audit_events(limit=10, category="governance")
                    ]
                )
                if role_level >= 2
                else []
            ),
        },
    }


def _unified_audit_records(limit: int = 200, category: Optional[str] = None) -> List[Dict[str, Any]]:
    """Combine audit_store events, registry governance events, and drift incidents into one timeline."""
    records = audit_store.get_audit_events(limit=limit, category=None)
    gate = PromotionGate()
    for ev in gate.events(limit=100):
        records.append({
            "timestamp": ev.get("at", 0.0),
            "timestamp_iso": ev.get("at_iso", ""),
            "category": "registry",
            "action": ev.get("event", "registry_event"),
            "actor": ev.get("by", "unknown"),
            "role": "approver",
            "outcome": "refused" if "refused" in str(ev.get("event", "")) else "success",
            "target": ev.get("model_id"),
            "details": {k: v for k, v in ev.items() if k not in {"at", "at_iso", "event", "by", "model_id"}},
        })
    for inc in read_recent_jsonl(INCIDENTS_LOG_FILE, limit=50):
        records.append({
            "timestamp": inc.get("timestamp", 0.0),
            "timestamp_iso": inc.get("timestamp_iso", ""),
            "category": "drift",
            "action": inc.get("status", "DRIFT_INCIDENT"),
            "actor": inc.get("source", "monitor"),
            "role": "system",
            "outcome": inc.get("action_taken", "logged"),
            "target": inc.get("dataset_name"),
            "details": {"severity": inc.get("severity"), "drifted_features": inc.get("drifted_features", [])},
        })
    if category and category != "all":
        records = [r for r in records if r.get("category") == category]
    records.sort(key=lambda r: float(r.get("timestamp") or 0.0), reverse=True)
    return records[:limit]


@app.get("/audit/overview")
async def audit_overview(
    category: str = "all",
    limit: int = 150,
    user: Optional[AuthUser] = Depends(require_role("auditor")),
) -> Dict[str, Any]:
    """Auditor/Approver governance, audit trail, resource access monitor, and compliance status."""
    settings = get_auth_settings()
    gate = PromotionGate()
    prod = gate.get_production_model() or {}
    candidates = gate.list_candidates(limit=50)
    audit_events = _unified_audit_records(limit=limit, category=category)
    access_summary = audit_store.get_access_summary(limit=500)
    access_events = audit_store.get_access_events(limit=150)

    policies = [
        {"id": "GOV-01", "name": "Human approval for production models", "in_place": True,
         "evidence": f"Current Production: {prod.get('model_id', 'none')} · {len(candidates)} staged records"},
        {"id": "GOV-02", "name": "Fixed safety promotion thresholds", "in_place": True,
         "evidence": "Cost ≤ 1.05 · Peak ≤ 1.05 · Discomfort = 0 · Unserved EV = 0"},
        {"id": "GOV-03", "name": "Runtime safety projection & fail-closed fallback", "in_place": True,
         "evidence": "[-1, 1] clamp + SOC feasibility projection + NaN/stale >300s RBC fallback"},
        {"id": "GOV-04", "name": "Simulation-only sandbox boundary", "in_place": True,
         "evidence": "No live electrical or grid hardware actuation"},
        {"id": "GOV-05", "name": "Multi-seed statistical evaluation (5 seeds)", "in_place": True,
         "evidence": "Evaluated across seeds 11, 22, 33, 44, 55"},
        {"id": "GOV-06", "name": "Role-based access control (Viewer / Auditor / Approver)", "in_place": settings.auth_required,
         "evidence": "GitHub OAuth PKCE + HS256 JWT" if settings.github_configured else "Auth optional in local sandbox"},
        {"id": "GOV-07", "name": "Persistent access & governance audit trail", "in_place": True,
         "evidence": f"{access_summary['total_events']} access records · {len(audit_events)} audit entries"},
    ]

    return {
        "access_summary": access_summary,
        "access_events": access_events,
        "audit_events": audit_events,
        "candidates": candidates,
        "registry_events": gate.events(50),
        "policies": policies,
    }


@app.get("/audit/export")
async def audit_export(
    format: str = "json",
    category: str = "all",
    user: Optional[AuthUser] = Depends(require_role("auditor")),
) -> Response:
    """Download compliance & audit report in JSON or CSV format."""
    rows = _unified_audit_records(limit=500, category=category)
    audit_store.record_audit_event(
        category="audit",
        action="compliance_report_exported",
        actor=user.handle if user else "sandbox",
        role=user.role if user else "auditor",
        outcome="success",
        target=f"format={format}",
        details={"rows_exported": len(rows), "category": category},
    )
    if format.lower() == "csv":
        csv_text = export_audit_csv(rows)
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="energy_rl_audit_report.csv"'},
        )
    payload = {
        "generated_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exported_by": user.handle if user else "sandbox",
        "category": category,
        "total_records": len(rows),
        "records": rows,
    }
    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="energy_rl_audit_report.json"'},
    )


class PageViewRequest(BaseModel):
    page: str


PAGE_MIN_ROLE: Dict[str, str] = {
    "overview": "viewer",
    "use": "viewer",
    "reuse": "viewer",
    "observability": "viewer",
    "drift": "viewer",
    "audit": "auditor",
    "approvals": "approver",
    "governance": "viewer",
    "gov_overview": "viewer",
    "gov_models": "viewer",
    "gov_audit": "auditor",
    "gov_lineage": "viewer",
    "gov_rbac": "viewer",
    "gov_raci": "viewer",
    "gov_policies": "viewer",
    "gov_approvals": "viewer",
    "gov_risks": "viewer",
    "gov_cards": "viewer",
    "gov_violations": "viewer",
    "gov_incidents": "viewer",
}


@app.post("/audit/page-view")
async def record_page_view(
    req: PageViewRequest,
    request: Request,
    user: Optional[AuthUser] = Depends(require_role("viewer")),
) -> Dict[str, Any]:
    """Validate page-level permission and record authenticated dashboard navigation."""
    page = req.page.strip().lower()
    if page not in PAGE_MIN_ROLE:
        raise HTTPException(status_code=404, detail=f"Unknown page '{page}'")
    min_role = PAGE_MIN_ROLE[page]
    settings = get_auth_settings()
    if settings.auth_required and user is not None:
        if ROLE_HIERARCHY.get(user.role, 0) < ROLE_HIERARCHY[min_role]:
            audit_store.record_audit_event(
                category="auth",
                action="page_access_denied",
                actor=user.handle,
                role=user.role,
                outcome="forbidden",
                target=f"/app/{page}",
                details={"required_role": min_role},
            )
            raise HTTPException(
                status_code=403,
                detail=f"Access restricted: role '{min_role}' required for /app/{page} (current role: '{user.role}').",
            )
    return {"allowed": True, "page": page}


def _validate_safe_path(user_path: str, allowed_roots: tuple[str, ...]) -> str:
    """Resolve a user-supplied relative path and ensure it stays within allowed workspace directories."""
    if not user_path or os.path.isabs(user_path):
        raise HTTPException(status_code=400, detail=f"Path must be relative to workspace: '{user_path}'")
    base = os.path.abspath(".")
    resolved = os.path.abspath(os.path.join(base, user_path))
    for root in allowed_roots:
        root_abs = os.path.abspath(os.path.join(base, root))
        if resolved == root_abs or resolved.startswith(root_abs + os.sep):
            return user_path
    raise HTTPException(status_code=403, detail=f"Access denied: path '{user_path}' is outside allowed directories.")


def _demo_get_model():
    """Return the loaded serving model for the presentation simulator, loading it if needed."""
    with _model_lock:
        m = _loaded_model
    if m is None:
        m = load_model()
    return m


def _governance_policy_snapshot() -> tuple[Any, Dict[str, Any]]:
    """Read the active policy and its identity together for governance explanations."""
    with _model_lock:
        return _loaded_model, dict(_active_model_info)


app.include_router(build_auth_router())
app.include_router(build_demo_router(_demo_get_model, lambda: _active_model_info))
app.include_router(build_model_intelligence_router())
app.include_router(build_governance_router(_governance_policy_snapshot))


STATIC_DIR = os.getenv("STATIC_DIR", "static")
SIMULATOR_PAGE = os.path.join(STATIC_DIR, "simulator", "index.html")


def _serve_app_page(request: Request, page_name: str) -> Response:
    """Serve the multi-page web application with server-side RBAC enforcement on direct URL navigation."""
    if page_name not in PAGE_MIN_ROLE:
        raise HTTPException(status_code=404, detail=f"Unknown page '/app/{page_name}'")
    if not os.path.isfile(SIMULATOR_PAGE):
        raise HTTPException(status_code=404, detail=f"Application shell not found at {SIMULATOR_PAGE}")

    settings = get_auth_settings()
    if settings.auth_required:
        user = try_get_authenticated_user(request)
        if user is not None:
            min_role = PAGE_MIN_ROLE[page_name]
            user_level = ROLE_HIERARCHY.get(user.role, 0)
            if user_level < ROLE_HIERARCHY[min_role]:
                audit_store.record_audit_event(
                    category="auth",
                    action="direct_url_denied",
                    actor=user.handle,
                    role=user.role,
                    outcome="forbidden",
                    target=f"/app/{page_name}",
                    details={"required_role": min_role},
                )
                return HTMLResponse(
                    content=(
                        f"<!doctype html><html><head><meta charset='utf-8'><title>403 Access Restricted</title>"
                        f"<link rel='stylesheet' href='/static/simulator/app_shell.css'></head>"
                        f"<body class='denied-body'><main class='denied-card'>"
                        f"<p class='denied-code'>403 · ACCESS RESTRICTED</p>"
                        f"<h1>Permission required for <code>/app/{page_name}</code></h1>"
                        f"<p>Signed in as <strong>@{user.login}</strong> (role: <code>{user.role}</code>). "
                        f"This page requires the <code>{min_role}</code> role.</p>"
                        f"<a class='btn btn--primary' href='/app'>Return to authorized dashboard</a>"
                        f"</main></body></html>"
                    ),
                    status_code=403,
                )
    return FileResponse(SIMULATOR_PAGE, media_type="text/html")


@app.get("/")
async def root_redirect() -> RedirectResponse:
    """Redirect root URL to the multi-page ControlOps application."""
    return RedirectResponse(url="/app", status_code=302)


@app.get("/app")
async def app_overview_page(request: Request) -> Response:
    """Serve the multi-page application overview & role dashboard."""
    return _serve_app_page(request, "overview")


@app.get("/app/{page_name}")
async def app_subpage(page_name: str, request: Request) -> Response:
    """Serve a named application page with direct-URL RBAC enforcement."""
    return _serve_app_page(request, page_name.strip().lower())


@app.get("/sim")
async def simulator_page() -> FileResponse:
    """Serve the interactive Energy RL ControlOps application entry point.

    Raises:
        HTTPException: 404 if the application page has not been built into STATIC_DIR.
    """
    if not os.path.isfile(SIMULATOR_PAGE):
        raise HTTPException(status_code=404, detail=f"Simulator page not found at {SIMULATOR_PAGE}")
    return FileResponse(SIMULATOR_PAGE, media_type="text/html")


# Mount static assets only when the directory exists: StaticFiles raises at import
# time otherwise, which would stop the API from starting on a fresh clone or in CI.
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
else:
    logger.info(f"Static directory '{STATIC_DIR}' not found; /static mount skipped.")


@app.get("/metrics")
async def metrics():
    """Prometheus-compatible metrics endpoint."""
    return Response(content=generate_latest(), media_type="text/plain")


