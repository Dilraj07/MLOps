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
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter, Histogram, generate_latest
from pydantic import BaseModel
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, Response

from src.monitor.continuous_monitor import LiveTrafficDriftMonitor
from src.registry.gate import PromotionGate
from src.serving.demo_routes import build_demo_router
from src.serving.logger import logger
from src.serving.shadow_mode import ShadowModeGateway, TelemetryFrame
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

# ── Shadow Gateway Instance ──
_shadow_gateway = ShadowModeGateway()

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
            train_and_save_generalist(output_path=candidate_path, total_timesteps=retrain_timesteps)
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
        return env_path, os.getenv("SERVE_MODEL_ALGO", "SAC"), "env_configured_model"

    # 3. Known production checkpoints
    for candidate in ["models/generalist_sac.zip", "models/sac_cz1.zip"]:
        if os.path.exists(candidate):
            return candidate, "SAC", os.path.splitext(os.path.basename(candidate))[0]

    return None, "SAC", None


def load_model(model_path: Optional[str] = None, algorithm: str = "SAC", model_id: Optional[str] = None):
    """Load a trained model for serving, with dynamic resolution fallback and thread-safety."""
    global _loaded_model, _model_algorithm, _active_model_info
    if model_path is None:
        resolved_path, resolved_algo, resolved_id = resolve_active_production_model()
        if resolved_path is None or not os.path.exists(resolved_path):
            print("[serving] No model checkpoint found on disk. Bootstrapping baseline production policy...")
            os.makedirs("models", exist_ok=True)
            from src.training.train_generalist_runner import train_and_save_generalist
            bootstrap_path = "models/generalist_sac.zip"
            train_and_save_generalist(output_path=bootstrap_path, total_timesteps=300)
            resolved_path = bootstrap_path
            resolved_algo = "SAC"
            resolved_id = "generalist_sac"
        model_path = resolved_path
        algorithm = resolved_algo
        model_id = resolved_id

    from stable_baselines3 import PPO, SAC
    AlgClass = SAC if algorithm == "SAC" else PPO
    # Avoid allocating huge training replay buffers (e.g. 300k steps) during inference serving
    load_kwargs: Dict[str, Any] = {"custom_objects": {"buffer_size": 1}} if algorithm == "SAC" else {}
    new_model = AlgClass.load(model_path, **load_kwargs)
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
            "framework": "Stable-Baselines3 2.5 / PyTorch 2.6",
            "description": f"Active production policy ({algorithm}) serving real-time inferences with Box([-1.0, 1.0]) safety projection and fail-closed zero-action fallback safeguards.",
            "action_space": "Continuous Box([-1.0], [1.0])",
            "observation_dim": obs_dim,
            "loaded_at": now_ts,
            "loaded_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts)),
        })
    return _loaded_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager replacing deprecated @app.on_event handlers."""
    global _startup_time
    _startup_time = time.time()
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

# Production CORS: allow localhost ports and Docker internal networks
ALLOWED_ORIGINS = [
    "http://localhost:3000",   # Grafana
    "http://127.0.0.1:3000",
    "http://localhost:8501",   # Streamlit UI
    "http://127.0.0.1:8501",
    "http://localhost:8000",   # Serving API
    "http://127.0.0.1:8000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def combined_logging_and_security_middleware(request: Request, call_next):
    """Production request pipeline: handles API key verification, tracing, and structured logging."""
    configured_key = os.getenv("API_KEY")
    if configured_key:
        exempt_paths = ["/health", "/ready", "/metrics", "/docs", "/openapi.json"]
        # The simulator page and its static assets carry no data; /demo/* stays protected.
        is_public_asset = request.url.path == "/sim" or request.url.path.startswith("/static/")
        if request.url.path not in exempt_paths and not is_public_asset:
            client_key = request.headers.get("X-API-Key")
            if client_key != configured_key:
                return Response(
                    content=json.dumps({"detail": "Unauthorized: Invalid or missing X-API-Key header"}),
                    status_code=401,
                    media_type="application/json",
                )

    corr_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
    t_start = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - t_start) * 1000
    response.headers["X-Correlation-ID"] = corr_id
    response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"

    if request.url.path not in ["/metrics"]:
        logger.info(
            f"{request.method} {request.url.path} [{response.status_code}] {duration_ms:.2f}ms",
            extra={
                "correlation_id": corr_id,
                "extra_data": {
                    "path": request.url.path,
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
async def metadata():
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
    approved_by: str


@app.post("/registry/approve")
async def approve_candidate_endpoint(request: ApproveCandidateRequest):
    """
    Promote a PENDING_APPROVAL candidate to Production after explicit human approval,
    then hot-reload it. The candidate's KPIs are re-audited by the PromotionGate.
    """
    gate = PromotionGate()
    result = gate.approve_candidate(request.candidate_id, request.approved_by)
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
    logger.warning(
        f"Candidate {request.candidate_id} promoted to Production by {request.approved_by}",
        extra={"extra_data": {"candidate_id": request.candidate_id, "approved_by": request.approved_by}},
    )
    return {"status": "APPROVED_AND_PROMOTED", "active_model": _active_model_info, "promotion": result}


@app.post("/reload")
async def reload_model_endpoint():
    """Hot-reload the active production model from the registry without restarting the server."""
    try:
        load_model()
        return {
            "status": "RELOAD_SUCCESSFUL",
            "active_model": _active_model_info,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {e}")


class ActivateRequest(BaseModel):
    """Switch Production to a measured version (or roll back), with a named approver."""
    model_id: Optional[str] = None
    approved_by: str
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
def fingerprint_endpoint():
    """Prove which model is serving: file hash, probe outputs and a live replay from memory."""
    return serving_fingerprint()


def _switch_production(model_id: str, approved_by: str, reason: str, action: str) -> Dict[str, Any]:
    gate = PromotionGate()
    before = serving_fingerprint()
    result = gate.activate(model_id, approved_by, reason, action=action)
    if result["status"] != "ACTIVATED":
        raise HTTPException(status_code=400, detail=result["reason"])
    load_model()
    after = serving_fingerprint()
    logger.warning(
        f"Production switched {result['from']} -> {result['to']} by {approved_by} ({action})",
        extra={"extra_data": {"from": result["from"], "to": result["to"], "by": approved_by, "reason": reason}},
    )
    return {**result, "before": before, "after": after}


@app.post("/registry/activate")
def activate_endpoint(request: ActivateRequest):
    """Make a measured, gate-passing version Production and hot-load it."""
    if not request.model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    return _switch_production(request.model_id, request.approved_by, request.reason, "activate")


@app.post("/registry/rollback-previous")
def rollback_previous_endpoint(request: ActivateRequest):
    """Roll back to the most recent earlier Production version that was measured and passes the gate."""
    target = PromotionGate().previous_measured()
    if target is None:
        raise HTTPException(status_code=400, detail="No earlier measured Production version that passes the gate. "
                                                    "Choose a version to activate instead.")
    return _switch_production(target, request.approved_by, request.reason, "rollback")


@app.get("/registry/events")
def registry_events(limit: int = 50):
    """Recent activation and rollback events (including refusals), newest first."""
    return {"events": PromotionGate().events(limit)}


@app.post("/rollback")
async def rollback_model_endpoint():
    """
    Automated or manual rollback to the previous production model in the registry.
    Restores the previous model pointer in registry_state.json and immediately hot-reloads it.
    """
    from src.registry.gate import PromotionGate
    gate = PromotionGate()
    result = gate.rollback()
    if result.get("status") == "ROLLBACK_SUCCESSFUL":
        try:
            load_model()
            logger.warning(
                f"Production model rolled back cleanly: active model is now {_active_model_info.get('model_id')}",
                extra={"extra_data": result},
            )
        except Exception as e:
            logger.warning(f"Warning loading rolled-back model: {e}")
        return {
            "status": "ROLLBACK_SUCCESSFUL",
            "active_model": _active_model_info,
            "registry_rollback_result": result,
        }
    else:
        raise HTTPException(status_code=400, detail=result.get("reason", "Rollback failed"))


@app.post("/alerts/drift")
async def drift_alert_webhook(raw_request: Request):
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
async def get_drift_monitor_status():
    """Retrieve telemetry status and recent distribution stats from the continuous monitor."""
    return _live_drift_monitor.get_status()


@app.post("/monitor/drift/evaluate")
async def force_drift_evaluation():
    """Manually force evaluation of the rolling traffic buffer against baseline."""
    report = _live_drift_monitor.evaluate_drift(force=True)
    return report


@app.get("/alerts/drift/history")
async def drift_alert_history(limit: int = 50):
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
async def predict(request: InferenceRequest):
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

    return InferenceResponse(
        action=safe_action,
        raw_action=raw_action,
        is_safe=True,
        was_projected=was_projected,
        explanation=explanation,
        latency_ms=round(latency, 2),
    )


@app.post("/compatibility/check")
async def check_compatibility(request: CompatibilityRequest):
    """Run compatibility assessment for a new asset."""
    from src.assets.schema import AssetDescriptor
    from src.compatibility.checker import CompatibilityChecker
    from src.compatibility.report import format_report

    target = AssetDescriptor.load_yaml(request.descriptor_path)
    train_descs = [AssetDescriptor.load_yaml(p) for p in request.training_descriptor_paths]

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
async def diagnose_transfer_failure(request: DiagnoseRequest):
    """Diagnose transfer failure root-causes and generate an Asset Optimization Plan."""
    from src.assets.schema import AssetDescriptor
    from src.compatibility.checker import CompatibilityChecker
    from src.transfer.diagnosis import TransferFailureDiagnoser

    target = AssetDescriptor.load_yaml(request.descriptor_path)
    train_descs = [AssetDescriptor.load_yaml(p) for p in request.training_descriptor_paths]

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
async def evaluate_transfer(request: TransferRequest):
    """Run zero-shot transfer evaluation."""
    TRANSFER_ATTEMPTS.labels(verdict="attempted").inc()

    from src.pipeline.flows import onboard_new_asset
    result = onboard_new_asset(
        descriptor_path=request.descriptor_path,
        generalist_model_path="models/generalist_sac.zip",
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
async def load_model_endpoint(model_path: str = "models/generalist_sac.zip",
                                algorithm: str = "SAC"):
    """Load or reload a model for serving."""
    try:
        load_model(model_path, algorithm)
        return {"status": "loaded", "model_path": model_path, "algorithm": algorithm}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")


@app.post("/shadow/telemetry")
async def shadow_telemetry_endpoint(request: ShadowTelemetryRequest):
    """
    Sandboxed shadow-mode inference evaluating edge telemetry frame.
    Enforces freshness (>300s), NaN check, fail-closed RBC, and latency SLA (<50ms).
    """
    from src.assets.schema import AssetDescriptor
    desc = AssetDescriptor.load_yaml(request.descriptor_path)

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
async def shadow_benchmarks_endpoint():
    """Return latency SLA benchmarks (P50, P95, P99) and fallback rates."""
    return _shadow_gateway.get_benchmarks()


@app.post("/district/coordinate")
async def district_coordinate_endpoint(request: DistrictCoordinateRequest):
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


def _demo_get_model():
    """Return the loaded serving model for the presentation simulator, loading it if needed."""
    if _loaded_model is None:
        load_model()
    return _loaded_model


app.include_router(build_demo_router(_demo_get_model, lambda: _active_model_info))


STATIC_DIR = os.getenv("STATIC_DIR", "static")
SIMULATOR_PAGE = os.path.join(STATIC_DIR, "simulator", "index.html")


@app.get("/sim")
async def simulator_page() -> FileResponse:
    """Serve the interactive Digital Twin Simulator single-page application.

    Raises:
        HTTPException: 404 if the simulator page has not been built into STATIC_DIR.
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


