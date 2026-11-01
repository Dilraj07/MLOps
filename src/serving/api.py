"""
FastAPI server for policy inference and transfer evaluation.
Exports Prometheus-compatible metrics for monitoring.
"""
import os
import time
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import Response

app = FastAPI(title="Energy RL Controller API", version="1.0.0")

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

# ── Model Loading ──
_loaded_model = None
_model_algorithm = "SAC"


def load_model(model_path: str = "models/generalist_sac.zip", algorithm: str = "SAC"):
    """Load a trained model for serving."""
    global _loaded_model, _model_algorithm
    from stable_baselines3 import SAC, PPO
    AlgClass = SAC if algorithm == "SAC" else PPO
    _loaded_model = AlgClass.load(model_path)
    _model_algorithm = algorithm
    return _loaded_model


# ── Request/Response Models ──
class InferenceRequest(BaseModel):
    observation: List[float]
    asset_descriptor: List[float]
    asset_family: str = "unknown"


class InferenceResponse(BaseModel):
    action: List[float]
    is_safe: bool
    explanation: str
    latency_ms: float


class TransferRequest(BaseModel):
    descriptor_path: str
    target_scenario: str
    target_scenario_config: dict


class CompatibilityRequest(BaseModel):
    descriptor_path: str
    training_descriptor_paths: List[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_algorithm: str


# ── Endpoints ──
@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy",
        model_loaded=_loaded_model is not None,
        model_algorithm=_model_algorithm,
    )


@app.post("/predict", response_model=InferenceResponse)
async def predict(request: InferenceRequest):
    """Get control action for current observation + asset descriptor."""
    if _loaded_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. POST /load first.")

    t0 = time.time()

    full_obs = np.array(request.asset_descriptor + request.observation, dtype=np.float32)
    action, _ = _loaded_model.predict(full_obs, deterministic=True)

    latency = (time.time() - t0) * 1000

    INFERENCE_COUNT.labels(asset_family=request.asset_family).inc()
    INFERENCE_LATENCY.observe(latency / 1000)

    # Simple safety check
    is_safe = bool(np.all(np.abs(action) <= 1.1))
    if not is_safe:
        CONSTRAINT_VIOLATIONS.labels(violation_type="action_bounds").inc()

    return InferenceResponse(
        action=action.tolist() if hasattr(action, "tolist") else [float(action)],
        is_safe=is_safe,
        explanation="Action within normal operating parameters.",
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
        "report_text": format_report(report),
    }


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


@app.get("/metrics")
async def metrics():
    """Prometheus-compatible metrics endpoint."""
    return Response(content=generate_latest(), media_type="text/plain")

