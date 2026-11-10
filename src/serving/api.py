"""

FastAPI server for policy inference and transfer evaluation.

Exports Prometheus-compatible metrics for monitoring.

"""

import os

import time

from typing import Dict, List, Optional



import numpy as np

from fastapi import FastAPI, HTTPException

from prometheus_client import Counter, Histogram, generate_latest

from pydantic import BaseModel

from starlette.responses import Response



from src.serving.shadow_mode import ShadowModeGateway, TelemetryFrame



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

SHADOW_INFERENCES = Counter(

    "shadow_inferences_total", "Total shadow mode inferences", ["is_fallback"]

)

FALLBACK_INVOCATIONS = Counter(

    "fallback_invocations_total", "Fail-closed fallback invocations", ["reason"]

)

DISTRICT_COORDINATIONS = Counter(

    "district_coordinations_total", "Total district coordination dispatches", ["is_constrained"]

)



# ── Shadow Gateway Instance ──

_shadow_gateway = ShadowModeGateway()



# ── Model Loading ──

_loaded_model = None

_model_algorithm = "SAC"





@app.on_event("startup")

async def startup_event():

    """Auto-load production RL model on service startup if checkpoint exists, or auto-initialize."""

    default_path = os.getenv("SERVE_MODEL_PATH", "models/generalist_sac.zip")

    if os.path.exists(default_path):

        try:

            load_model(default_path)

            print(f"[serving] Successfully loaded model from {default_path}")

            return

        except Exception as e:

            print(f"[serving] Warning: Could not auto-load model from {default_path}: {e}")



    # Auto-train and persist initial generalist SAC model if not found

    try:

        print(f"[serving] Model checkpoint not found at {default_path}. Training initial generalist SAC model...")

        from src.training.train_generalist_runner import train_and_save_generalist

        train_and_save_generalist(total_timesteps=1500, output_path=default_path)

        load_model(default_path)

        print(f"[serving] Successfully auto-trained and loaded model at {default_path}")

    except Exception as e:

        print(f"[serving] Warning: Could not auto-train model ({e}). Fail-closed fallback active.")







def load_model(model_path: str = "models/generalist_sac.zip", algorithm: str = "SAC"):

    """Load a trained model for serving."""

    global _loaded_model, _model_algorithm

    from stable_baselines3 import PPO, SAC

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





class DiagnoseRequest(BaseModel):

    descriptor_path: str

    training_descriptor_paths: List[str]

    eval_kpis: dict

    actions: Optional[List[float]] = None





class HealthResponse(BaseModel):

    status: str

    model_loaded: bool

    model_algorithm: str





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





@app.post("/predict", response_model=InferenceResponse)

async def predict(request: InferenceRequest):

    """Get control action for current observation + asset descriptor."""

    t0 = time.time()



    if _loaded_model is None:

        FALLBACK_INVOCATIONS.labels(reason="model_unloaded").inc()

        action = [0.0]

        latency = (time.time() - t0) * 1000

        INFERENCE_COUNT.labels(asset_family=request.asset_family).inc()

        INFERENCE_LATENCY.observe(latency / 1000)

        return InferenceResponse(

            action=action,

            is_safe=True,

            explanation="Fail-closed fallback: Model not loaded, returning safe idle action.",

            latency_ms=round(latency, 2),

        )



    raw_obs = np.array(request.asset_descriptor + request.observation, dtype=np.float32)
    expected_dim = getattr(_loaded_model.observation_space, "shape", [15])[0]
    if len(raw_obs) < expected_dim:
        full_obs = np.pad(raw_obs, (0, expected_dim - len(raw_obs)))
    elif len(raw_obs) > expected_dim:
        full_obs = raw_obs[:expected_dim]
    else:
        full_obs = raw_obs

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



    actions = np.array(request.actions) if request.actions else np.zeros((24, 1))

    states = np.zeros((24, 10))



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

        FALLBACK_INVOCATIONS.labels(reason=res.fallback_reason or "unknown").inc()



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

        "hour": result.hour,

        "uncoordinated_demand_kw": result.uncoordinated_demand_kw,

        "coordinated_demand_kw": result.coordinated_demand_kw,

        "feeder_capacity_kw": result.feeder_capacity_kw,

        "curtailment_kw": result.curtailment_kw,

        "is_constrained": result.is_constrained,

        "building_dispatches": result.building_dispatches,

        "voltage_stability_pu": result.voltage_stability_pu,

        "carbon_emissions_kg": result.carbon_emissions_kg,

        "district_cost_inr": result.district_cost_inr,

    }





@app.get("/metrics")

async def metrics():

    """Prometheus-compatible metrics endpoint."""

    return Response(content=generate_latest(), media_type="text/plain")





