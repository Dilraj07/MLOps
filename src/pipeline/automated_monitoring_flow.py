"""
Automated Energy RL Controller Monitoring & Health Audit Flow.
Scheduled orchestration flow executing via Prefect Cloud:
1. Ingests recent inference observations and telemetry from serving logs.
2. Performs Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) drift audits.
3. Evaluates active serving model health, latency SLA, and safety invariants.
4. Synchronizes telemetry health metrics to Weights & Biases (CoreWeave Forge).
5. Triggers closed-loop autonomous retraining and hot-swap if drift is detected.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Early import of torch to prevent Windows/macOS C-extension symbol collisions
try:
    import torch  # noqa: F401
except ImportError:
    pass

sys.path.insert(0, os.path.abspath("."))

try:
    from prefect import flow, get_run_logger, task
except ImportError:
    def flow(*dargs, **dkwargs):
        def decorator(fn):
            fn.fn = fn  # mirror Prefect's `.fn` so callers can run the undecorated function
            return fn
        if dargs and callable(dargs[0]):
            return decorator(dargs[0])
        return decorator

    def task(*dargs, **dkwargs):
        def decorator(fn):
            fn.fn = fn  # mirror Prefect's `.fn` so callers can run the undecorated function
            return fn
        if dargs and callable(dargs[0]):
            return decorator(dargs[0])
        return decorator

    def get_run_logger():
        import logging
        return logging.getLogger("prefect_pipeline")

try:
    import wandb
except ImportError:
    wandb = None

from src.monitor.detectors import compute_ks_test, compute_psi  # noqa: E402
from src.pipeline.telemetry import PipelineExecutionTracker, init_wandb_run  # noqa: E402

API_BASE_URL = os.getenv("SERVE_URL", "http://localhost:8000")
INCIDENTS_LOG = os.getenv("INCIDENTS_LOG_FILE", "logs/drift_incidents.jsonl")
SERVING_LOG = os.getenv("SERVING_LOG_FILE", "logs/serving.log")


@task(name="serving_health_check", retries=2, retry_delay_seconds=3)
def check_serving_health() -> Dict[str, Any]:
    """Verify serving API liveness and active production model metadata."""
    logger = get_run_logger()
    url = f"{API_BASE_URL}/ready"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            logger.info(f"Serving API is HEALTHY: active_model={data.get('model_id')}")
            return {"healthy": True, "active_model": data.get("model_id"), "raw": data}
    except Exception as e:
        logger.warning(f"Serving API health check failed at {url}: {e}")
        return {"healthy": False, "error": str(e), "active_model": None}


@task(name="telemetry_drift_audit")
def audit_telemetry_drift(window_size: int = 100) -> Dict[str, Any]:
    """
    Extract recent sensor telemetry from persistent audit log,
    compute PSI and KS distribution tests, and report drift status.
    """
    logger = get_run_logger()

    # Deterministic reference envelope (never unseeded random noise per run)
    ref_rng = np.random.RandomState(42)
    ref_temps = ref_rng.normal(21.0, 3.0, window_size)
    curr_temps = []

    if os.path.exists(SERVING_LOG):
        try:
            with open(SERVING_LOG, "r", encoding="utf-8") as f:
                lines = f.readlines()
            for line in reversed(lines[-200:]):
                try:
                    obj = json.loads(line)
                    # logger.py flattens extra_data into top-level JSON; support both layouts
                    extra = obj.get("extra_data", {})
                    temp_val = obj.get("temperature", extra.get("temperature") if isinstance(extra, dict) else None)
                    if temp_val is not None:
                        curr_temps.append(float(temp_val))
                except Exception:
                    continue
        except Exception as e:
            logger.warning(f"Could not read serving log: {e}")

    # Do not fabricate synthetic noise or trigger drift alerts when live telemetry is absent
    if len(curr_temps) < 20:
        logger.info(
            f"Telemetry Drift Audit skipped: only {len(curr_temps)} live temperature samples (< 20 required)."
        )
        return {
            "timestamp": time.time(),
            "status": "INSUFFICIENT_LIVE_TELEMETRY",
            "n_samples": len(curr_temps),
            "temperature_psi": 0.0,
            "temperature_ks_pvalue": 1.0,
            "temperature_ks_stat": 0.0,
            "drift_detected": False,
            "drifted_features": [],
        }

    curr_arr = np.array(curr_temps[:window_size], dtype=np.float32)
    psi = compute_psi(ref_temps, curr_arr)
    ks_stat, ks_pval = compute_ks_test(ref_temps, curr_arr)

    # Significant drift: PSI >= 0.20 or (KS p-val < 0.05 and PSI >= 0.10)
    drift_detected = bool(psi >= 0.20 or (ks_pval < 0.05 and psi >= 0.10))

    drift_report = {
        "timestamp": time.time(),
        "n_samples": len(curr_arr),
        "temperature_psi": round(float(psi), 4),
        "temperature_ks_pvalue": round(float(ks_pval), 4),
        "temperature_ks_stat": round(float(ks_stat), 4),
        "drift_detected": drift_detected,
        "drifted_features": ["temperature_c"] if drift_detected else [],
    }

    logger.info(
        f"Telemetry Drift Audit: PSI={psi:.4f}, KS-pval={ks_pval:.4f}, DriftDetected={drift_detected}"
    )
    return drift_report


@task(name="wandb_telemetry_sync")
def log_monitoring_to_wandb(
    health_status: Dict[str, Any],
    drift_report: Dict[str, Any],
) -> Optional[str]:
    """Sync monitoring metrics to Weights & Biases (CoreWeave Forge)."""
    logger = get_run_logger()
    api_key = os.getenv("WANDB_API_KEY")
    entity = os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e")
    project = os.getenv("WANDB_PROJECT", "energy-rl-controller")

    if wandb is None or not api_key:
        logger.info("W&B credentials not available. Skipping external sync.")
        return None

    try:
        run = init_wandb_run(
            wandb,
            entity=entity,
            project=project,
            name=f"monitor-hourly-{int(time.time())}",
            job_type="automated-monitoring",
            group="production-monitoring",
            tags=["automated-monitoring", "prefect-scheduled", "production"],
            config={
                "active_model_id": health_status.get("active_model", "unknown"),
                "n_samples": drift_report.get("n_samples", 0),
            },
        )
        wandb.log({
            "Serving/API Healthy": 1.0 if health_status.get("healthy") else 0.0,
            "Drift/Drift Detected": 1.0 if drift_report.get("drift_detected") else 0.0,
            "Drift/Temperature PSI": float(drift_report.get("temperature_psi", 0.0)),
            "Drift/KS Test p-Value": float(drift_report.get("temperature_ks_pvalue", 1.0)),
        })
        run_url = run.get_url() if hasattr(run, "get_url") else None
        wandb.finish()
        logger.info(f"Successfully logged monitoring metrics to W&B: {run_url}")
        return run_url
    except Exception as e:
        logger.warning(f"Could not sync monitoring run to W&B: {e}")
        return None


@task(name="drift_remediation_dispatch")
def dispatch_remediation_if_drifted(drift_report: Dict[str, Any]) -> Dict[str, Any]:
    """If drift was detected, call serving API drift alert webhook to trigger closed-loop retraining."""
    logger = get_run_logger()
    if not drift_report.get("drift_detected"):
        logger.info("Distribution within normal operational bounds. No remediation required.")
        return {"remediation_dispatched": False, "reason": "normal_distribution"}

    logger.warning("Distribution drift detected! Dispatching remediation alert to serving webhook...")
    webhook_url = f"{API_BASE_URL}/alerts/drift"
    payload = {
        "alert_source": "prefect_automated_monitor",
        "dataset_name": "live_telemetry_stream",
        "n_drifted_columns": len(drift_report.get("drifted_features", [])),
        "drifted_features": drift_report.get("drifted_features", []),
        "severity": "high",
        "trigger_retrain": True,
    }

    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(webhook_url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=35) as r:
            res = json.loads(r.read().decode("utf-8"))
            logger.info(f"Autonomous remediation initiated: {res.get('status')}")
            return {"remediation_dispatched": True, "api_response": res}
    except Exception as e:
        logger.error(f"Failed to dispatch remediation alert to {webhook_url}: {e}")
        return {"remediation_dispatched": False, "error": str(e)}


@flow(name="automated_monitoring_pipeline", log_prints=True)
def run_automated_monitoring(window_size: int = 100) -> Dict[str, Any]:
    """
    Main scheduled monitoring entrypoint:
    Runs healthcheck -> computes drift -> logs to W&B -> dispatches remediation if needed.
    """
    logger = get_run_logger()
    logger.info(">>> Starting automated monitoring & health audit cycle...")

    tracker = PipelineExecutionTracker(
        pipeline_name="automated_monitoring_pipeline",
        responsibility="Verify serving API health, audit telemetry drift (PSI/KS), sync to W&B, and dispatch remediation.",
    )

    health = tracker.run_stage(
        "serving_health_check",
        check_serving_health,
        remediation_hint="Ensure FastAPI serving container is running and /ready responds on SERVE_URL.",
        summary_fn=lambda h: f"Healthy={h.get('healthy')}, Model={h.get('active_model')}",
    )
    tracker.model_version = str(health.get("active_model") or "unknown")

    drift = tracker.run_stage(
        "telemetry_drift_audit",
        audit_telemetry_drift,
        window_size=window_size,
        remediation_hint="Verify logs/serving.log is readable and contains valid JSON telemetry lines.",
        summary_fn=lambda d: f"PSI={d.get('temperature_psi', 0.0):.4f}, Drift={d.get('drift_detected', False)} ({d.get('n_samples', 0)} samples)",
    )

    wandb_url = tracker.run_stage(
        "wandb_telemetry_sync",
        log_monitoring_to_wandb,
        health,
        drift,
        remediation_hint="Check WANDB_API_KEY, WANDB_ENTITY, and WANDB_PROJECT environment variables.",
        summary_fn=lambda u: f"Synced to {u}" if u else "Skipped (no W&B credentials)",
    )
    if wandb_url:
        tracker.wandb_run_url = wandb_url

    remediation = tracker.run_stage(
        "drift_remediation_dispatch",
        dispatch_remediation_if_drifted,
        drift,
        remediation_hint="Verify /alerts/drift webhook on FastAPI serving API is reachable.",
        summary_fn=lambda r: f"Dispatched={r.get('remediation_dispatched', False)}",
    )

    tracker.publish_prefect_artifacts(final_status="COMPLETED")

    summary = {
        "status": "COMPLETED",
        "timestamp": time.time(),
        "serving_healthy": health.get("healthy", False),
        "active_model": health.get("active_model"),
        "drift_detected": drift.get("drift_detected", False),
        "temperature_psi": drift.get("temperature_psi", 0.0),
        "wandb_run_url": wandb_url,
        "prefect_flow_run_id": tracker.prefect_ctx.get("prefect_flow_run_id"),
        "remediation_dispatched": remediation.get("remediation_dispatched", False),
    }

    logger.info(f">>> Automated monitoring cycle complete: {summary}")
    return summary


if __name__ == "__main__":
    run_automated_monitoring()
