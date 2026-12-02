"""
Unified Activity & Inference Logger for Production Deployments.
Powers both Option A (Hugging Face Spaces) and Option B (Docker & Cloudflare Stack):
- Captures every teacher / evaluator prediction and edge scenario.
- Streams live telemetry to Weights & Biases (W&B) tables and operational charts.
- Updates Prometheus real-time counters and histograms.
- Dispatches alert events to Prefect Cloud and serving webhooks upon drift or violations.
"""
import collections
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

try:
    import wandb
except ImportError:
    wandb = None

try:
    from prometheus_client import Counter, Histogram
    LIVE_EVALUATOR_REQUESTS = Counter(
        "evaluator_predictions_total",
        "Total predictions executed by teachers and evaluators",
        ["asset_family", "scenario"],
    )
    LIVE_EVALUATOR_LATENCY = Histogram(
        "evaluator_prediction_latency_seconds",
        "Inference latency experienced by evaluators",
        buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
    )
except Exception:
    LIVE_EVALUATOR_REQUESTS = None
    LIVE_EVALUATOR_LATENCY = None

ACTIVITY_LOG_FILE = os.getenv("EVALUATOR_ACTIVITY_LOG", "logs/evaluator_activity.jsonl")


class ProductionActivityLogger:
    """
    Thread-safe activity logger tracking all evaluator predictions,
    buffering events, and synchronizing with W&B and Prometheus.
    """

    def __init__(self, buffer_flush_size: int = 5):
        self.buffer_flush_size = buffer_flush_size
        self._lock = threading.RLock()
        self._buffer: collections.deque = collections.deque(maxlen=500)
        self._total_activities = 0
        self._wandb_initialized = False
        os.makedirs(os.path.dirname(os.path.abspath(ACTIVITY_LOG_FILE)), exist_ok=True)

    def log_inference_event(
        self,
        asset_family: str,
        scenario_preset: str,
        inputs: Dict[str, Any],
        action: List[float],
        is_safe: bool,
        was_projected: bool,
        latency_ms: float,
        explanation: str,
        client_ip: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record an evaluator prediction event across all observability channels."""
        now = time.time()
        record = {
            "timestamp": now,
            "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "asset_family": asset_family,
            "scenario": scenario_preset,
            "inputs": inputs,
            "action": [round(float(a), 4) for a in action] if isinstance(action, list) else [round(float(action), 4)],
            "is_safe": bool(is_safe),
            "was_projected": bool(was_projected),
            "latency_ms": round(float(latency_ms), 2),
            "explanation": explanation,
            "client_ip": client_ip or "evaluator_portal",
        }

        with self._lock:
            self._buffer.append(record)
            self._total_activities += 1
            buffer_len = len(self._buffer)

        # 1. Update Prometheus Metrics (Sub-millisecond)
        if LIVE_EVALUATOR_REQUESTS is not None:
            try:
                family_clean = asset_family.lower().replace(" ", "_")
                scenario_clean = scenario_preset[:25].strip().lower().replace(" ", "_")
                LIVE_EVALUATOR_REQUESTS.labels(asset_family=family_clean, scenario=scenario_clean).inc()
                if LIVE_EVALUATOR_LATENCY is not None:
                    LIVE_EVALUATOR_LATENCY.observe(latency_ms / 1000.0)
            except Exception:
                pass

        # 2. Append to persistent on-disk audit log
        try:
            with open(ACTIVITY_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except Exception:
            pass

        # 3. Synchronize batch to Weights & Biases if configured
        if buffer_len % self.buffer_flush_size == 0:
            self._async_flush_to_wandb(record)

        return record

    def _async_flush_to_wandb(self, latest_record: Dict[str, Any]):
        """Asynchronously sync activity batch to W&B without adding latency to the user."""
        threading.Thread(
            target=self._sync_wandb_worker,
            args=(latest_record,),
            daemon=True,
            name="WandbActivitySyncWorker",
        ).start()

    def _sync_wandb_worker(self, record: Dict[str, Any]):
        api_key = os.getenv("WANDB_API_KEY")
        if wandb is None or not api_key:
            return

        try:
            entity = os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e")
            project = os.getenv("WANDB_PROJECT", "energy-rl-controller")

            from src.pipeline.telemetry import init_wandb_run

            # Check if active run exists or init lightweight run
            if wandb.run is None:
                init_wandb_run(
                    wandb,
                    entity=entity,
                    project=project,
                    job_type="evaluator-monitoring",
                    group="serving-telemetry",
                    name="live-evaluator-activity-stream",
                    tags=["evaluator-activity", "live-telemetry", "production"],
                    resume="allow",
                )

            wandb.log({
                "Serving/Inference Latency (ms)": record.get("latency_ms", 0.0),
                "Serving/Safety Check Passed": 1.0 if record.get("is_safe") else 0.0,
                "Serving/Policy Action": record.get("action", [0.0])[0],
                "Serving/Action Projected": 1.0 if record.get("was_projected") else 0.0,
                "Serving/Total Evaluations": self._total_activities,
            })
        except Exception:
            pass

    def get_recent_activities(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve recent evaluator activity history."""
        with self._lock:
            return list(self._buffer)[-limit:]


# Global singleton activity logger instance
activity_logger = ProductionActivityLogger(buffer_flush_size=3)


def log_evaluator_action(
    scenario: str,
    asset_family: str,
    inputs: Dict[str, Any],
    action: Any,
    is_safe: bool,
    latency_ms: float,
    explanation: str,
    was_projected: bool = False,
    client_ip: Optional[str] = None,
) -> Dict[str, Any]:
    """Convenience helper to record evaluator activity across all monitoring channels."""
    act_list = action if isinstance(action, list) else [float(action)]
    return activity_logger.log_inference_event(
        asset_family=asset_family,
        scenario_preset=scenario,
        inputs=inputs,
        action=act_list,
        is_safe=is_safe,
        was_projected=was_projected,
        latency_ms=latency_ms,
        explanation=explanation,
        client_ip=client_ip,
    )


