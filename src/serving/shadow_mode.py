"""
Sandboxed Sim-to-Real Shadow Mode Gateway.
Simulates edge telemetry ingestion, fail-closed safety fallback, and real-time latency benchmarking (<50ms SLA).
Strictly simulation/shadow-mode only — no live electrical actuation.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.assets.schema import AssetDescriptor


@dataclass
class TelemetryFrame:
    """Incoming sensor telemetry frame from smart meter or Modbus/MQTT edge gateway."""
    timestamp: float
    asset_id: str
    sensor_readings: Dict[str, float]
    schema_version: str = "1.0"
    asset_family: str = "electrical_storage"


@dataclass
class ShadowInferenceResult:
    """Telemetry inference evaluation result."""
    timestamp: float
    asset_id: str
    policy_action: List[float]
    baseline_action: List[float]
    action_divergence: float
    is_fallback: bool
    fallback_reason: Optional[str]
    latency_ms: float
    is_safe: bool
    warnings: List[str] = field(default_factory=list)


class RuleBasedFallbackController:
    """
    Deterministic Fail-Closed Rule-Based Controller (RBC).
    Invoked whenever edge telemetry is corrupted, stale (>300s), or unmodeled.
    """

    def get_safe_action(self, descriptor: AssetDescriptor,
                        sensor_readings: Dict[str, float]) -> List[float]:
        """Compute conservative zero-risk fail-closed action."""
        fam = descriptor.family.lower()
        if "storage" in fam or "battery" in fam:
            # Idle storage to prevent thermal or over-discharge risk
            return [0.0]
        elif "ev" in fam or "mobility" in fam:
            # Maintain minimum trickle charge (1.0 kW) or nominal charge if within limits
            return [float(np.clip(1.0 / max(0.1, descriptor.power_limit), 0.0, 1.0))]
        elif "thermal" in fam or "water_heater" in fam:
            # Modest thermostat setpoint (50% power) to prevent freezing/overheating
            return [0.5 if descriptor.action_min >= 0.0 else 0.0]
        elif "deferrable" in fam:
            # Hold cycle until valid telemetry restores
            return [0.0]
        return [0.0]


class ShadowModeGateway:
    """
    Shadow Mode Gateway evaluating RL policy decisions in real-time alongside edge baseline.
    Strictly sandboxed — observes telemetry and computes action without executing live actuation.
    """

    def __init__(self, policy_fn=None, max_staleness_seconds: float = 300.0,
                 sla_latency_ms: float = 50.0, expected_obs_dim: Optional[int] = None):
        self.policy_fn = policy_fn
        self.fallback_controller = RuleBasedFallbackController()
        self.max_staleness_seconds = max_staleness_seconds
        self.sla_latency_ms = sla_latency_ms
        self.expected_obs_dim = expected_obs_dim

        # Metrics telemetry ring buffer
        self.latency_history: List[float] = []
        self.fallback_invocations: int = 0
        self.total_evaluations: int = 0
        self.sla_breaches: int = 0

    def process_telemetry(self, frame: TelemetryFrame,
                          descriptor: AssetDescriptor,
                          current_time: Optional[float] = None) -> ShadowInferenceResult:
        """
        Ingest an edge telemetry frame, enforce fail-closed checks, and benchmark inference.
        """
        now = current_time if current_time is not None else time.time()
        self.total_evaluations += 1
        warnings = []
        t0 = time.perf_counter()

        # 1. Staleness check (> 300s)
        staleness = now - frame.timestamp
        if staleness > self.max_staleness_seconds:
            self.fallback_invocations += 1
            fallback_act = self.fallback_controller.get_safe_action(descriptor, frame.sensor_readings)
            latency = (time.perf_counter() - t0) * 1000
            self._record_latency(latency)
            return ShadowInferenceResult(
                timestamp=now, asset_id=frame.asset_id,
                policy_action=fallback_act, baseline_action=fallback_act,
                action_divergence=0.0, is_fallback=True,
                fallback_reason=f"Stale telemetry: timestamp is {staleness:.1f}s old (threshold: {self.max_staleness_seconds}s)",
                latency_ms=round(latency, 3), is_safe=True,
                warnings=[f"Fail-closed RBC engaged: Telemetry delayed by {staleness:.1f}s"]
            )

        # 2. Schema version check
        if frame.schema_version != "1.0":
            self.fallback_invocations += 1
            fallback_act = self.fallback_controller.get_safe_action(descriptor, frame.sensor_readings)
            latency = (time.perf_counter() - t0) * 1000
            self._record_latency(latency)
            return ShadowInferenceResult(
                timestamp=now, asset_id=frame.asset_id,
                policy_action=fallback_act, baseline_action=fallback_act,
                action_divergence=0.0, is_fallback=True,
                fallback_reason=f"Unsupported schema version: {frame.schema_version}",
                latency_ms=round(latency, 3), is_safe=True,
                warnings=["Fail-closed RBC engaged: Invalid schema version"]
            )

        # 3. Sensor integrity check (NaN / Inf detection)
        has_corrupted_reading = False
        for k, v in frame.sensor_readings.items():
            if np.isnan(v) or np.isinf(v):
                has_corrupted_reading = True
                warnings.append(f"Corrupted sensor reading '{k}' = {v}")

        if has_corrupted_reading:
            self.fallback_invocations += 1
            fallback_act = self.fallback_controller.get_safe_action(descriptor, frame.sensor_readings)
            latency = (time.perf_counter() - t0) * 1000
            self._record_latency(latency)
            return ShadowInferenceResult(
                timestamp=now, asset_id=frame.asset_id,
                policy_action=fallback_act, baseline_action=fallback_act,
                action_divergence=0.0, is_fallback=True,
                fallback_reason="Corrupted sensor telemetry (NaN/Inf detected)",
                latency_ms=round(latency, 3), is_safe=True,
                warnings=warnings
            )

        # 4. Construct observation vector from sensor readings
        obs_features = [
            frame.sensor_readings.get("soc", 0.5),
            frame.sensor_readings.get("electricity_price", 0.15),
            frame.sensor_readings.get("power_kw", 0.0),
            frame.sensor_readings.get("grid_frequency_hz", 50.0) - 50.0,
            frame.sensor_readings.get("temperature_c", 25.0) / 100.0,
        ]
        full_obs = np.array(descriptor.to_vector() + obs_features, dtype=np.float32)
        if self.expected_obs_dim is not None:
            if full_obs.shape[0] < self.expected_obs_dim:
                full_obs = np.pad(full_obs, (0, self.expected_obs_dim - full_obs.shape[0]), mode="constant")
            elif full_obs.shape[0] > self.expected_obs_dim:
                full_obs = full_obs[: self.expected_obs_dim]

        # 5. Compute Policy Action (or simulated policy)
        if self.policy_fn is not None:
            raw_action = self.policy_fn(full_obs)
        else:
            # Default internal price-responsive shadow policy
            price = frame.sensor_readings.get("electricity_price", 0.15)
            if price < 0.12:
                raw_action = [descriptor.action_max * 0.8]
            elif price > 0.22 and descriptor.action_min < 0:
                raw_action = [descriptor.action_min * 0.8]
            else:
                raw_action = [0.0]

        # 6. Physical Safety Filter Projection
        clamped_action = [float(np.clip(a, descriptor.action_min, descriptor.action_max)) for a in raw_action]
        baseline_action = self.fallback_controller.get_safe_action(descriptor, frame.sensor_readings)
        divergence = float(abs(clamped_action[0] - baseline_action[0]))

        latency = (time.perf_counter() - t0) * 1000
        self._record_latency(latency)

        return ShadowInferenceResult(
            timestamp=now, asset_id=frame.asset_id,
            policy_action=clamped_action, baseline_action=baseline_action,
            action_divergence=round(divergence, 3), is_fallback=False,
            fallback_reason=None, latency_ms=round(latency, 3),
            is_safe=True, warnings=warnings
        )

    def _record_latency(self, latency_ms: float):
        self.latency_history.append(latency_ms)
        if latency_ms > self.sla_latency_ms:
            self.sla_breaches += 1
        if len(self.latency_history) > 1000:
            self.latency_history.pop(0)

    def get_benchmarks(self) -> Dict[str, Any]:
        """Return quantitative P50, P95, P99 latency and reliability statistics."""
        if not self.latency_history:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "sla_breach_rate": 0.0}

        arr = np.array(self.latency_history)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "mean_ms": round(float(np.mean(arr)), 3),
            "sla_threshold_ms": self.sla_latency_ms,
            "sla_breach_count": self.sla_breaches,
            "sla_compliance_pct": round(100.0 * (1.0 - (self.sla_breaches / max(1, self.total_evaluations))), 2),
            "fallback_invocations": self.fallback_invocations,
            "total_evaluations": self.total_evaluations,
        }


class ShadowDeploymentManager:
    """
    Champion-Challenger Shadow Deployment Manager.
    Holds an optional challenger model in memory, mirrors live /predict inputs to it
    without affecting production actuation, and tracks divergence & latency metrics.
    """

    AGREEMENT_TOLERANCE = 0.05
    MAX_HISTORY = 1000
    MAX_RECENT_COMPARISONS = 50

    def __init__(self):
        self._lock = threading.RLock()
        self._model: Any = None
        self._meta: Dict[str, Any] = {}
        self._reset_metrics()

    def _reset_metrics(self) -> None:
        self._total_predictions: int = 0
        self._agreement_count: int = 0
        self._divergence_sum: float = 0.0
        self._max_divergence: float = 0.0
        self._shadow_projections: int = 0
        self._error_count: int = 0
        self._dim_mismatches: int = 0
        self._latency_history: List[float] = []
        self._recent_comparisons: List[Dict[str, Any]] = []

    @property
    def is_active(self) -> bool:
        """Return True when a shadow challenger model is currently loaded."""
        with self._lock:
            return self._model is not None

    @property
    def active_model_id(self) -> Optional[str]:
        """Return the currently deployed shadow model ID, if any."""
        with self._lock:
            return self._meta.get("model_id") if self._model is not None else None

    def deploy(
        self,
        model: Any,
        model_id: str,
        model_path: str,
        algorithm: str = "SAC",
        deployed_by: str = "",
        reason: str = "",
    ) -> Dict[str, Any]:
        """Load a challenger model into the shadow slot and reset comparison metrics."""
        obs_dim = (
            int(model.observation_space.shape[0])
            if hasattr(model, "observation_space") and hasattr(model.observation_space, "shape")
            else None
        )
        now_ts = time.time()
        with self._lock:
            self._model = model
            self._meta = {
                "model_id": model_id,
                "model_path": model_path,
                "algorithm": algorithm,
                "observation_dim": obs_dim,
                "deployed_at": now_ts,
                "deployed_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts)),
                "deployed_by": deployed_by,
                "reason": reason,
            }
            self._reset_metrics()
        return self.get_status()

    def stop(self) -> Optional[str]:
        """Clear the active shadow model and return its model_id, or None if inactive."""
        with self._lock:
            prev_id = self._meta.get("model_id") if self._model is not None else None
            self._model = None
            self._meta = {}
            self._reset_metrics()
            return prev_id

    def evaluate_shadow(
        self,
        full_obs: np.ndarray,
        prod_raw_action: List[float],
        prod_safe_action: List[float],
        a_low: float,
        a_high: float,
        asset_family: str = "unknown",
    ) -> Optional[Dict[str, Any]]:
        """Run shadow inference on the same observation and record comparison metrics.

        Never raises; any inference or dimension error is recorded and returned cleanly
        so production serving is never impacted.
        """
        with self._lock:
            model = self._model
            meta = dict(self._meta)
        if model is None:
            return None

        t0 = time.perf_counter()
        expected_dim = meta.get("observation_dim")
        actual_dim = int(full_obs.shape[0])
        if expected_dim is not None and actual_dim != expected_dim:
            with self._lock:
                self._dim_mismatches += 1
                self._error_count += 1
            return {
                "model_id": meta.get("model_id"),
                "status": "dimension_mismatch",
                "expected_dim": expected_dim,
                "actual_dim": actual_dim,
            }

        try:
            raw_act, _ = model.predict(full_obs, deterministic=True)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            shadow_raw = raw_act.tolist() if hasattr(raw_act, "tolist") else [float(raw_act)]
            clamped = np.clip(raw_act, a_low, a_high)
            shadow_safe = clamped.tolist() if hasattr(clamped, "tolist") else [float(clamped)]
            was_projected = not np.allclose(raw_act, clamped, atol=1e-5)

            prod_arr = np.asarray(prod_safe_action, dtype=np.float32).flatten()
            shad_arr = np.asarray(shadow_safe, dtype=np.float32).flatten()
            n = min(len(prod_arr), len(shad_arr))
            divergence = float(np.mean(np.abs(prod_arr[:n] - shad_arr[:n]))) if n > 0 else 0.0
            agreed = divergence <= (self.AGREEMENT_TOLERANCE + 1e-6)

            now_ts = time.time()
            comparison = {
                "timestamp": now_ts,
                "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts)),
                "asset_family": asset_family,
                "prod_action": [round(float(x), 4) for x in prod_safe_action],
                "shadow_action": [round(float(x), 4) for x in shadow_safe],
                "shadow_raw_action": [round(float(x), 4) for x in shadow_raw],
                "was_projected": was_projected,
                "divergence": round(divergence, 4),
                "agreed": agreed,
                "latency_ms": round(latency_ms, 3),
            }

            with self._lock:
                self._total_predictions += 1
                if agreed:
                    self._agreement_count += 1
                self._divergence_sum += divergence
                if divergence > self._max_divergence:
                    self._max_divergence = divergence
                if was_projected:
                    self._shadow_projections += 1
                self._latency_history.append(latency_ms)
                if len(self._latency_history) > self.MAX_HISTORY:
                    self._latency_history.pop(0)
                self._recent_comparisons.append(comparison)
                if len(self._recent_comparisons) > self.MAX_RECENT_COMPARISONS:
                    self._recent_comparisons.pop(0)

            return {
                "model_id": meta.get("model_id"),
                "status": "ok",
                "action": shadow_safe,
                "raw_action": shadow_raw,
                "was_projected": was_projected,
                "action_divergence": round(divergence, 4),
                "agreed": agreed,
                "latency_ms": round(latency_ms, 3),
            }
        except Exception as exc:
            with self._lock:
                self._error_count += 1
            return {
                "model_id": meta.get("model_id"),
                "status": "error",
                "detail": str(exc),
            }

    def get_status(self) -> Dict[str, Any]:
        """Return active shadow deployment metadata, live comparison metrics, and recent samples."""
        with self._lock:
            active = self._model is not None
            meta = dict(self._meta)
            total = self._total_predictions
            lat_arr = np.array(self._latency_history) if self._latency_history else None
            metrics = {
                "total_predictions": total,
                "agreement_rate": round(self._agreement_count / total, 4) if total > 0 else 0.0,
                "mean_divergence": round(self._divergence_sum / total, 4) if total > 0 else 0.0,
                "max_divergence": round(self._max_divergence, 4),
                "shadow_projection_rate": round(self._shadow_projections / total, 4) if total > 0 else 0.0,
                "p50_ms": round(float(np.percentile(lat_arr, 50)), 3) if lat_arr is not None else 0.0,
                "p95_ms": round(float(np.percentile(lat_arr, 95)), 3) if lat_arr is not None else 0.0,
                "mean_ms": round(float(np.mean(lat_arr)), 3) if lat_arr is not None else 0.0,
                "error_count": self._error_count,
                "dim_mismatches": self._dim_mismatches,
            }
            recent = list(reversed(self._recent_comparisons[-10:]))

        return {
            "active": active,
            "shadow_model_id": meta.get("model_id") if active else None,
            "model_path": meta.get("model_path") if active else None,
            "algorithm": meta.get("algorithm") if active else None,
            "observation_dim": meta.get("observation_dim") if active else None,
            "deployed_at_iso": meta.get("deployed_at_iso") if active else None,
            "deployed_by": meta.get("deployed_by") if active else None,
            "reason": meta.get("reason") if active else None,
            "metrics": metrics,
            "recent_comparisons": recent,
        }
