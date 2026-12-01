"""
Sandboxed Sim-to-Real Shadow Mode Gateway.
Simulates edge telemetry ingestion, fail-closed safety fallback, and real-time latency benchmarking (<50ms SLA).
Strictly simulation/shadow-mode only — no live electrical actuation.
"""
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
