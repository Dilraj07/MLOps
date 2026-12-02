"""
Continuous Live Traffic Drift Monitor for Energy RL Controller.
Maintains a thread-safe sliding window buffer of live production telemetry,
continuously tracks PSI and Kolmogorov-Smirnov distribution shifts,
and triggers automated alert dispatch and retraining workflows.
"""
from __future__ import annotations

import collections
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from src.monitor.detectors import compute_ks_test, compute_psi

try:
    from prometheus_client import Gauge
    DRIFT_DETECTED_GAUGE = Gauge(
        "continuous_drift_detected",
        "Continuous drift monitor status (1=drifted, 0=normal)",
    )
    DRIFT_SCORE_PSI = Gauge(
        "drift_score_psi",
        "Current Population Stability Index per feature",
        ["feature"],
    )
except Exception:
    DRIFT_DETECTED_GAUGE = None
    DRIFT_SCORE_PSI = None


class LiveTrafficDriftMonitor:
    """
    Continuous streaming drift monitor operating on live inference traffic.
    Buffers incoming sensor observations in a sliding window and assesses
    statistical divergence against the baseline operational envelope.
    """

    def __init__(
        self,
        baseline_data: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        window_size: int = 200,
        min_samples: int = 20,
        psi_threshold: float = 0.20,
        ks_alpha: float = 0.05,
        on_drift_callback: Optional[Callable[[Dict[str, Any]], Any]] = None,
        auto_baseline_from_live: bool = False,
    ):
        self.window_size = window_size
        self.min_samples = min_samples
        self.psi_threshold = psi_threshold
        self.ks_alpha = ks_alpha
        self.on_drift_callback = on_drift_callback
        self.auto_baseline_from_live = auto_baseline_from_live

        self._lock = threading.RLock()
        self._buffer: collections.deque = collections.deque(maxlen=window_size)
        self._total_inferences = 0
        self._last_evaluated_time: Optional[float] = None
        self._running: bool = False
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event: threading.Event = threading.Event()
        self._drift_alert_active: bool = False
        self._last_report: Dict[str, Any] = {
            "status": "UNINITIALIZED",
            "drift_detected": False,
            "n_samples": 0,
            "mean_psi": 0.0,
            "max_psi": 0.0,
            "drifted_features": [],
            "features_evaluated": 0,
        }

        # Initialize default or provided baseline
        if baseline_data is not None:
            self.set_baseline(baseline_data, feature_names)
        else:
            self.baseline_data: Optional[np.ndarray] = None
            self.feature_names: List[str] = feature_names or []

    def set_baseline(self, baseline_data: np.ndarray, feature_names: Optional[List[str]] = None):
        """Configure baseline operational distribution reference."""
        with self._lock:
            self.baseline_data = np.asarray(baseline_data, dtype=np.float32)
            n_cols = self.baseline_data.shape[1] if self.baseline_data.ndim > 1 else 1
            if feature_names and len(feature_names) == n_cols:
                self.feature_names = list(feature_names)
            else:
                self.feature_names = [f"feature_{i}" for i in range(n_cols)]

    def record_observation(self, obs: Sequence[float], asset_family: Optional[str] = None):
        """Ingest a live observation vector into the rolling traffic window."""
        arr = np.asarray(obs, dtype=np.float32).ravel()
        with self._lock:
            target_len = None
            if self.baseline_data is not None and self.baseline_data.ndim > 1:
                target_len = self.baseline_data.shape[1]
            elif self._buffer:
                target_len = len(self._buffer[0])
            if target_len is not None and len(arr) != target_len:
                if len(arr) > target_len:
                    arr = arr[:target_len]
                else:
                    arr = np.pad(arr, (0, target_len - len(arr)))
            self._buffer.append(arr)
            self._total_inferences += 1
            if self.auto_baseline_from_live and self.baseline_data is None and len(self._buffer) >= self.min_samples:
                initial_samples = np.array(list(self._buffer))
                self.baseline_data = np.asarray(initial_samples, dtype=np.float32)
                n_cols = self.baseline_data.shape[1] if self.baseline_data.ndim > 1 else 1
                self.feature_names = [f"feature_{i}" for i in range(n_cols)]

    def evaluate_drift(self, force: bool = False) -> Dict[str, Any]:
        """
        Evaluate statistical drift between live buffer and baseline distribution.
        Computes both Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) test.
        """
        with self._lock:
            current_samples = len(self._buffer)
            if self.baseline_data is None or current_samples < self.min_samples:
                report = {
                    "status": "INSUFFICIENT_DATA",
                    "drift_detected": False,
                    "n_samples": current_samples,
                    "min_required": self.min_samples,
                    "mean_psi": 0.0,
                    "max_psi": 0.0,
                    "drifted_features": [],
                    "features_evaluated": 0,
                }
                self._last_report = report
                return report

            curr_mat = np.array(list(self._buffer))
            ref_mat = np.array(self.baseline_data)

        n_features = min(curr_mat.shape[1], ref_mat.shape[1])
        drifted_features = []
        psi_scores = {}
        ks_pvalues = {}

        for i in range(n_features):
            feat_name = self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}"
            ref_col = ref_mat[:, i]
            curr_col = curr_mat[:, i]

            n_buckets = max(4, min(10, len(curr_col) // 10))
            psi = compute_psi(ref_col, curr_col, num_buckets=n_buckets)
            ks_stat, p_val = compute_ks_test(ref_col, curr_col)

            psi_scores[feat_name] = round(psi, 4)
            ks_pvalues[feat_name] = round(p_val, 4)

            if DRIFT_SCORE_PSI is not None:
                try:
                    DRIFT_SCORE_PSI.labels(feature=feat_name).set(psi)
                except Exception:
                    pass

            # A feature is marked drifted if PSI >= threshold OR statistically significant KS shift with moderate divergence
            if psi >= self.psi_threshold or (p_val < self.ks_alpha and psi >= 0.10):
                drifted_features.append(feat_name)

        mean_psi = float(np.mean(list(psi_scores.values()))) if psi_scores else 0.0
        max_psi = float(np.max(list(psi_scores.values()))) if psi_scores else 0.0
        drift_detected = (len(drifted_features) > 0) or (mean_psi >= self.psi_threshold)

        if DRIFT_DETECTED_GAUGE is not None:
            try:
                DRIFT_DETECTED_GAUGE.set(1.0 if drift_detected else 0.0)
            except Exception:
                pass

        now = time.time()
        report = {
            "status": "EVALUATED",
            "timestamp": now,
            "drift_detected": drift_detected,
            "n_samples": current_samples,
            "mean_psi": round(mean_psi, 4),
            "max_psi": round(max_psi, 4),
            "drifted_features": drifted_features,
            "n_drifted": len(drifted_features),
            "features_evaluated": n_features,
            "psi_scores": psi_scores,
            "ks_pvalues": ks_pvalues,
        }

        newly_drifted = False
        with self._lock:
            self._last_evaluated_time = now
            self._last_report = report
            if drift_detected and not self._drift_alert_active:
                newly_drifted = True
                self._drift_alert_active = True
            elif not drift_detected:
                self._drift_alert_active = False

        # Trigger registered callback ONLY if drift was newly identified (edge-triggered)
        if newly_drifted and self.on_drift_callback is not None:
            try:
                self.on_drift_callback(report)
            except Exception as e:
                print(f"[LiveTrafficDriftMonitor] Callback warning: {e}")

        return report

    def start_background_service(self, interval_seconds: float = 30.0):
        """Start background monitoring worker thread to periodically assess drift."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                args=(interval_seconds,),
                name="ContinuousDriftMonitorWorker",
                daemon=True,
            )
            self._worker_thread.start()
            print(f"[continuous-drift] Started background worker (interval: {interval_seconds}s)")

    def _worker_loop(self, interval_seconds: float):
        """Periodic background loop checking sliding window buffer for distribution drift."""
        while not self._stop_event.is_set():
            stopped = self._stop_event.wait(interval_seconds)
            if stopped or not self._running:
                break
            try:
                if len(self._buffer) >= self.min_samples:
                    report = self.evaluate_drift()
                    if report.get("drift_detected"):
                        print(f"[continuous-drift] Drift detected by background service: {report.get('drifted_features')}")
            except Exception as e:
                print(f"[continuous-drift] Background evaluation error: {e}")

    def stop_background_service(self, timeout: float = 2.0):
        """Stop background monitoring worker thread."""
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        print("[continuous-drift] Stopped background monitoring service")

    def get_status(self) -> Dict[str, Any]:
        """Retrieve telemetry status of the continuous drift monitor."""
        with self._lock:
            return {
                "total_inferences_recorded": self._total_inferences,
                "current_buffer_size": len(self._buffer),
                "window_capacity": self.window_size,
                "has_baseline": self.baseline_data is not None,
                "background_service_running": self._running,
                "last_evaluated_time": self._last_evaluated_time,
                "last_report": self._last_report,
            }

    def reset_buffer(self):
        """Clear the rolling traffic buffer."""
        with self._lock:
            self._buffer.clear()
