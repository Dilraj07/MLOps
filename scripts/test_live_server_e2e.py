"""
Rigorous End-to-End Live Integration Test for Energy RL Serving API.
Spins up a real live Uvicorn server process on 127.0.0.1:8000,
performs live HTTP requests against all endpoints, verifies
hot-reloading, shadow gateway, fail-closed fallback, and Prometheus metrics,
and then cleanly shuts down the server.
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HOST = "127.0.0.1"
PORT = 8000
BASE_URL = f"http://{HOST}:{PORT}"


def http_get(path: str):
    url = f"{BASE_URL}{path}"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8")
        content_type = resp.headers.get("content-type", "")
        if "application/json" in content_type:
            return resp.status, json.loads(body)
        return resp.status, body


def http_post(path: str, data: dict):
    url = f"{BASE_URL}{path}"
    payload = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8")
        return resp.status, json.loads(body)


def main():
    print("=" * 70)
    print("  RIGOROUS END-TO-END LIVE SERVER INTEGRATION TEST")
    print(f"  Target: {BASE_URL}")
    print("=" * 70)

    # 1. Launch live Uvicorn server in background
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.serving.api:app",
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--log-level",
        "warning",
    ]
    print(f"\n[E2E 1/9] Booting live Uvicorn process: {' '.join(cmd)}")
    server_proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=os.getcwd(),
    )

    try:
        # Wait for server readiness
        print("[E2E 2/9] Polling GET /ready until healthy...")
        ready = False
        for attempt in range(1, 31):
            try:
                status, data = http_get("/ready")
                if status == 200 and data.get("ready"):
                    print(f"  -> Server ready in attempt {attempt}!")
                    print(f"  -> Active Model: {data.get('model_id')} ({data.get('model_path')})")
                    ready = True
                    break
            except Exception:
                time.sleep(1)

        if not ready:
            print("  ERROR: Server failed to become ready within 30 seconds.")
            stderr = server_proc.stderr.read().decode("utf-8", errors="ignore")
            print(f"Server stderr:\n{stderr}")
            sys.exit(1)

        # 3. Test /health and /metadata
        print("\n[E2E 3/9] Testing GET /health and GET /metadata...")
        status, health = http_get("/health")
        assert status == 200 and health["status"] == "healthy", f"Health failed: {health}"
        print(f"  -> GET /health: OK ({health})")

        status, metadata = http_get("/metadata")
        assert status == 200, f"Metadata failed: {metadata}"
        assert "battery_storage" in metadata["supported_asset_families"]
        print(f"  -> GET /metadata: OK (Schema {metadata['schema_version']}, Supported Families: {len(metadata['supported_asset_families'])})")

        # 4. Test live inference on POST /predict
        print("\n[E2E 4/9] Testing live action prediction via POST /predict...")
        predict_payload = {
            "asset_descriptor": [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
            "observation": [0.5] * 42,
            "asset_family": "battery_storage",
        }
        status, pred = http_post("/predict", predict_payload)
        assert status == 200, f"Predict failed: {pred}"
        assert pred["is_safe"] is True
        print(f"  -> POST /predict: OK (Actions: {len(pred['action'])}, Safe: {pred['is_safe']}, Latency: {pred['latency_ms']}ms)")

        # 5. Test Shadow Mode Gateway (Live Fresh Telemetry)
        print("\n[E2E 5/9] Testing Sim-to-Real Shadow Gateway via POST /shadow/telemetry...")
        fresh_payload = {
            "timestamp": time.time(),
            "asset_id": "bess_live_01",
            "sensor_readings": {"soc": 0.62, "power_kw": 3.4, "grid_price": 5.2},
            "schema_version": "1.0",
            "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml",
        }
        status, shadow_res = http_post("/shadow/telemetry", fresh_payload)
        assert status == 200 and shadow_res["is_fallback"] is False
        print(f"  -> Fresh Telemetry Ingestion: OK (Latency: {shadow_res['latency_ms']}ms, Fallback: False)")

        # 6. Test Fail-Closed Fallback (Stale Telemetry Injection)
        print("\n[E2E 6/9] Testing Fail-Closed Safety Fallback with stale telemetry (>300s)...")
        stale_payload = {
            "timestamp": time.time() - 450.0,  # 450 seconds stale
            "asset_id": "bess_stale_02",
            "sensor_readings": {"soc": 0.62, "power_kw": 3.4, "grid_price": 5.2},
            "schema_version": "1.0",
            "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml",
        }
        status, stale_res = http_post("/shadow/telemetry", stale_payload)
        assert status == 200 and stale_res["is_fallback"] is True
        print(f"  -> Fail-Closed Triggered Correctly: Reason = '{stale_res['fallback_reason']}'")

        # 7. Test Multi-Building District Grid Coordination
        print("\n[E2E 7/9] Testing District Grid Coordination via POST /district/coordinate...")
        district_payload = {
            "hour": 19,
            "feeder_capacity_kw": 48.0,
            "requested_actions": {
                "bldg_residential_01": 8.0,
                "bldg_commercial_02": 32.0,
                "bldg_ev_depot_03": 20.0,
            },
        }
        status, dist_res = http_post("/district/coordinate", district_payload)
        assert status == 200
        assert dist_res["coordinated_demand_kw"] <= 48.0 + 1e-4
        print(f"  -> District Feeder Constraint: OK (Feeder Cap: {dist_res['feeder_capacity_kw']}kW, Curtailment: {dist_res['curtailment_kw']}kW, Voltage: {dist_res['voltage_stability_pu']} pu)")

        # 8. Test Automated Drift Alerting & Feedback Dispatch
        print("\n[E2E 8/9] Testing Feedback Loop Webhook via POST /alerts/drift...")
        drift_payload = {
            "alert_source": "evidently_drift_monitor",
            "dataset_name": "cz1_building_1_telemetry",
            "n_drifted_columns": 3,
            "drifted_features": ["net_load", "indoor_temp", "solar_gen"],
            "severity": "critical",
            "trigger_retrain": True,
        }
        status, drift_res = http_post("/alerts/drift", drift_payload)
        assert status == 200 and drift_res["retrain_triggered"] is True
        print(f"  -> Drift Webhook: OK (Status: {drift_res['status']}, Retrain Job: {drift_res['retrain_job_id']})")

        # Verify persistent audit trail of incidents
        status, hist = http_get("/alerts/drift/history")
        assert status == 200 and hist["total_incidents"] > 0
        print(f"  -> GET /alerts/drift/history: OK ({hist['total_incidents']} persisted incidents in on-disk log)")

        # 9. Test Dynamic Live Hot-Reloading via POST /reload
        print("\n[E2E 9/9] Testing Dynamic Live Hot-Reloading via POST /reload...")
        status, reload_res = http_post("/reload", {})
        assert status == 200 and reload_res["status"] == "RELOAD_SUCCESSFUL"
        print(f"  -> Dynamic Hot-Reload: OK (Active Model: {reload_res['active_model']['model_id']})")

        # Verify Prometheus metrics endpoint
        print("\n[Verifying Prometheus Metrics Scrape]")
        status, metrics_text = http_get("/metrics")
        assert status == 200 and "inference_requests_total" in metrics_text
        print("  -> GET /metrics: OK (Prometheus scrape successfully validated)")

        # Verify persistent rotating log files on disk
        print("\n[Verifying On-Disk Production Log Persistence]")
        assert os.path.exists("logs/serving.log"), "Expected logs/serving.log to exist on disk!"
        with open("logs/serving.log", "r", encoding="utf-8") as f:
            log_entries = [json.loads(line) for line in f if line.strip()]
        assert len(log_entries) > 0
        print(f"  -> Persistent disk logging verified: {len(log_entries)} structured JSON events stored in logs/serving.log")

        print("\n" + "=" * 70)
        print("  ALL 9 LIVE END-TO-END VERIFICATION STAGES PASSED CLEANLY!")
        print("=" * 70)

    finally:
        print("\n[Teardown] Shutting down live Uvicorn process...")
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        print("  -> Uvicorn server stopped cleanly.")


if __name__ == "__main__":
    main()

