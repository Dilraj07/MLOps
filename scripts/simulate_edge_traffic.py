"""
Continuous Edge Telemetry & Inference Traffic Simulator.
Generates realistic streaming telemetry, shadow inferences, safety projections,
and district grid coordinations so that Grafana & Prometheus dashboards have
live, rich, continuously updating metrics.
"""
import json
import math
import os
import random
import time
import urllib.error
import urllib.request

BASE_URL = os.getenv("SERVE_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("API_KEY", "")
_error_count = 0

def http_post(endpoint: str, payload: dict) -> dict:
    global _error_count
    url = f"{BASE_URL}{endpoint}"
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            return json.loads(r.read())
    except Exception as exc:
        _error_count += 1
        if _error_count == 1 or _error_count % 25 == 0:
            print(f"[telemetry] Request to {endpoint} failed ({_error_count} errors): {exc}", flush=True)
        return {}

def run_loop():
    print(f"[*] Starting continuous telemetry traffic stream against {BASE_URL}...", flush=True)
    step = 0
    while True:
        step += 1
        now = time.time()
        hour = (step % 24)

        # 1. Shadow Mode Telemetry (Continuous stream)
        soc = 0.35 + 0.30 * math.sin(hour / 4.0) + random.uniform(-0.02, 0.02)
        price = 0.28 if (17 <= hour <= 21) else (0.12 if 1 <= hour <= 6 else 0.18)
        shadow_payload = {
            "timestamp": now,
            "asset_id": f"res_battery_{step % 3 + 1}",
            "sensor_readings": {
                "soc": round(soc, 3),
                "electricity_price": price,
                "power_kw": round(2.5 + math.cos(hour / 3.0), 2),
                "grid_frequency_hz": round(50.0 + random.uniform(-0.02, 0.02), 3),
                "temperature_c": round(22.0 + 3.0 * math.sin(hour / 6.0), 1),
            },
            "schema_version": "1.0",
            "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml",
        }
        http_post("/shadow/telemetry", shadow_payload)

        # 2. Occasional fail-closed fallback event (every 15 steps)
        if step % 15 == 0:
            stale_payload = {
                "timestamp": now - 450.0,  # Stale >300s
                "asset_id": "res_battery_stale",
                "sensor_readings": {"soc": 0.5, "electricity_price": 0.20},
                "schema_version": "1.0",
                "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml",
            }
            http_post("/shadow/telemetry", stale_payload)

        # 3. Normal stable prediction (/predict: dynamically matches active model observation space)
        obs_dim = 42
        try:
            meta_headers = {"X-API-Key": API_KEY} if API_KEY else {}
            meta_req = urllib.request.Request(f"{BASE_URL}/metadata", headers=meta_headers)
            with urllib.request.urlopen(meta_req, timeout=2) as r:
                meta = json.loads(r.read())
                m_dim = meta.get("active_model", {}).get("observation_dim", 51)
                # Model total features minus 9 descriptor features
                obs_dim = max(1, m_dim - 9) if m_dim > 9 else 42
        except Exception:
            obs_dim = 42

        base_obs = [0.1 * math.sin(hour + i) + random.uniform(-0.05, 0.05) for i in range(obs_dim)]
        pred_payload = {
            "observation": base_obs,
            "asset_descriptor": [10.0, 5.0, 0.95, -1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            "asset_family": "electrical_storage",
        }
        http_post("/predict", pred_payload)

        # 4. District Microgrid Coordination (/district/coordinate)
        if step % 3 == 0:
            feeder_cap = 40.0 if (17 <= hour <= 21) else 65.0
            http_post("/district/coordinate", {"hour": hour, "feeder_capacity_kw": feeder_cap})

        if step % 10 == 0:
            print(f"[telemetry] Emitted {step} edge telemetry events, inferences & microgrid dispatches.", flush=True)

        time.sleep(1.0)

if __name__ == "__main__":
    run_loop()
