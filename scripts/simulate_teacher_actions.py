"""
Interactive Teacher & Evaluator Prediction Simulator.
Simulates a teacher/evaluator submitting diverse realistic energy asset observations
to the production model serving API (port 8000).

Demonstrates:
1. Normal Policy Inferences (Inverter Battery, Commercial Chiller, EVSE)
2. Safety Constraint Projections (Physical domain [-1.0, 1.0])
3. Fail-Closed Fallbacks (Corrupted NaN inputs, Stale >300s telemetry)
4. District Microgrid Feeder Curtailments (Substation overload prevention)
5. Real-Time Telemetry Streaming to Grafana, Prometheus, W&B, and Prefect
"""
import json
import time
import urllib.request
from typing import Any, Dict

API_URL = "http://localhost:8000"


def send_post(endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    url = f"{API_URL}{endpoint}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.loads(r.read().decode("utf-8"))
            dt_ms = (time.time() - t0) * 1000
            res["_roundtrip_ms"] = round(dt_ms, 2)
            return res
    except urllib.error.HTTPError as e:
        err_msg = e.read().decode("utf-8")
        return {"error": f"HTTP {e.code}", "detail": err_msg}
    except Exception as e:
        return {"error": str(e)}


def run_teacher_scenarios():
    print("=" * 70)
    print("  TEACHER / EVALUATOR INTERACTION SIMULATION")
    print(f"  Target Serving API: {API_URL}")
    print("=" * 70)

    # Fetch active model metadata
    try:
        with urllib.request.urlopen(f"{API_URL}/metadata", timeout=3) as r:
            meta = json.loads(r.read().decode("utf-8"))
            active_m = meta.get("active_model", {})
            m_dim = active_m.get("observation_dim", 51)
            obs_dim = max(1, m_dim - 9) if m_dim > 9 else 42
            print(f"[*] Active Production Model: {active_m.get('model_id')} ({active_m.get('algorithm')})")
            print(f"[*] Observation Features: {obs_dim} (plus 9-dim descriptor)")
    except Exception as e:
        print(f"[-] Could not fetch metadata: {e}")
        obs_dim = 42

    print("\n--- Scenario 1: Teacher submits Evening Peak Battery Observation ---")
    battery_obs = [0.15] * obs_dim
    res1 = send_post("/predict", {
        "observation": battery_obs,
        "asset_descriptor": [10.0, 5.0, 0.95, -1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        "asset_family": "electrical_storage",
    })
    print(f"  -> Returned Action: {res1.get('action')} | Safe: {res1.get('is_safe')} | Latency: {res1.get('latency_ms')}ms")
    print(f"  -> Explanation: {res1.get('explanation')}")

    print("\n--- Scenario 2: Teacher submits High Solar Midday Observation ---")
    solar_obs = [-0.25] * obs_dim
    res2 = send_post("/predict", {
        "observation": solar_obs,
        "asset_descriptor": [10.0, 5.0, 0.95, -1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        "asset_family": "electrical_storage",
    })
    print(f"  -> Returned Action: {res2.get('action')} | Safe: {res2.get('is_safe')} | Latency: {res2.get('latency_ms')}ms")

    print("\n--- Scenario 3: Teacher tests Fail-Closed Safety Fallback (NaN Sensor Corruption) ---")
    nan_obs = [float("nan")] * obs_dim
    res3 = send_post("/predict", {
        "observation": nan_obs,
        "asset_descriptor": [10.0, 5.0, 0.95, -1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        "asset_family": "electrical_storage",
    })
    print(f"  -> Fallback Engaged: {res3.get('action')} | Was Projected: {res3.get('was_projected')}")
    print(f"  -> Explanation: {res3.get('explanation')}")

    print("\n--- Scenario 4: Teacher tests Edge Telemetry via Shadow Gateway ---")
    now_ts = time.time()
    res4 = send_post("/shadow/telemetry", {
        "timestamp": now_ts,
        "asset_id": "res_battery_eval_01",
        "sensor_readings": {"soc": 0.42, "electricity_price": 0.24, "power_kw": 3.8, "temperature_c": 23.5},
        "schema_version": "1.0",
        "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml",
    })
    print(f"  -> Policy Action: {res4.get('policy_action')} | Baseline RBC Action: {res4.get('baseline_action')}")
    print(f"  -> Divergence: {res4.get('action_divergence')} | SLA Latency: {res4.get('latency_ms')}ms")

    print("\n--- Scenario 5: Teacher tests Stale Sensor Telemetry (>300s delay) ---")
    res5 = send_post("/shadow/telemetry", {
        "timestamp": now_ts - 400.0,  # 400s old
        "asset_id": "res_battery_eval_01",
        "sensor_readings": {"soc": 0.42, "electricity_price": 0.24},
        "schema_version": "1.0",
        "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml",
    })
    print(f"  -> Is Fallback: {res5.get('is_fallback')} | Reason: {res5.get('fallback_reason')}")

    print("\n--- Scenario 6: Teacher triggers Multi-Building District Microgrid Coordination ---")
    res6 = send_post("/district/coordinate", {
        "hour": 19,
        "feeder_capacity_kw": 45.0,
        "requested_actions": {"bldg_residential_01": 0.8, "bldg_commercial_02": 0.9, "bldg_ev_depot_03": 0.7},
    })
    print(f"  -> Uncoordinated Demand: {res6.get('uncoordinated_demand_kw')} kW")
    print(f"  -> Coordinated Demand: {res6.get('coordinated_demand_kw')} kW (Feeder Limit: {res6.get('feeder_capacity_kw')} kW)")
    print(f"  -> Feeder Curtailment Applied: {res6.get('curtailment_kw')} kW | Constrained: {res6.get('is_constrained')}")

    print("\n" + "=" * 70)
    print("  SIMULATION COMPLETE! VERIFY IN RESPECTIVE DASHBOARDS:")
    print("  1. Grafana (http://localhost:3000):")
    print("     - Observe inference throughput increase, latency histograms, and fallback counters.")
    print("  2. Prometheus (http://localhost:9090):")
    print("     - Query inference_requests_total, fallback_invocations_total.")
    print("  3. Weights & Biases (https://forge.coreweave.com/...):")
    print("     - Review model registry, active policy lineage, and evaluation KPIs.")
    print("  4. Prefect Cloud (https://app.prefect.cloud/...):")
    print("     - Verify scheduled hourly monitoring flows and automated retraining triggers.")
    print("=" * 70)


if __name__ == "__main__":
    run_teacher_scenarios()

