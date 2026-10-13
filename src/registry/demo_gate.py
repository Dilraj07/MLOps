"""
Demonstrate model registry safety promotion gate, violation rejection, and rollback.
Exports reports/gate_audit.json.
"""
import json
import os

from src.registry.gate import PromotionGate


def run_gate_demonstration():
    print("Running Model Registry & Promotion Gate Demonstration...")
    gate = PromotionGate(
        max_cost_ratio=1.05,
        max_peak_ratio=1.05,
        max_discomfort=0.0,
        max_unserved_energy=0.0,
        registry_file="models/registry_state.json"
    )

    audit_log = []

    # 1. Baseline Model 1 (HistGBM Forecaster v1 - PASS)
    kpis_v1 = {"cost": 1.000, "daily_peak": 1.000, "discomfort_cold": 0.0, "unserved_energy": 0.0}
    res_v1 = gate.promote_candidate("forecaster_hist_gbm_v1", kpis_v1)
    print(f"[Model 1] forecaster_hist_gbm_v1: {res_v1['decision']} (Promoted to Production)")
    audit_log.append(res_v1)

    # 2. Candidate Model 2 (TimeOfUse RBC v1 - PASS)
    kpis_v2 = {"cost": 0.489, "daily_peak": 0.691, "discomfort_cold": 0.0, "unserved_energy": 0.0}
    res_v2 = gate.promote_candidate("tou_rbc_v1", kpis_v2)
    print(f"[Model 2] tou_rbc_v1: {res_v2['decision']} (Promoted to Production, replacing Model 1)")
    audit_log.append(res_v2)

    # 3. Failing Candidate Model 3 (Degraded policy with peak & discomfort violations - FAIL)
    kpis_bad = {"cost": 1.150, "daily_peak": 1.300, "discomfort_cold": 0.080, "unserved_energy": 0.0}
    res_bad = gate.promote_candidate("degraded_agent_v1", kpis_bad)
    print(f"[Model 3] degraded_agent_v1: {res_bad['decision']} (Rejected by safety gate: {res_bad['violations']})")
    audit_log.append(res_bad)

    # 4. Demonstrate One-Command Rollback from Model 2 back to Model 1
    res_rollback = gate.rollback()
    print(f"[Rollback] Result: {res_rollback['status']} -> Active Production is now: {res_rollback.get('active_production')}")
    audit_log.append(res_rollback)

    os.makedirs("reports", exist_ok=True)
    with open("reports/gate_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_log, f, indent=2)

    print("Gate audit report saved to reports/gate_audit.json")

if __name__ == "__main__":
    run_gate_demonstration()
