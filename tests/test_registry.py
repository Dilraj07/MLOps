import os

import pytest

from src.registry.gate import PromotionGate


def test_promotion_gate_pass_and_rollback(tmp_path):
    reg_file = str(tmp_path / "registry.json")
    gate = PromotionGate(max_cost_ratio=1.05, max_peak_ratio=1.05, registry_file=reg_file)

    # 1. Candidate 1 passes
    audit1 = gate.promote_candidate("model_v1", {"cost": 1.0, "daily_peak": 1.0})
    assert audit1["decision"] == "PASS"
    assert audit1["promoted"] is True
    assert gate.get_production_model()["model_id"] == "model_v1"

    # 2. Candidate 2 passes and replaces v1
    audit2 = gate.promote_candidate("model_v2", {"cost": 0.85, "daily_peak": 0.90})
    assert audit2["decision"] == "PASS"
    assert gate.get_production_model()["model_id"] == "model_v2"

    # 3. Rollback restores model_v1
    rb = gate.rollback()
    assert rb["status"] == "ROLLBACK_SUCCESSFUL"
    assert gate.get_production_model()["model_id"] == "model_v1"

def test_promotion_gate_rejects_violator(tmp_path):
    reg_file = str(tmp_path / "registry.json")
    gate = PromotionGate(max_cost_ratio=1.05, max_discomfort=0.0, registry_file=reg_file)

    bad_kpis = {"cost": 1.20, "daily_peak": 1.0, "discomfort_cold": 0.05}
    audit = gate.promote_candidate("bad_model", bad_kpis)
    assert audit["decision"] == "FAIL"
    assert audit["promoted"] is False
    assert len(audit["violations"]) >= 2
