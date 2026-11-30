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


def test_stage_candidate_does_not_touch_production(tmp_path):
    reg_file = str(tmp_path / "registry.json")
    gate = PromotionGate(registry_file=reg_file)
    gate.promote_candidate("prod_v1", {"cost": 1.0, "daily_peak": 1.0})

    good = gate.stage_candidate("cand_good", {"cost": 0.9, "daily_peak": 0.9})
    bad = gate.stage_candidate("cand_bad", {"cost": 1.3, "daily_peak": 1.0})

    assert good["decision"] == "PASS" and good["staged_status"] == "PENDING_APPROVAL"
    assert bad["decision"] == "FAIL" and bad["staged_status"] == "REJECTED"
    assert good["promoted"] is False and bad["promoted"] is False
    assert gate.get_production_model()["model_id"] == "prod_v1"


def test_approve_candidate_requires_pending_status(tmp_path):
    reg_file = str(tmp_path / "registry.json")
    gate = PromotionGate(registry_file=reg_file)
    gate.stage_candidate("cand_good", {"cost": 0.9, "daily_peak": 0.9})
    gate.stage_candidate("cand_bad", {"cost": 1.3, "daily_peak": 1.0})

    assert gate.approve_candidate("cand_good", "")["status"] == "APPROVAL_FAILED"
    assert gate.approve_candidate("cand_bad", "operator")["status"] == "APPROVAL_FAILED"
    assert gate.approve_candidate("missing", "operator")["status"] == "APPROVAL_FAILED"

    result = gate.approve_candidate("cand_good", "operator")
    assert result["promoted"] is True
    prod = gate.get_production_model()
    assert prod["model_id"] == "cand_good"
    assert prod["metadata"]["approved_by"] == "operator"
    assert gate.approve_candidate("cand_good", "operator")["status"] == "APPROVAL_FAILED"
