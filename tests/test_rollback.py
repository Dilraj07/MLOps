"""
Switching and rolling back Production: only measured, gate-passing versions are eligible,
and the model in serving memory really changes (checked through its fingerprint).
"""
import json
import os

import pytest
from fastapi.testclient import TestClient

from src.registry.gate import PromotionGate
from src.serving import api
from src.serving.api import app

client = TestClient(app)
NEEDS_WEIGHTS = pytest.mark.skipif(
    not all(os.path.exists(f"models/generalist_v3_s{s}.zip") for s in (33, 44)),
    reason="trained weights are not in Git; run where models/generalist_v3_s*.zip exist",
)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"production": {"model_id": "generalist_v3_s44",
                                              "model_path": "models/generalist_v3_s44.zip"},
                               "history": [], "candidates": []}), encoding="utf-8")
    monkeypatch.setenv("REGISTRY_FILE", str(reg))
    return str(reg)


def test_activate_refuses_unmeasured_failing_and_unnamed(registry):
    gate = PromotionGate(registry_file=registry)
    assert gate.activate("generalist_v3_s33", "")["status"] == "REFUSED"
    assert "No measured evaluation" in gate.activate("retrained_sac_1795147108", "ops")["reason"]
    failing = gate.activate("generalist_v3_s11", "ops")  # v3 seed 11 fails the gate (peak 1.054)
    assert failing["status"] == "REFUSED" and "Fails the gate" in failing["reason"]
    assert gate.get_production_model()["model_id"] == "generalist_v3_s44"
    assert [e["event"] for e in gate.events()][:2] == ["activate_refused", "activate_refused"]


def test_rollback_never_restores_a_version_that_fails_the_gate(tmp_path):
    gate = PromotionGate(registry_file=str(tmp_path / "r.json"))
    gate.promote_candidate("bad_old", {"cost": 1.0, "daily_peak": 1.0}, model_path=None)
    state = json.loads((tmp_path / "r.json").read_text())
    state["history"][0]["kpis"] = {"cost": 1.4}  # simulate an entry that no longer passes
    (tmp_path / "r.json").write_text(json.dumps(state))
    gate.promote_candidate("good_new", {"cost": 0.9, "daily_peak": 0.9}, model_path=None)
    assert gate.rollback()["status"] == "ROLLBACK_FAILED"


@NEEDS_WEIGHTS
def test_switch_and_roll_back_change_the_serving_model(registry):
    api.load_model()  # loads Production from the temporary registry (seed 44)
    before = client.get("/serving/fingerprint").json()
    assert before["model_id"] == "generalist_v3_s44" and len(before["probe_actions"]) == 8

    r = client.post("/registry/activate", json={"model_id": "generalist_v3_s33", "approved_by": "ops",
                                                "reason": "test switch"})
    assert r.status_code == 200
    body = r.json()
    assert body["from"] == "generalist_v3_s44" and body["to"] == "generalist_v3_s33"
    assert body["after"]["model_id"] == "generalist_v3_s33"
    assert body["after"]["sha256"] != body["before"]["sha256"]
    assert body["after"]["probe_actions"] != body["before"]["probe_actions"]

    back = client.post("/registry/rollback-previous", json={"approved_by": "ops", "reason": "test rollback"})
    assert back.status_code == 200 and back.json()["to"] == "generalist_v3_s44"
    assert client.get("/serving/fingerprint").json()["sha256"] == before["sha256"]
    events = client.get("/registry/events").json()["events"]
    assert [e["event"] for e in events][:2] == ["rollback", "activate"]
    assert events[0]["by"] == "ops"
