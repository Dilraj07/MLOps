"""
Tests for the Model Visibility & Reusability data layer and routes.

These assert that the dashboard reads *real* artifacts and runs the *real*
compatibility checker -- never fabricated numbers -- and that the HTTP surface
enforces its input guards.
"""
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.serving import model_intelligence as mi
from src.serving.model_intelligence_routes import build_model_intelligence_router

CHILLER = "configs/descriptors/commercial_chiller_50kw.yaml"
EV = "configs/descriptors/fleet_ev_charger_7kw.yaml"
VALID_VERDICTS = {"direct_transfer", "adapter_based_transfer", "few_shot_adaptation", "rejected"}


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = FastAPI()
    app.include_router(build_model_intelligence_router())
    return TestClient(app)


# ── Model Landscape ──────────────────────────────────────────────────────────

def test_landscape_reads_real_models():
    land = mi.model_landscape()
    assert land["models"], "expected evaluated models from models/*_eval.json"
    # Ranking is by measured cost ratio, ascending, gate-passing only.
    costs = [r["cost_total"] for r in land["ranking"]]
    assert costs == sorted(costs)
    assert all(r["cost_total"] is not None for r in land["ranking"])
    # Production pointer comes from the registry.
    assert (land["production"] or {}).get("model_id")


def test_model_profile_has_per_asset_kpis():
    prod_id = (mi.model_landscape()["production"] or {})["model_id"]
    # Fall back to any evaluated model if the production weights file has no eval json.
    model_id = prod_id if any(m["model_id"] == prod_id for m in mi._model_records()) \
        else mi._model_records()[0]["model_id"]
    prof = mi.model_profile(model_id)
    assert prof["kpis"]["cost_total"] is not None
    assert isinstance(prof["per_asset"], dict)


# ── Utilization value score (the human-tunable policy) ───────────────────────

def test_value_score_within_bounds_and_gates():
    for rec in mi._model_records():
        score = mi.utilization_value_score(rec)
        assert 0.0 <= score <= 1.0
        if rec["gate_decision"] != "PASS":
            assert score == 0.0


def test_utilization_ranks_and_flags():
    util = mi.model_utilization()
    scores = [m["value_score"] for m in util["models"]]
    assert scores == sorted(scores, reverse=True)
    assert "usage_over_time" in util and util["usage_over_time"]
    # Live traffic is reported honestly, not invented.
    assert util["live_traffic"]["evaluator_inferences_logged"] >= 0


# ── Compatibility Explorer (live checker) ────────────────────────────────────

def test_compatibility_is_live_and_structured():
    rep = mi.compatibility_report(CHILLER)
    assert rep["verdict"] in VALID_VERDICTS
    assert set(rep["dimension_scores"]) == {"observation", "action_space", "dynamics", "constraints", "timescale"}
    assert 0.0 <= rep["overall_score"] <= 1.0
    assert rep["transfer_strategy"]["name"]
    assert rep["suitable_datasets"], "chiller should map to cooling datasets"
    assert rep["provenance"] == "live_compatibility_checker"


def test_datasets_for_family_explains_fit():
    ds = mi.datasets_for_family("electrical_storage")
    assert ds and all("why" in d and d["fit"] in {"direct", "observation_only"} for d in ds)


# ── Transfer evidence (recorded empirical runs) ──────────────────────────────

def test_transfer_evidence_uses_recorded_runs():
    ev = mi.transfer_evidence(EV)
    assert ev["provenance"] == "recorded_empirical_runs"
    assert len(ev["few_shot_curve"]) >= 2
    assert ev["comparison"] is not None
    # live training must honestly report availability (False here: no weights/stack)
    assert "available" in ev["live_training"]


# ── Register a transferred model (lineage only, no fake weights) ─────────────

def test_register_transferred_model_writes_lineage(tmp_path, monkeypatch):
    monkeypatch.setattr(mi, "TRANSFERS_DIR", str(tmp_path / "transfers"))
    rec = mi.register_transferred_model("generalist_v3_s44", CHILLER, "Frozen policy + I/O adapter")
    assert rec["source_model_id"] == "generalist_v3_s44"
    assert rec["compatibility_verdict"] in VALID_VERDICTS
    assert rec["provenance"] in {"recorded_empirical_lineage", "live_fine_tune"}
    assert os.path.exists(os.path.join(mi.TRANSFERS_DIR, f"{rec['model_id']}.json"))
    assert any(r["model_id"] == rec["model_id"] for r in mi.list_transferred_models())


# ── HTTP surface ─────────────────────────────────────────────────────────────

def test_routes_serve_real_data(client):
    assert client.get("/intel/landscape").status_code == 200
    assert client.get("/intel/utilization").status_code == 200
    assert client.get("/intel/assets").status_code == 200
    r = client.post("/intel/compatibility", json={"descriptor_path": CHILLER})
    assert r.status_code == 200 and r.json()["verdict"] in VALID_VERDICTS


def test_route_rejects_path_traversal(client):
    assert client.post("/intel/compatibility", json={"descriptor_path": "../secrets.yaml"}).status_code == 400
    assert client.post("/intel/compatibility", json={"descriptor_path": "configs/descriptors/nope.yaml"}).status_code == 404


def test_switching_source_model_changes_compatibility_and_includes_baselines():
    landscape = mi.model_landscape()
    ids = {m["model_id"] for m in landscape["models"]}
    assert "sac_cz1" in ids
    assert "tou_rbc" in ids
    assert "hist_gbm_hvac_cz1" in ids

    battery = "configs/descriptors/residential_battery_10kwh.yaml"
    gen = mi.compatibility_report(battery, model_id="generalist_v3_s44")
    spec = mi.compatibility_report(battery, model_id="sac_cz1")
    fc = mi.compatibility_report(battery, model_id="hist_gbm_hvac_cz1")
    assert gen["overall_score"] != spec["overall_score"]
    assert gen["overall_score"] != fc["overall_score"]
    assert fc["verdict"] == "rejected"
