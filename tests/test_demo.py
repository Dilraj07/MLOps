"""
Tests for the presentation simulator backend (src/serving/demo.py, /demo/* routes).
Checks that replays come from real environment physics, that baselines and the RL
policy see identical inputs, and that the routes reject unsafe descriptor paths.
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.assets.schema import AssetDescriptor
from src.serving import api, demo
from src.serving.api import app

client = TestClient(app)
BATTERY = "configs/descriptors/residential_battery_10kwh.yaml"
EV = "configs/descriptors/fleet_ev_charger_7kw.yaml"


def _battery() -> AssetDescriptor:
    return AssetDescriptor.load_yaml(BATTERY)


@pytest.mark.parametrize("scenario_id", list(demo.SCENARIOS))
def test_storage_replay_physics_are_consistent(scenario_id):
    """Baselines replay 24 h with SOC inside limits and grid = load - pv + battery."""
    res = demo.replay_storage(_battery(), scenario_id, policy_fn=None, initial_soc=0.5)
    assert set(res["controllers"]) == {"no_control", "tou_rbc"}
    for ctrl in res["controllers"].values():
        rows = ctrl["series"]
        assert [r["hour"] for r in rows] == list(range(24))
        for r in rows:
            assert 0.10 - 1e-6 <= r["soc"] <= 0.95 + 1e-6
            assert r["grid_kw"] == pytest.approx(r["load_kw"] - r["pv_kw"] + r["battery_kw"], abs=2e-3)
            assert abs(r["battery_kw"]) <= 5.0 + 1e-6
    base = res["controllers"]["no_control"]["summary"]
    assert base["cost_ratio"] == 1.0 and base["peak_ratio"] == 1.0
    assert all(r["battery_kw"] == 0.0 for r in res["controllers"]["no_control"]["series"])


def test_storage_replay_uses_policy_and_clamps_output():
    """The RL controller receives the 51-dim observation and its output is clamped to [-1, 1]."""
    seen = []

    def policy(obs: np.ndarray) -> float:
        seen.append(obs.shape)
        return 1.0

    res = demo.replay_storage(_battery(), "training_day", policy_fn=policy)
    assert seen and all(s == (51,) for s in seen)
    assert "rl_policy" in res["controllers"]

    class _Model:
        def predict(self, obs, deterministic=True):
            return np.array([7.5]), None

    assert demo.make_policy_fn(_Model())(np.zeros(51, dtype=np.float32)) == 1.0


def test_ev_replay_reports_unserved_energy():
    """A policy that never charges leaves unserved energy; plug-and-charge meets the target."""
    desc = AssetDescriptor.load_yaml(EV)
    res = demo.replay_ev(desc, policy_fn=lambda obs: -1.0)
    plug = res["controllers"]["plug_and_charge"]["summary"]
    idle = res["controllers"]["rl_policy"]["summary"]
    assert plug["unserved_energy_kwh"] == 0.0
    assert idle["final_soc"] == pytest.approx(0.30)
    assert idle["unserved_energy_kwh"] == pytest.approx((0.85 - 0.30) * 60.0, abs=1e-3)
    assert res["session"]["departure_hour"] == 8


def test_transfer_storage_uses_requested_starting_charge_and_preserves_safety():
    desc = AssetDescriptor.load_yaml("configs/descriptors/unseen_supercapacitor_buffer.yaml")
    replay = demo.transfer_demo(desc, False, lambda _: -1.0, "heatwave_peak", initial_soc=0.85)["replay"]
    assert all(ctrl["series"][0]["soc_before"] == 0.85 for ctrl in replay["controllers"].values())
    rows = replay["controllers"]["rl_policy"]["series"]
    assert rows[0]["battery_kw"] < 0
    assert rows[0]["soc"] == 0.10
    assert rows[1]["requested_kw"] == -15.0
    assert rows[1]["battery_kw"] == 0.0
    assert rows[1]["projected"] is True


def test_deferrable_replay_reports_hourly_power_and_tariff_context():
    desc = AssetDescriptor.load_yaml("configs/descriptors/agricultural_irrigation_pump_15kw.yaml")
    replay = demo.transfer_demo(desc, False, lambda obs: 0.75, "heatwave_peak")["replay"]
    assert replay["deferrable_dispatch"] == {"energy_quota_kwh": 45.0, "quota_deadline_hour": 24}
    for result in replay["controllers"].values():
        rows = result["series"]
        assert [row["hour"] for row in rows] == list(range(24))
        assert [row["price"] for row in rows] == replay["scenario"]["price"]
        assert result["summary"]["service_delivered_kwh"] == pytest.approx(sum(row["grid_kw"] for row in rows))
        assert result["summary"]["total_cost_usd"] == pytest.approx(sum(row["grid_kw"] * row["price"] for row in rows))
    rl = replay["controllers"]["rl_policy"]["series"]
    assert rl[0]["grid_kw"] == 11.25
    assert rl[4]["grid_kw"] == 0.0 and rl[4]["projected"] is True


def test_projection_probe_engages_both_layers():
    out = demo.project_storage_action(_battery(), soc=0.93, requested_action=3.0)
    assert out["output_bound_engaged"] is True and out["bounded_action"] == 1.0
    assert out["feasibility_projection_engaged"] is True
    assert out["executed_kw"] < out["requested_kw"]
    assert out["soc_after"] <= 0.95 + 1e-6


def test_build_descriptor_rejects_paths_and_marks_variants_unseen():
    with pytest.raises(ValueError):
        demo.build_descriptor("../secrets.yaml")
    with pytest.raises(ValueError):
        demo.build_descriptor(EV, {"family": 1.0})
    _, seen = demo.build_descriptor(EV)
    variant, seen_variant = demo.build_descriptor(EV, {"capacity": 40.0, "power_limit": 11.0})
    assert seen is True and seen_variant is False
    assert variant.capacity == 40.0 and variant.asset_id.endswith("_variant")


def test_demo_routes(monkeypatch):
    drift_before = api._live_drift_monitor.get_status()["total_inferences_recorded"]

    assert {s["id"] for s in client.get("/demo/scenarios").json()["scenarios"]} == set(demo.SCENARIOS)
    assets = client.get("/demo/assets").json()["assets"]
    assert any(a["in_training_set"] for a in assets) and any(not a["in_training_set"] for a in assets)

    r = client.post("/demo/replay", json={"scenario_id": "heatwave_peak"})
    assert r.status_code == 200
    assert {"no_control", "tou_rbc"} <= set(r.json()["controllers"])

    t = client.post("/demo/transfer", json={"descriptor_path": EV, "overrides": {"capacity": 40, "power_limit": 11}})
    assert t.status_code == 200
    body = t.json()
    assert body["in_training_set"] is False and body["fine_tuning_steps"] == 0
    assert body["replay_kind"] == "ev"
    assert 0.0 <= body["compatibility"]["overall_score"] <= 1.0

    storage = client.post("/demo/transfer", json={"descriptor_path": BATTERY, "initial_soc": 0.85})
    assert storage.status_code == 200
    assert storage.json()["replay"]["verification"]["initial_soc"] == 0.85
    assert client.post("/demo/transfer", json={"descriptor_path": BATTERY, "initial_soc": 1.01}).status_code == 422

    assert client.post("/demo/replay", json={"scenario_id": "nope"}).status_code == 404
    assert client.post("/demo/transfer", json={"descriptor_path": "../../etc/passwd"}).status_code == 400
    assert client.post("/demo/replay", json={"descriptor_path": EV}).status_code == 400
    assert client.post("/demo/safety/project", json={"soc": 0.93, "requested_action": 3}).json()["output_bound_engaged"]

    # Presentation traffic must not enter the live drift-monitor buffer.
    assert api._live_drift_monitor.get_status()["total_inferences_recorded"] == drift_before


def test_versions_lists_measured_evals_and_production(tmp_path):
    """/demo/versions reports only what the eval files and registry contain."""
    import json

    (tmp_path / "generalist_v3_s44_eval.json").write_text(json.dumps({
        "seed": 44, "steps": 200000, "gate_decision": "PASS", "violations": [],
        "kpis": {"cost_total": 0.834, "daily_peak_average": 1.03, "discomfort_cold": 0.0,
                 "discomfort_hot": 0.0, "unserved_energy": 0.0,
                 "per_asset": {"electrical_storage": {"cost_policy": 9.0, "cost_reference": 10.0,
                                                      "peak_policy_kw": 4.0, "peak_reference_kw": 4.0}}},
    }), encoding="utf-8")
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"production": {"model_id": "generalist_v3_s44"}, "history": [{}], "candidates": []}),
                   encoding="utf-8")

    out = demo.list_versions(models_dir=str(tmp_path), registry_file=str(reg))
    assert len(out["versions"]) == 1
    v = out["versions"][0]
    assert v["is_production"] is True and v["tag"] == "v3" and v["seed"] == 44
    assert v["kpis"]["cost_total"] == 0.834
    assert v["per_asset"]["electrical_storage"]["cost_ratio"] == 0.9
    assert v["weights_present"] is False
    assert out["registry"] == {"history_entries": 1, "staged_candidates": 0}
    assert client.get("/demo/versions").status_code == 200


def test_pipeline_overview_marks_live_and_unbuilt_steps():
    """Every step names a tool; unbuilt steps are never marked live."""
    out = demo.pipeline_overview({"model_id": "generalist_v3_s44"})
    steps = [s for ph in out["phases"] for s in ph["steps"]]
    assert [ph["phase"] for ph in out["phases"]] == ["Phase 1", "Phase 2", "Phase 3"]
    assert all(s["name"] and s["tool"] and s["metric"] for s in steps)
    eda = next(s for s in steps if s["name"] == "Explore data")
    assert "Matplotlib" in eda["tool"] and "solar" in eda["what"]
    assert eda["live"] == (demo.os.path.isfile("reports/eda/EDA_SUMMARY.md"))
    release = next(s for s in steps if s["name"] == "Package and ship")
    assert release["live"] is True and "Production weights" in release["what"]
    drift = next(s for s in steps if s["name"] == "Detect drift")
    assert drift["metric"]
    serve = next(s for s in steps if s["name"] == "Serve")
    assert serve["live"] is True and "generalist_v3_s44" in serve["metric"]
    assert client.get("/demo/pipeline").status_code == 200


def test_pipeline_steps_point_to_existing_code():
    """Every proof file listed for a pipeline step exists in the repository."""
    out = demo.pipeline_overview({"model_id": "x"})
    for ph in out["phases"]:
        for st in ph["steps"]:
            assert st["files"], st["name"]
            missing = [f["path"] for f in st["files"] if not f["exists"]]
            assert not missing, f"{st['name']}: {missing}"


def test_replay_storage_includes_verification_and_comparison():
    """Replay verifies identical inputs and compares RL vs Price Rule."""
    desc, _ = demo.build_descriptor("configs/descriptors/residential_battery_10kwh.yaml")
    out = demo.replay_storage(desc, "heatwave_peak", lambda obs: -0.5, initial_soc=0.6)
    v = out["verification"]
    assert v["same_initial_soc"] and v["same_tariff"] and v["same_net_load"] and v["same_constraints"]
    assert v["initial_soc"] == 0.6
    cmp = out["comparison"]
    assert cmp is not None and cmp["winner"] in {"rl_policy", "tou_rbc"}
    assert "service_delivered_kwh" in out["controllers"]["tou_rbc"]["summary"]


def test_transfer_demo_includes_dimension_factors():
    """Compatibility output includes human-readable contributing factors."""
    desc, in_train = demo.build_descriptor("configs/descriptors/unseen_supercapacitor_buffer.yaml")
    out = demo.transfer_demo(desc, in_train, None, "training_day")
    factors = out["compatibility"]["dimension_factors"]
    assert set(factors.keys()) == {"observation_space", "action_space", "asset_dynamics", "constraints", "response_timescale"}
