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

    assert client.post("/demo/replay", json={"scenario_id": "nope"}).status_code == 404
    assert client.post("/demo/transfer", json={"descriptor_path": "../../etc/passwd"}).status_code == 400
    assert client.post("/demo/replay", json={"descriptor_path": EV}).status_code == 400
    assert client.post("/demo/safety/project", json={"soc": 0.93, "requested_action": 3}).json()["output_bound_engaged"]

    # Presentation traffic must not enter the live drift-monitor buffer.
    assert api._live_drift_monitor.get_status()["total_inferences_recorded"] == drift_before
