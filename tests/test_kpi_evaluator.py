"""
Tests for evaluate_generalist_kpis: KPIs must be measured against the uncontrolled
reference, must distinguish different behaviours, and must never be clamped.
"""
import numpy as np
import pytest

from src.envs.custom_assets import WaterHeaterEnv
from src.registry.gate import PromotionGate
from src.training.train_generalist_runner import (
    MultiAssetConditionedEnv,
    evaluate_generalist_kpis,
    water_heater_thermostat_action,
)


class ConstantPolicy:
    """Stand-in SB3 policy that always returns the same action."""

    def __init__(self, action: float):
        self.action = action

    def predict(self, obs, deterministic=True):
        assert obs.shape == (51,)
        return np.array([self.action], dtype=np.float32), None


class ReferencePolicy:
    """Reproduces the reference: storage idle, EV full charge, water heater thermostat."""

    def __init__(self):
        wh = next(e for e, _ in MultiAssetConditionedEnv(seed=0).asset_configs if isinstance(e, WaterHeaterEnv))
        self.wh = (wh.target_low, wh.target_high, wh.tank_mass, wh.specific_heat, wh.max_power)

    def predict(self, obs, deterministic=True):
        deadline, reversible, water_temp = obs[6], obs[8], obs[9]
        if reversible == 1.0:  # battery / thermal storage
            return np.array([0.0]), None
        if deadline == 7.0:  # fleet EV charger descriptor
            return np.array([1.0]), None
        return np.array([water_heater_thermostat_action(float(water_temp), *self.wh)]), None


def test_reference_policy_scores_exactly_one():
    kpis = evaluate_generalist_kpis(ReferencePolicy(), n_eval_episodes=2, steps_per_episode=24)
    assert kpis["cost_total"] == pytest.approx(1.0)
    assert kpis["daily_peak_average"] == pytest.approx(1.0)
    for fam in kpis["per_asset"].values():
        assert fam["discomfort_cold"] == pytest.approx(fam["reference_discomfort_cold"])
        assert fam["unserved_energy"] == pytest.approx(fam["reference_unserved_energy"])


def test_different_behaviours_get_different_kpis():
    idle = evaluate_generalist_kpis(ConstantPolicy(-1.0), n_eval_episodes=2)
    full = evaluate_generalist_kpis(ConstantPolicy(1.0), n_eval_episodes=2)
    assert idle["cost_total"] != full["cost_total"]
    assert idle["daily_peak_average"] != full["daily_peak_average"]
    # A policy that never charges the EV leaves energy unserved; full power does not.
    assert idle["unserved_energy"] > 0.0
    assert full["unserved_energy"] == 0.0
    assert idle["per_asset"]["electric_vehicle_storage"]["unserved_energy"] > 0.0


def test_kpis_are_not_clamped():
    full = evaluate_generalist_kpis(ConstantPolicy(1.0), n_eval_episodes=2)
    # Charging every battery at full power around the clock costs more than idling.
    assert full["cost_total"] > 1.02
    assert full["daily_peak_average"] > 1.02


def test_evaluation_is_deterministic():
    a = evaluate_generalist_kpis(ConstantPolicy(0.3), n_eval_episodes=2, seed=7)
    b = evaluate_generalist_kpis(ConstantPolicy(0.3), n_eval_episodes=2, seed=7)
    assert a == b


def test_gate_rejects_policy_that_never_acts(tmp_path):
    gate = PromotionGate(registry_file=str(tmp_path / "reg.json"))
    kpis = evaluate_generalist_kpis(ConstantPolicy(-1.0), n_eval_episodes=2)
    audit = gate.evaluate_candidate("never_acts", kpis)
    assert audit["decision"] == "FAIL"
    assert any("Unserved energy" in v for v in audit["violations"])
