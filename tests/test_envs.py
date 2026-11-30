"""Tests for custom Gymnasium environments."""
import numpy as np
import pytest

from src.assets.schema import AssetDescriptor
from src.envs.asset_conditioned_wrapper import AssetConditionedWrapper
from src.envs.custom_assets import DeferrableLoadEnv, WaterHeaterEnv
from src.envs.domain_randomization import DomainRandomizationWrapper


def test_water_heater_env_runs():
    env = WaterHeaterEnv(episode_length=48, seed=42)
    obs, info = env.reset()
    assert len(obs) == 6
    assert 0 <= obs[0] <= 100  # water temp

    total_reward = 0
    for _ in range(48):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated:
            break

    assert terminated


def test_deferrable_load_env_runs():
    env = DeferrableLoadEnv(episode_length=48, seed=42)
    obs, info = env.reset()
    assert len(obs) == 6

    for _ in range(48):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            break


def test_asset_conditioned_wrapper_extends_obs():
    env = WaterHeaterEnv(episode_length=24, seed=42)
    descriptor = AssetDescriptor(
        asset_id="test_heater", family="water_heater",
        capacity=200.0, power_limit=4.5, efficiency=0.95,
        action_min=-1.0, action_max=1.0, response_time="medium",
        reversible=False,
    )
    wrapped = AssetConditionedWrapper(env, descriptor)
    obs, _ = wrapped.reset()

    # Original obs is 6-dim, descriptor adds 9-dim = 15 total
    assert len(obs) == 15
    # First 9 elements should be the descriptor vector
    expected_vec = descriptor.to_vector()
    np.testing.assert_array_almost_equal(obs[:9], expected_vec)


def test_domain_randomization_adds_noise():
    env = WaterHeaterEnv(episode_length=10, seed=42)
    descriptor = AssetDescriptor(
        asset_id="test", family="water_heater",
        capacity=200.0, power_limit=4.5, efficiency=0.95,
    )
    wrapped = AssetConditionedWrapper(env, descriptor)
    rand_env = DomainRandomizationWrapper(wrapped, obs_noise_std=0.1, seed=42)

    obs1, _ = rand_env.reset(seed=42)
    # Reset the base env with same seed to get clean obs
    clean_obs, _ = wrapped.reset(seed=42)

    # Noisy obs should differ from clean obs (with high probability)
    assert obs1.shape == clean_obs.shape
    assert not np.allclose(obs1, clean_obs)


def test_domain_randomization_descriptor():
    desc = AssetDescriptor(
        asset_id="battery_10kwh", family="electrical_storage",
        capacity=10.0, power_limit=5.0, efficiency=0.95,
        service_requirement=0.8, deadline=6.0,
        response_time="fast", reversible=True,
    )
    rng = np.random.RandomState(42)
    randomized = DomainRandomizationWrapper.randomize_asset_descriptor(desc, noise_pct=0.10, rng=rng)

    assert randomized.asset_id == "battery_10kwh_rand"
    assert randomized.family == "electrical_storage"
    assert randomized.capacity != desc.capacity  # Should be jittered
    assert 0.5 <= randomized.efficiency <= 1.0


def test_battery_storage_env_dynamics():
    from src.envs.custom_assets import BatteryStorageEnv
    env = BatteryStorageEnv(capacity_kwh=10.0, power_limit_kw=5.0, efficiency=0.90, episode_length=24, seed=42)
    obs, info = env.reset(seed=42)
    assert len(obs) == 6
    initial_soc = obs[0]

    # Test charging
    action_charge = np.array([1.0], dtype=np.float32)
    obs, reward, term, trunc, info = env.step(action_charge)
    assert obs[0] > initial_soc
    assert info["p_actual_kw"] > 0

    # Test discharging
    action_discharge = np.array([-1.0], dtype=np.float32)
    obs, reward, term, trunc, info = env.step(action_discharge)
    assert info["p_actual_kw"] < 0


def test_ev_charging_env_deadline_and_unserved_penalty():
    from src.envs.custom_assets import EVChargingEnv
    # Zero charge action should result in unserved energy when deadline elapses
    env = EVChargingEnv(battery_capacity_kwh=50.0, power_limit_kw=7.0, target_soc=0.90, deadline_hours=4.0, episode_length=10, seed=42)
    obs, _ = env.reset(seed=42)
    assert len(obs) == 6

    zero_action = np.array([0.0], dtype=np.float32)
    for _ in range(5):
        obs, reward, term, trunc, info = env.step(zero_action)

    assert info["unserved_energy_kwh"] > 0.0


def test_thermal_storage_env_runs():
    from src.envs.custom_assets import ThermalStorageEnv
    env = ThermalStorageEnv(capacity_kwh_th=20.0, power_limit_kw=5.0, episode_length=24, seed=42)
    obs, _ = env.reset(seed=42)
    assert len(obs) == 6
    obs, reward, term, trunc, info = env.step(np.array([0.5], dtype=np.float32))
    assert 0.0 <= obs[0] <= 1.0


def test_fleet_vpp_coordination_and_safety_curtailment():
    from src.envs.custom_assets import (
        BatteryStorageEnv,
        DeferrableLoadEnv,
        EVChargingEnv,
        FleetVPPEnv,
        WaterHeaterEnv,
    )
    sub1 = BatteryStorageEnv(power_limit_kw=10.0, episode_length=12, seed=1)
    sub2 = EVChargingEnv(power_limit_kw=11.0, episode_length=12, seed=2)
    sub3 = WaterHeaterEnv(max_power_kw=5.0, episode_length=12, seed=3)
    sub4 = DeferrableLoadEnv(power_kw=4.0, episode_length=12, seed=4)

    # Total max potential requested = 10 + 11 + 5 + 4 = 30 kW
    # Substation cap set to 15 kW -> must trigger safety curtailment
    vpp = FleetVPPEnv([sub1, sub2, sub3, sub4], max_substation_kw=15.0, episode_length=12, seed=42)
    obs, _ = vpp.reset(seed=42)

    # All requesting max positive power
    max_action = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    obs, reward, term, trunc, info = vpp.step(max_action)

    assert info["total_fleet_kw"] <= 15.01  # Curtailed within substation transformer limit
    assert info["grid_curtailment_active"] is True
    assert info["substation_headroom_kw"] >= 0.0




def test_water_heater_energy_balance_is_controllable():
    """Standby loss is in W/K: an idle tank cools slowly and a thermostat holds the band."""
    from src.training.train_generalist_runner import water_heater_thermostat_action

    idle = WaterHeaterEnv(tank_volume_liters=200.0, max_power_kw=4.0, episode_length=24, seed=1)
    idle.reset(seed=1)
    idle.water_temp = 60.0
    idle._hour = 2  # night: minimal hot-water draw
    _, _, _, _, info = idle.step(np.array([0.0]))
    assert 59.0 < info["water_temp_c"] < 60.0  # ~80 W loss on a 200 L tank, not ~20 kW

    env = WaterHeaterEnv(tank_volume_liters=200.0, max_power_kw=4.0, episode_length=240, seed=1)
    obs, _ = env.reset(seed=1)
    temps, heat_kwh = [], 0.0
    for _ in range(240):
        a = water_heater_thermostat_action(float(obs[0]), env.target_low, env.target_high,
                                           env.tank_mass, env.specific_heat, env.max_power)
        obs, _, _, _, info = env.step(np.array([a]))
        temps.append(info["water_temp_c"])
        heat_kwh += info["heating_kw"]
    assert min(temps) >= env.target_low and max(temps) <= env.target_high
    assert 1.0 < heat_kwh / 10 < 15.0  # plausible kWh/day for a 200 L tank


def test_thermal_storage_chiller_serves_cooling_demand():
    """Idle storage: the chiller meets demand. Discharging offsets chiller load; charging adds to it."""
    from src.envs.custom_assets import ThermalStorageEnv

    def one_step(action: float):
        env = ThermalStorageEnv(capacity_kwh_th=25.0, power_limit_kw=6.0, episode_length=24, seed=3)
        env.reset(seed=3)
        env._hour = 15  # hot afternoon, peak tariff
        env.soc = 0.8
        _, reward, _, _, info = env.step(np.array([action], dtype=np.float32))
        return reward, info

    r_idle, i_idle = one_step(0.0)
    assert i_idle["cooling_demand_kw_th"] > 0
    assert i_idle["chiller_kw"] == pytest.approx(i_idle["cooling_demand_kw_th"] / 3.2)
    assert r_idle == pytest.approx(-i_idle["chiller_kw"] * 0.30)

    r_dis, i_dis = one_step(-1.0)
    r_chg, i_chg = one_step(1.0)
    assert i_dis["chiller_kw"] < i_idle["chiller_kw"] < i_chg["chiller_kw"]
    assert r_chg < r_idle < r_dis


def test_battery_reward_peak_penalty_and_no_export_credit():
    from src.envs.custom_assets import BatteryStorageEnv

    def one_step(action: float, hour: int, soc: float = 0.5):
        env = BatteryStorageEnv(capacity_kwh=10.0, power_limit_kw=5.0, efficiency=0.92, episode_length=24, seed=4)
        env.reset(seed=4)
        env._hour, env.soc = hour, soc
        return env.step(np.array([action], dtype=np.float32))

    # Night (low load): full-power charging pushes import above 4 kW and is penalised.
    _, r_full, _, _, i_full = one_step(1.0, hour=0)
    _, r_half, _, _, i_half = one_step(0.2, hour=0)
    assert i_full["peak_excess_kw"] > 0 and i_half["peak_excess_kw"] == 0.0
    assert r_full < -(i_full["p_actual_kw"] * 0.07)  # worse than its energy cost alone

    # Evening (load ~1 kW): discharging more than the load exports; the export earns nothing.
    _, r_dis, _, _, i_dis = one_step(-1.0, hour=18, soc=0.9)
    load = i_dis["grid_kw"] - i_dis["p_actual_kw"]
    assert i_dis["grid_kw"] < 0
    expected = -((0.0 - load) * 0.28 + 0.005 * abs(i_dis["p_actual_kw"]))
    assert r_dis == pytest.approx(expected, abs=1e-6)


def test_multi_asset_env_unifies_heterogeneous_spaces():
    """MultiAssetEnv must cover the widest obs/action bounds across all child environments."""
    from src.envs.custom_assets import BatteryStorageEnv, EVChargingEnv
    from src.envs.multi_asset_env import MultiAssetEnv

    ev_desc = AssetDescriptor(asset_id="ev", family="electric_vehicle_storage", capacity=60.0, power_limit=7.4, action_min=0.0, action_max=1.0, reversible=False)
    bat_desc = AssetDescriptor(asset_id="bat", family="electrical_storage", capacity=10.0, power_limit=5.0, action_min=-1.0, action_max=1.0, reversible=True)
    # Put unipolar EV first and bipolar Battery second to verify space unification
    env = MultiAssetEnv([
        (lambda: EVChargingEnv(episode_length=10, seed=1), ev_desc),
        (lambda: BatteryStorageEnv(episode_length=10, seed=2), bat_desc),
    ])
    assert env.action_space.low[0] == pytest.approx(-1.0)
    assert env.action_space.high[0] == pytest.approx(1.0)
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape
    obs2, _, _, _, _ = env.step(np.array([-0.5], dtype=np.float32))
    assert obs2.shape == env.observation_space.shape
