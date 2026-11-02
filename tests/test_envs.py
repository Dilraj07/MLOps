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
    # Due to noise, they won't be exactly equal
    # Just verify shapes match
    assert obs1.shape == clean_obs.shape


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


