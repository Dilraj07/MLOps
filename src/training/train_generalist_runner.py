"""
Multi-asset training runner for Generalist SAC and Load Forecaster.
Trains across heterogeneous asset families (Stationary Battery, Fleet EVSE,
Thermal PCM Storage, Thermostatic Water Heater) and saves checkpoints.
"""
from __future__ import annotations

import os
import sys

# Ensure torch is loaded first to prevent Windows OpenMP DLL (WinError 1114) collisions
try:
    import torch  # noqa: F401
except ImportError:
    pass

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath("."))

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import joblib
import numpy as np
import pandas as pd
from gymnasium import spaces
from sklearn.ensemble import HistGradientBoostingRegressor
from stable_baselines3 import SAC

from src.assets.schema import AssetDescriptor
from src.envs.custom_assets import (
    BatteryStorageEnv,
    EVChargingEnv,
    ThermalStorageEnv,
    WaterHeaterEnv,
)


class MultiAssetConditionedEnv(gym.Env):
    """
    Unified multi-asset Gymnasium environment.
    Randomly or cyclically samples across heterogeneous asset families,
    prepending the 9-dimensional asset physics descriptor vector to the observation.
    """
    metadata = {"render_modes": []}

    def __init__(self, asset_configs: Optional[List[Tuple[gym.Env, AssetDescriptor]]] = None, seed: Optional[int] = None):
        super().__init__()
        self._rng = np.random.RandomState(seed or 42)

        if asset_configs is None:
            # Load default heterogeneous asset fleet
            battery_desc = AssetDescriptor.load_yaml("configs/descriptors/residential_battery_10kwh.yaml")
            ev_desc = AssetDescriptor.load_yaml("configs/descriptors/fleet_ev_charger_7kw.yaml")
            thermal_desc = AssetDescriptor.load_yaml("configs/descriptors/thermal_pcm_storage_25kwh.yaml")
            wh_desc = AssetDescriptor.load_yaml("configs/descriptors/domestic_hot_water_heater_4kw.yaml")

            asset_configs = [
                (BatteryStorageEnv(capacity_kwh=10.0, power_limit_kw=5.0, episode_length=240, seed=seed), battery_desc),
                (EVChargingEnv(battery_capacity_kwh=60.0, power_limit_kw=7.4, episode_length=240, seed=seed), ev_desc),
                (ThermalStorageEnv(capacity_kwh_th=25.0, power_limit_kw=6.0, episode_length=240, seed=seed), thermal_desc),
                (WaterHeaterEnv(tank_volume_liters=200.0, max_power_kw=4.0, episode_length=240, seed=seed), wh_desc),
            ]

        self.asset_configs = asset_configs
        self.num_assets = len(asset_configs)
        self.current_idx = 0
        self.active_env: gym.Env = self.asset_configs[0][0]
        self.active_desc: AssetDescriptor = self.asset_configs[0][1]

        # 9-dim descriptor + 42-dim asset state = 51-dim observation (matching CityLearn & serving contract)
        self.descriptor_dim = 9
        self.state_dim = 42
        self.total_obs_dim = self.descriptor_dim + self.state_dim

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.total_obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
        )

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.RandomState(seed)

        # Randomly select asset family for diversity
        self.current_idx = int(self._rng.randint(0, self.num_assets))
        self.active_env, self.active_desc = self.asset_configs[self.current_idx]

        env_seed = int(self._rng.randint(0, 100000))
        raw_obs, info = self.active_env.reset(seed=env_seed)
        composite_obs = self._assemble_obs(raw_obs)
        info["asset_family"] = self.active_desc.family
        info["asset_id"] = self.active_desc.asset_id
        return composite_obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        raw_obs, reward, terminated, truncated, info = self.active_env.step(action)
        composite_obs = self._assemble_obs(raw_obs)
        info["asset_family"] = self.active_desc.family
        info["asset_id"] = self.active_desc.asset_id
        return composite_obs, float(reward), terminated, truncated, info

    def _assemble_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        desc_vec = np.array(self.active_desc.to_vector(), dtype=np.float32)
        raw_flat = np.asarray(raw_obs, dtype=np.float32).flatten()
        if len(raw_flat) < self.state_dim:
            raw_flat = np.pad(raw_flat, (0, self.state_dim - len(raw_flat)))
        elif len(raw_flat) > self.state_dim:
            raw_flat = raw_flat[:self.state_dim]
        return np.concatenate([desc_vec, raw_flat]).astype(np.float32)


def train_and_save_generalist(
    total_timesteps: int = 2500,
    output_path: str = "models/generalist_sac.zip",
    seed: int = 42,
    buffer_size: int = 10000,
    batch_size: int = 64,
    learning_starts: int = 100,
    base_model_path: Optional[str] = None,
) -> str:
    """
    Train Generalist SAC across heterogeneous asset environments and save checkpoint.
    When ``base_model_path`` points to a compatible 51-dim checkpoint, fine-tune from
    it instead of starting from random weights.

    Args:
        total_timesteps: Environment steps (1 step = 1 simulated hour).
        output_path: Where to save the SB3 checkpoint.
        seed: Random seed for the environments and SAC.
        buffer_size: Replay buffer capacity in transitions.
        batch_size: Gradient-step minibatch size.
        learning_starts: Random-action steps collected before learning begins.
        base_model_path: Optional existing SAC checkpoint to warm-start from.

    Returns:
        ``output_path``.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    env = MultiAssetConditionedEnv(seed=seed)

    model = None
    if base_model_path and os.path.exists(base_model_path):
        try:
            loaded = SAC.load(base_model_path, env=env, custom_objects={"buffer_size": buffer_size})
            if getattr(loaded.observation_space, "shape", None) == env.observation_space.shape:
                model = loaded
                print(
                    f"[generalist_sac] Fine-tuning SAC from {base_model_path} on "
                    f"{env.num_assets} asset families for {total_timesteps} steps..."
                )
        except Exception as exc:
            print(f"[generalist_sac] Could not warm-start from {base_model_path} ({exc}); training fresh.")

    if model is None:
        print(f"[generalist_sac] Training SAC on {env.num_assets} asset families for {total_timesteps} steps...")
        model = SAC(
            policy="MlpPolicy",
            env=env,
            learning_rate=3e-4,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=0.005,
            gamma=0.99,
            seed=seed,
            verbose=0,
        )
        model.learn(total_timesteps=total_timesteps)
    else:
        model.learn(total_timesteps=total_timesteps, reset_num_timesteps=False)

    model.save(output_path)
    print(f"[generalist_sac] Saved trained generalist SAC model to {output_path}")
    # NOTE: sac_cz1.zip is the production multi-building policy (obs_space=88, action_space=25).
    # It must NEVER be overwritten by a generalist retrain (obs_space=51, action_space=1).
    # The closed-loop retrain always writes to a timestamped candidate path and goes through
    # PromotionGate before any hot-swap — it does not touch sac_cz1.zip.
    return output_path


def _reference_action(env: gym.Env, raw_obs: np.ndarray) -> float:
    """Uncontrolled reference action for one asset (the KPI denominator).

    * Battery and thermal storage: idle (0.0), as NoControlAgent.
    * EV charger: charge at full power whenever plugged in (uncontrolled charging).
    * Water heater: modulating thermostat that adds the energy needed to bring the tank
      back to the comfort-band midpoint (no heating above it).
    """
    if isinstance(env, EVChargingEnv):
        return 1.0
    if isinstance(env, WaterHeaterEnv):
        return water_heater_thermostat_action(
            float(raw_obs[0]), env.target_low, env.target_high, env.tank_mass, env.specific_heat, env.max_power
        )
    return 0.0


def water_heater_thermostat_action(
    water_temp_c: float, target_low: float, target_high: float,
    tank_mass_kg: float, specific_heat: float, max_power_kw: float,
) -> float:
    """Fraction of heater power (0..1) that lifts the tank to the comfort-band midpoint in one hour."""
    midpoint = 0.5 * (target_low + target_high)
    need_kj = max(0.0, midpoint - water_temp_c) * tank_mass_kg * specific_heat
    return float(np.clip(need_kj / (max_power_kw * 3600.0), 0.0, 1.0))


def _step_energy(env: gym.Env, raw_obs: np.ndarray, info: Dict[str, Any]) -> Tuple[float, float]:
    """Return (grid import kW, tariff $/kWh) for the step just taken.

    The tariff is read from the pre-step observation, i.e. the hour the energy was used.
    """
    if isinstance(env, BatteryStorageEnv):
        return max(0.0, float(info["net_load_kw"])), float(raw_obs[1])
    if isinstance(env, EVChargingEnv):
        return max(0.0, float(info["p_actual_kw"])), float(raw_obs[3])
    if isinstance(env, ThermalStorageEnv):
        return max(0.0, float(info["chiller_kw"])), float(raw_obs[3])
    if isinstance(env, WaterHeaterEnv):
        return max(0.0, float(info["heating_kw"])), float(info["price"])
    raise TypeError(f"No energy accounting for {type(env).__name__}")


def _rollout(
    asset_index: int,
    seed: int,
    steps: int,
    policy: Optional[Any],
) -> Dict[str, Any]:
    """Run one asset for ``steps`` hours with the policy, or the reference when ``policy`` is None.

    A fresh environment is built per rollout so the policy and the reference see the
    same exogenous sequence (load, demand, prices, arrivals) for a given seed.
    """
    wrapper = MultiAssetConditionedEnv(seed=seed)
    env, desc = wrapper.asset_configs[asset_index]
    raw_obs, _ = env.reset(seed=seed)
    hourly_kw: List[float] = []
    cost = cold = hot = 0.0
    unserved = 0.0
    for _ in range(steps):
        if policy is None:
            action = np.array([_reference_action(env, raw_obs)], dtype=np.float32)
        else:
            wrapper.active_desc = desc
            action, _ = policy.predict(wrapper._assemble_obs(raw_obs), deterministic=True)
            action = np.clip(np.asarray(action, dtype=np.float32).flatten()[:1], -1.0, 1.0)
        next_obs, _, term, trunc, info = env.step(action)
        kw, price = _step_energy(env, raw_obs, info)
        hourly_kw.append(kw)
        cost += kw * price  # 1-hour steps, so kW == kWh
        if isinstance(env, WaterHeaterEnv):
            cold += max(0.0, env.target_low - info["water_temp_c"])
            hot += max(0.0, info["water_temp_c"] - env.target_high)
        if isinstance(env, EVChargingEnv):
            unserved = float(info["unserved_energy_kwh"])  # cumulative within the rollout
        raw_obs = next_obs
        if term or trunc:
            break
    days = [hourly_kw[i:i + 24] for i in range(0, len(hourly_kw), 24)]
    return {
        "family": desc.family,
        "cost": cost,
        "mean_daily_peak_kw": float(np.mean([max(d) for d in days])) if days else 0.0,
        "discomfort_cold": cold,
        "discomfort_hot": hot,
        "unserved_energy": unserved,
    }


def evaluate_generalist_kpis(
    model_or_path: Any,
    n_eval_episodes: int = 4,
    steps_per_episode: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure a policy against an uncontrolled reference on every training asset.

    For each asset in MultiAssetConditionedEnv and each of ``n_eval_episodes`` seeds, the
    policy and the reference (:func:`_reference_action`) are rolled out for
    ``steps_per_episode`` hours on identical exogenous inputs. Nothing is clamped.

    Returns:
        Dict with
        * ``cost_total``: total policy electricity cost / total reference cost (reference = 1.0).
        * ``daily_peak_average``: sum over assets of mean daily peak kW, policy / reference.
        * ``discomfort_cold`` / ``discomfort_hot``: water-heater degree-hours outside the
          comfort band, summed over all rollouts (policy only).
        * ``unserved_energy``: EV kWh short of the target SOC at departure, summed (policy only).
        * ``per_asset``: the same measurements per asset family for policy and reference.
          Reference comfort/unserved values show whether a violation is avoidable at all.

    Raises:
        TypeError: If an asset environment has no energy accounting.
    """
    model = SAC.load(model_or_path) if isinstance(model_or_path, str) else model_or_path
    n_assets = MultiAssetConditionedEnv(seed=seed).num_assets

    per_asset: Dict[str, Dict[str, float]] = {}
    totals = {"cost_p": 0.0, "cost_r": 0.0, "peak_p": 0.0, "peak_r": 0.0,
              "cold": 0.0, "hot": 0.0, "unserved": 0.0}
    for idx in range(n_assets):
        for ep in range(n_eval_episodes):
            ep_seed = seed + 1000 * idx + ep
            pol = _rollout(idx, ep_seed, steps_per_episode, model)
            ref = _rollout(idx, ep_seed, steps_per_episode, None)
            fam = per_asset.setdefault(pol["family"], {
                "cost_policy": 0.0, "cost_reference": 0.0, "peak_policy_kw": 0.0, "peak_reference_kw": 0.0,
                "discomfort_cold": 0.0, "discomfort_hot": 0.0, "unserved_energy": 0.0,
                "reference_discomfort_cold": 0.0, "reference_discomfort_hot": 0.0,
                "reference_unserved_energy": 0.0,
            })
            fam["cost_policy"] += pol["cost"]
            fam["cost_reference"] += ref["cost"]
            fam["peak_policy_kw"] += pol["mean_daily_peak_kw"] / n_eval_episodes
            fam["peak_reference_kw"] += ref["mean_daily_peak_kw"] / n_eval_episodes
            for key in ("discomfort_cold", "discomfort_hot", "unserved_energy"):
                fam[key] += pol[key]
                fam[f"reference_{key}"] += ref[key]
    for fam in per_asset.values():
        totals["cost_p"] += fam["cost_policy"]
        totals["cost_r"] += fam["cost_reference"]
        totals["peak_p"] += fam["peak_policy_kw"]
        totals["peak_r"] += fam["peak_reference_kw"]
        totals["cold"] += fam["discomfort_cold"]
        totals["hot"] += fam["discomfort_hot"]
        totals["unserved"] += fam["unserved_energy"]
        for key in list(fam):
            fam[key] = round(float(fam[key]), 4)

    def _ratio(num: float, den: float) -> float:
        return float(num / den) if den > 1e-9 else (1.0 if num <= 1e-9 else float("inf"))

    return {
        "cost_total": round(_ratio(totals["cost_p"], totals["cost_r"]), 4),
        "daily_peak_average": round(_ratio(totals["peak_p"], totals["peak_r"]), 4),
        "discomfort_cold": round(totals["cold"], 3),
        "discomfort_hot": round(totals["hot"], 3),
        "unserved_energy": round(totals["unserved"], 3),
        "per_asset": per_asset,
        "evaluation": {
            "reference": "uncontrolled (storage idle, EV charge-on-arrival, water-heater thermostat)",
            "episodes_per_asset": n_eval_episodes,
            "hours_per_episode": steps_per_episode,
            "seed": seed,
        },
    }


def train_and_save_load_forecaster(
    output_path: str = "models/load_forecaster.joblib",
    alias_path: str = "models/hist_gbm_forecaster.joblib",
    n_samples: int = 2000,
    seed: int = 42,
) -> str:
    """
    Train HistGradientBoostingRegressor for 24h net load forecasting and persist joblib artifact.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    rng = np.random.RandomState(seed)

    # Synthetic realistic building load feature dataset
    hours = np.tile(np.arange(24), n_samples // 24 + 1)[:n_samples]
    hour_sin = np.sin(2 * np.pi * hours / 24)
    hour_cos = np.cos(2 * np.pi * hours / 24)
    temp = 22.0 + 8.0 * np.sin(np.pi * (hours - 8) / 12) + rng.normal(0, 1.5, n_samples)
    solar = np.maximum(0.0, 800.0 * np.sin(np.pi * (hours - 6) / 12)) + rng.normal(0, 20.0, n_samples)
    price = np.where((hours >= 17) & (hours <= 21), 0.28, 0.12)

    # Base building consumption + weather dependency
    base_load = 5.0 + 2.5 * np.sin(2 * np.pi * (hours - 8) / 24) + 0.15 * np.maximum(0, temp - 24.0) + rng.normal(0, 0.4, n_samples)
    pv_gen = solar * 0.005
    net_load = np.maximum(0.2, base_load - pv_gen)

    # Lag features
    df = pd.DataFrame({
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "outdoor_temp": temp,
        "solar_irradiance": solar,
        "electricity_price": price,
        "net_load": net_load,
    })
    df["lag_1"] = df["net_load"].shift(1).bfill()
    df["lag_24"] = df["net_load"].shift(24).bfill()

    feature_cols = ["hour_sin", "hour_cos", "outdoor_temp", "solar_irradiance", "electricity_price", "lag_1", "lag_24"]
    X = df[feature_cols].values
    y = df["net_load"].values

    forecaster = HistGradientBoostingRegressor(max_iter=100, random_state=seed)
    forecaster.fit(X, y)

    joblib.dump(forecaster, output_path)
    joblib.dump(forecaster, alias_path)
    print(f"[load_forecaster] Saved forecaster model to {output_path} and {alias_path}")
    return output_path


if __name__ == "__main__":
    train_and_save_generalist(total_timesteps=1500)
    train_and_save_load_forecaster()
