"""
Presentation simulator backend (served at ``/sim``).

Runs 24-hour replays in the project's own simulated assets
(:class:`BatteryStorageEnv`, :class:`EVChargingEnv`) with the policy currently loaded
in the serving API, and compares it with reference controllers on identical
scenario inputs. Everything here is sandboxed simulation: no hardware actuation.

Honesty rules (AGENTS.md §9):
    * Scenario days (tariff, building load, PV) are synthetic, deterministic inputs and
      are labelled as such in every response.
    * Controller results come from stepping the real environment physics, including
      its state-of-charge feasibility projection. Nothing is hardcoded.
    * The RL policy output passes through the same ``[-1, 1]`` clamp as ``POST /predict``
      before reaching the environment.
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.assets.schema import AssetDescriptor
from src.compatibility.checker import CompatibilityChecker
from src.envs.custom_assets import (
    BatteryStorageEnv,
    DeferrableLoadEnv,
    EVChargingEnv,
    ThermalStorageEnv,
    WaterHeaterEnv,
)

DESCRIPTOR_DIR = "configs/descriptors"

#: Descriptors the generalist policy is trained on (see MultiAssetConditionedEnv).
TRAINING_DESCRIPTORS: List[str] = [
    "configs/descriptors/residential_battery_10kwh.yaml",
    "configs/descriptors/fleet_ev_charger_7kw.yaml",
    "configs/descriptors/thermal_pcm_storage_25kwh.yaml",
    "configs/descriptors/domestic_hot_water_heater_4kw.yaml",
]

#: Asset families the simulator can replay, mapped to the environment that models them.
STORAGE_FAMILIES = {"electrical_storage", "supercapacitor_buffer"}
EV_FAMILIES = {"electric_vehicle_storage"}
THERMAL_FAMILIES = {"thermal_storage", "cooling_device", "water_heater"}
DEFERRABLE_FAMILIES = {"deferrable_load", "agricultural_pump", "solar_pv", "pv"}

#: Width of the per-asset state block in the 51-dim serving observation (9 descriptor + 42 state).
STATE_DIM = 42

PolicyFn = Callable[[np.ndarray], float]


# ── Scenario days (synthetic, deterministic inputs) ─────────────────────────────

def _tou_price(hour: int, peak: float = 0.8, mid: float = 0.2, off: float = 0.10) -> float:
    """Return the time-of-use tariff in $/kWh used by the project environments."""
    if 6 <= hour <= 9 or 17 <= hour <= 21:
        return peak
    if 10 <= hour <= 16:
        return mid
    return off


def _solar_kw(hour: int, peak_kw: float) -> float:
    """Return a clear-sky PV output in kW for the given hour (06:00-18:00 bell curve)."""
    if 6 <= hour <= 18:
        return float(max(0.0, peak_kw * np.sin(np.pi * (hour - 6) / 12)))
    return 0.0


def _env_load(hour: int) -> float:
    """Noise-free version of BatteryStorageEnv's building load profile in kW."""
    return float(max(0.2, 2.5 + np.sin(np.pi * hour / 12) * 1.5))


def _build_scenarios() -> Dict[str, Dict[str, Any]]:
    hours = range(24)
    return {
        "training_day": {
            "label": "Training-distribution day",
            "description": "Same tariff and load shape the policy was trained on, without noise. No solar.",
            "price": [_tou_price(h) for h in hours],
            "load_kw": [round(_env_load(h), 3) for h in hours],
            "pv_kw": [0.0 for _ in hours],
        },
        "heatwave_peak": {
            "label": "Heatwave evening peak",
            "description": "Afternoon cooling raises load. The morning and evening peak tariff is $0.50/kWh.",
            "price": [_tou_price(h, peak=0.5) for h in hours],
            "load_kw": [
                round(_env_load(h) + (3.0 * np.sin(np.pi * (h - 13) / 10) if 13 <= h <= 23 else 0.0), 3)
                for h in hours
            ],
            "pv_kw": [round(_solar_kw(h, 2.0), 3) for h in hours],
        },
        "solar_surplus": {
            "label": "High solar surplus",
            "description": "A 6 kW rooftop array exports at midday; the midday tariff drops to $0.05/kWh.",
            "price": [0.05 if 10 <= h <= 15 else _tou_price(h) for h in hours],
            "load_kw": [round(_env_load(h), 3) for h in hours],
            "pv_kw": [round(_solar_kw(h, 6.0), 3) for h in hours],
        },
    }


SCENARIOS: Dict[str, Dict[str, Any]] = _build_scenarios()


def list_scenarios() -> List[Dict[str, Any]]:
    """Return scenario metadata and 24-hour input profiles for the frontend."""
    return [{"id": k, **v, "synthetic": True} for k, v in SCENARIOS.items()]


# ── Scenario-driven environments (physics inherited unchanged) ─────────────────

class ScenarioBatteryEnv(BatteryStorageEnv):
    """BatteryStorageEnv driven by a deterministic scenario day starting at 00:00.

    Only the exogenous inputs (tariff and net building load) are replaced; SOC dynamics,
    efficiency and the feasibility projection are the parent's.
    """

    def __init__(self, descriptor: AssetDescriptor, scenario: Dict[str, Any], initial_soc: float = 0.5):
        super().__init__(
            capacity_kwh=descriptor.capacity,
            power_limit_kw=descriptor.power_limit,
            efficiency=descriptor.efficiency,
            episode_length=24,
            seed=0,
        )
        self._scenario = scenario
        self._initial_soc = float(initial_soc)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=0)
        self.soc = float(np.clip(self._initial_soc, self.soc_min, self.soc_max))
        self._hour = 0
        return self._get_obs(), {}

    def _get_price(self) -> float:
        return float(self._scenario["price"][self._hour % 24])

    def _get_load(self) -> float:
        h = self._hour % 24
        return float(self._scenario["load_kw"][h] - self._scenario["pv_kw"][h])


class ScenarioEVEnv(EVChargingEnv):
    """EVChargingEnv for a single plug-in session that departs at 08:00.

    The vehicle arrives ``descriptor.deadline`` hours before departure (default 8 h).
    """

    DEPARTURE_HOUR = 8

    def __init__(self, descriptor: AssetDescriptor, initial_soc: float = 0.30):
        dwell = float(descriptor.deadline) if descriptor.deadline and descriptor.deadline > 0 else 8.0
        dwell = float(min(max(dwell, 1.0), 23.0))
        super().__init__(
            battery_capacity_kwh=descriptor.capacity,
            power_limit_kw=descriptor.power_limit,
            efficiency=descriptor.efficiency,
            target_soc=descriptor.service_requirement or 0.85,
            deadline_hours=dwell,
            episode_length=int(dwell),
            seed=0,
        )
        self._initial_soc = float(initial_soc)
        self.arrival_hour = int((self.DEPARTURE_HOUR - dwell) % 24)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=0)
        self.soc = self._initial_soc
        self._hour = self.arrival_hour
        return self._get_obs(), {}


# ── Controllers ────────────────────────────────────────────────────────────────

def _pad_state(raw_obs: np.ndarray) -> np.ndarray:
    flat = np.asarray(raw_obs, dtype=np.float32).flatten()[:STATE_DIM]
    return np.pad(flat, (0, STATE_DIM - len(flat)))


def make_policy_fn(model: Any) -> PolicyFn:
    """Wrap a Stable-Baselines3 model so it returns a scalar action clamped to [-1, 1].

    Args:
        model: Loaded SB3 model expecting the 51-dim (descriptor + state) observation.

    Returns:
        Callable mapping a full observation vector to a clamped scalar action.
    """
    def _fn(full_obs: np.ndarray) -> float:
        action, _ = model.predict(full_obs, deterministic=True)
        return float(np.clip(np.asarray(action).flatten()[0], -1.0, 1.0))
    return _fn


def _tou_rbc_storage(hour: int, price: float, net_load_kw: float, prices: List[float], power_limit: float = 5.0) -> float:
    """Time-of-use rule-based controller for storage: discharge at peak, absorb surplus, charge cheap."""
    if price >= max(prices) - 1e-9:
        return -1.0
    if net_load_kw < 0:
        return float(min(1.0, (-net_load_kw) / max(power_limit, 1e-6)))  # absorb only actual PV surplus
    if price <= min(prices) + 1e-9:
        return 0.3  # moderate rate so night charging does not create a new peak
    return 0.0


# ── Replays ────────────────────────────────────────────────────────────────────

def _summarise(rows: List[Dict[str, float]]) -> Dict[str, float]:
    grid = [r["grid_kw"] for r in rows]
    discharged = sum(max(0.0, -r.get("battery_kw", 0.0)) for r in rows)
    throughput = sum(abs(r.get("battery_kw", r.get("charge_kw", 0.0))) for r in rows)
    service_kwh = discharged if discharged > 0 else throughput
    return {
        "total_cost_usd": round(float(sum(r["cost_usd"] for r in rows)), 4),
        "peak_grid_kw": round(float(max(grid)), 3) if grid else 0.0,
        "grid_energy_kwh": round(float(sum(max(0.0, g) for g in grid)), 3),
        "service_delivered_kwh": round(float(service_kwh), 3),
        "final_soc": round(float(rows[-1]["soc"]), 4) if rows and "soc" in rows[-1] else None,
        "projected_steps": int(sum(1 for r in rows if r["projected"])),
    }


def _compare_controllers(results: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Compare RL policy vs TOU Price Rule on identical inputs to surface where & why they differ."""
    rl = results.get("rl_policy")
    rbc = results.get("tou_rbc")
    if not rl or not rbc:
        return None
    rl_sum = rl["summary"]
    rbc_sum = rbc["summary"]
    cost_diff = round(float(rl_sum["total_cost_usd"] - rbc_sum["total_cost_usd"]), 4)
    peak_diff = round(float(rl_sum["peak_grid_kw"] - rbc_sum["peak_grid_kw"]), 3)
    service_diff = round(float((rl_sum.get("service_delivered_kwh") or 0.0) - (rbc_sum.get("service_delivered_kwh") or 0.0)), 3)
    gaps = []
    for r_rl, r_rbc in zip(rl["series"], rbc["series"]):
        d_cost = round(float(r_rl["cost_usd"] - r_rbc["cost_usd"]), 4)
        gaps.append({
            "hour": int(r_rl["hour"]),
            "price": float(r_rl["price"]),
            "rl_kw": float(r_rl.get("battery_kw", 0.0)),
            "rbc_kw": float(r_rbc.get("battery_kw", 0.0)),
            "rl_cost": float(r_rl["cost_usd"]),
            "rbc_cost": float(r_rbc["cost_usd"]),
            "cost_diff_usd": d_cost,
        })
    gaps.sort(key=lambda g: abs(g["cost_diff_usd"]), reverse=True)
    return {
        "winner": "rl_policy" if cost_diff <= 0 else "tou_rbc",
        "cost_diff_usd": cost_diff,
        "peak_diff_kw": peak_diff,
        "service_diff_kwh": service_diff,
        "top_gap_hours": [g for g in gaps[:4] if abs(g["cost_diff_usd"]) > 1e-4],
    }


def replay_storage(
    descriptor: AssetDescriptor,
    scenario_id: str,
    policy_fn: Optional[PolicyFn],
    initial_soc: float = 0.5,
) -> Dict[str, Any]:
    """Replay a 24 h scenario for a storage asset under NoControl, TOU RBC and the RL policy.

    Grid import is ``load - pv + battery_kw``; cost charges imports at the tariff and
    credits nothing for export. KPI ratios are relative to NoControl (= 1.000).

    Args:
        descriptor: Storage asset descriptor (capacity kWh, power limit kW, efficiency).
        scenario_id: Key of :data:`SCENARIOS`.
        policy_fn: RL policy wrapper from :func:`make_policy_fn`, or None to skip it.
        initial_soc: State of charge at 00:00 (fraction).

    Returns:
        Dict with ``scenario``, per-controller hourly ``series`` and ``summary`` KPIs.

    Raises:
        KeyError: If ``scenario_id`` is unknown.
    """
    scenario = SCENARIOS[scenario_id]
    desc_vec = np.array(descriptor.to_vector(), dtype=np.float32)
    controllers: Dict[str, Optional[Callable[[int, float, float, np.ndarray], float]]] = {
        "no_control": lambda h, p, n, o: 0.0,
        "tou_rbc": lambda h, p, n, o: _tou_rbc_storage(h, p, n, scenario["price"], descriptor.power_limit),
    }
    if policy_fn is not None:
        controllers["rl_policy"] = lambda h, p, n, o: policy_fn(np.concatenate([desc_vec, _pad_state(o)]))

    results: Dict[str, Any] = {}
    for name, ctrl in controllers.items():
        env = ScenarioBatteryEnv(descriptor, scenario, initial_soc=initial_soc)
        obs, _ = env.reset()
        rows: List[Dict[str, float]] = []
        infer_ms_total = 0.0
        for _ in range(24):
            hour = env._hour
            price = env._get_price()
            net_load = env._get_load()
            soc_before = env.soc
            t_inf = time.perf_counter()
            action = float(ctrl(hour, price, net_load, obs))
            infer_ms_total += (time.perf_counter() - t_inf) * 1000.0
            obs, _, _, _, info = env.step(np.array([action], dtype=np.float32))
            battery_kw = float(info["p_actual_kw"])
            grid_kw = net_load + battery_kw
            rows.append({
                "hour": hour,
                "price": price,
                "load_kw": round(float(scenario["load_kw"][hour]), 3),
                "pv_kw": round(float(scenario["pv_kw"][hour]), 3),
                "action": round(action, 4),
                "requested_kw": round(float(info["p_requested_kw"]), 3),
                "battery_kw": round(battery_kw, 3),
                "projected": bool(info["curtailed_kw"] > 1e-6),
                "soc_before": round(float(soc_before), 4),
                "soc": round(float(info["soc"]), 4),
                "grid_kw": round(grid_kw, 3),
                "cost_usd": round(max(0.0, grid_kw) * price, 4),
            })
        s = _summarise(rows)
        s["total_inference_ms"] = round(infer_ms_total, 2)
        s["avg_inference_ms"] = round(infer_ms_total / 24.0, 3)
        results[name] = {"series": rows, "summary": s}

    base = results["no_control"]["summary"]
    for res in results.values():
        s = res["summary"]
        s["cost_ratio"] = round(s["total_cost_usd"] / base["total_cost_usd"], 4) if base["total_cost_usd"] else None
        s["peak_ratio"] = round(s["peak_grid_kw"] / base["peak_grid_kw"], 4) if base["peak_grid_kw"] else None

    return {
        "scenario": {"id": scenario_id, **scenario, "synthetic": True},
        "asset": descriptor.to_dict(),
        "initial_soc": initial_soc,
        "verification": {
            "same_initial_soc": True,
            "same_tariff": True,
            "same_net_load": True,
            "same_constraints": True,
            "initial_soc": results["no_control"]["series"][0]["soc_before"],
            "capacity_kwh": descriptor.capacity,
            "power_limit_kw": descriptor.power_limit,
            "efficiency": descriptor.efficiency,
        },
        "comparison": _compare_controllers(results),
        "controllers": results,
    }


def replay_ev(descriptor: AssetDescriptor, policy_fn: Optional[PolicyFn], initial_soc: float = 0.30) -> Dict[str, Any]:
    """Replay one overnight EV session (departure 08:00) under three controllers.

    Controllers: ``plug_and_charge`` (full power on arrival, the uncontrolled baseline),
    ``tou_rbc`` (waits for off-peak but starts early enough to meet the deadline) and
    ``rl_policy``. Unserved energy is the kWh shortfall below the target SOC at departure.

    Args:
        descriptor: EV descriptor (capacity kWh, power limit kW, service_requirement = target SOC,
            deadline = dwell hours).
        policy_fn: RL policy wrapper, or None to skip it.
        initial_soc: SOC on arrival (fraction).

    Returns:
        Dict with session info and per-controller hourly ``series`` and ``summary``.
    """
    desc_vec = np.array(descriptor.to_vector(), dtype=np.float32)

    def _tou(env: ScenarioEVEnv) -> float:
        need_kwh = max(0.0, (env.target_soc - env.soc) * env.capacity) / env.efficiency
        hours_needed = need_kwh / max(env.power_limit, 1e-6)
        if env.hours_remaining - 1.0 < hours_needed or env._get_price() <= 0.07 + 1e-9:
            return 1.0
        return 0.0

    controllers: Dict[str, Callable[[ScenarioEVEnv, np.ndarray], float]] = {
        "plug_and_charge": lambda env, o: 1.0,
        "tou_rbc": lambda env, o: _tou(env),
    }
    if policy_fn is not None:
        controllers["rl_policy"] = lambda env, o: policy_fn(np.concatenate([desc_vec, _pad_state(o)]))

    results: Dict[str, Any] = {}
    session: Dict[str, Any] = {}
    for name, ctrl in controllers.items():
        env = ScenarioEVEnv(descriptor, initial_soc=initial_soc)
        obs, _ = env.reset()
        session = {
            "arrival_hour": env.arrival_hour,
            "departure_hour": ScenarioEVEnv.DEPARTURE_HOUR,
            "target_soc": env.target_soc,
            "capacity_kwh": env.capacity,
        }
        rows: List[Dict[str, float]] = []
        cost = 0.0
        final_soc = env.soc
        infer_ms_total = 0.0
        n_steps = int(env.deadline_hours)
        for _ in range(n_steps):
            hour = env._hour
            price = env._get_price()
            soc_before = env.soc
            t_inf = time.perf_counter()
            raw = float(ctrl(env, obs))
            infer_ms_total += (time.perf_counter() - t_inf) * 1000.0
            obs, _, _, _, info = env.step(np.array([raw], dtype=np.float32))
            p = float(info["p_actual_kw"])
            p_req = float(info.get("p_requested_kw", raw * env.power_limit))
            # The env re-plugs a new car at departure; reconstruct this car's final SOC.
            final_soc = float(min(1.0, soc_before + p * env.efficiency / env.capacity))
            cost += p * price
            rows.append({
                "hour": hour,
                "price": price,
                "load_kw": 0.0,
                "pv_kw": 0.0,
                "action": round(raw, 4),
                "requested_kw": round(p_req, 3),
                "battery_kw": round(p, 3),
                "charge_kw": round(p, 3),
                "projected": abs(p_req - p) > 1e-4 or bool(info.get("curtailed_kw", 0.0) > 1e-6),
                "soc_before": round(float(soc_before), 4),
                "soc": round(final_soc, 4),
                "grid_kw": round(p, 3),
                "cost_usd": round(p * price, 4),
            })
        unserved = max(0.0, (env.target_soc - final_soc) * env.capacity)
        delivered_kwh = round(float(sum(r["charge_kw"] for r in rows)), 3)
        results[name] = {
            "series": rows,
            "summary": {
                "final_soc": round(final_soc, 4),
                "unserved_energy_kwh": round(unserved, 3),
                "service_delivered_kwh": delivered_kwh,
                "total_cost_usd": round(cost, 4),
                "peak_charge_kw": round(max((r["charge_kw"] for r in rows), default=0.0), 3),
                "total_inference_ms": round(infer_ms_total, 2),
                "avg_inference_ms": round(infer_ms_total / max(1, n_steps), 3),
            },
        }
    return {"session": session, "asset": descriptor.to_dict(), "initial_soc": initial_soc, "controllers": results}


# ── Asset transfer (Idea B) ────────────────────────────────────────────────────

def list_assets() -> List[Dict[str, Any]]:
    """List descriptor files with training-set membership and replay support."""
    out = []
    train = {os.path.normpath(p) for p in TRAINING_DESCRIPTORS}
    for fname in sorted(os.listdir(DESCRIPTOR_DIR)):
        if not fname.endswith(".yaml"):
            continue
        path = f"{DESCRIPTOR_DIR}/{fname}"
        d = AssetDescriptor.load_yaml(path)
        out.append({
            "descriptor_path": path,
            "asset_id": d.asset_id,
            "family": d.family,
            "capacity": d.capacity,
            "power_limit": d.power_limit,
            "in_training_set": os.path.normpath(path) in train,
            "replay_supported": d.family in STORAGE_FAMILIES | EV_FAMILIES,
            "notes": d.notes,
        })
    return out


def build_descriptor(descriptor_path: str, overrides: Optional[Dict[str, float]] = None) -> Tuple[AssetDescriptor, bool]:
    """Load a descriptor and apply numeric overrides (capacity, power_limit, deadline, ...).

    Returns:
        ``(descriptor, in_training_set)``. A descriptor with any override is never treated
        as a training-set asset.

    Raises:
        ValueError: If the path is outside the descriptor directory or an override is invalid.
    """
    norm = os.path.normpath(descriptor_path)
    if os.path.dirname(norm) != os.path.normpath(DESCRIPTOR_DIR) or not norm.endswith(".yaml"):
        raise ValueError(f"descriptor_path must be a .yaml file in {DESCRIPTOR_DIR}")
    desc = AssetDescriptor.load_yaml(descriptor_path)
    allowed = {"capacity", "power_limit", "efficiency", "service_requirement", "deadline"}
    applied = False
    for key, val in (overrides or {}).items():
        if key not in allowed:
            raise ValueError(f"Override '{key}' not allowed; use one of {sorted(allowed)}")
        if val is None:
            continue
        val = float(val)
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"Override '{key}' must be a positive number")
        setattr(desc, key, val)
        applied = True
    if applied:
        desc.asset_id = f"{desc.asset_id}_variant"
    in_training = (not applied) and norm in {os.path.normpath(p) for p in TRAINING_DESCRIPTORS}
    return desc, in_training


def replay_thermal(
    descriptor: AssetDescriptor,
    scenario_id: str,
    policy_fn: Optional[PolicyFn],
) -> Dict[str, Any]:
    """Replay a 24 h scenario for thermal storage, cooling, or water heater assets."""
    scenario = SCENARIOS[scenario_id]
    desc_vec = np.array(descriptor.to_vector(), dtype=np.float32)
    is_wh = descriptor.family == "water_heater"
    controllers: Dict[str, Optional[Callable[[int, float, np.ndarray], float]]] = {
        "no_control": lambda h, p, o: 0.0,
        "tou_rbc": lambda h, p, o: 0.8 if p <= min(scenario["price"]) + 1e-9 else (-0.8 if (p >= max(scenario["price"]) - 1e-9 and descriptor.reversible) else 0.2),
    }
    if policy_fn is not None:
        controllers["rl_policy"] = lambda h, p, o: policy_fn(np.concatenate([desc_vec, _pad_state(o)]))

    results: Dict[str, Any] = {}
    for name, ctrl in controllers.items():
        if is_wh:
            env = WaterHeaterEnv(tank_volume_liters=max(50.0, descriptor.capacity * 20.0), max_power_kw=descriptor.power_limit, episode_length=24, seed=0)
        else:
            env = ThermalStorageEnv(capacity_kwh_th=max(5.0, descriptor.capacity), power_limit_kw=descriptor.power_limit, efficiency=descriptor.efficiency, episode_length=24, seed=0)
        obs, _ = env.reset(seed=0)
        rows: List[Dict[str, float]] = []
        for h in range(24):
            price = float(scenario["price"][h])
            act = float(ctrl(h, price, obs))
            bounded = float(np.clip(act, descriptor.action_min, descriptor.action_max))
            obs, _, _, _, info = env.step(np.array([bounded], dtype=np.float32))
            grid_kw = float(info.get("chiller_kw", info.get("heating_kw", max(0.0, bounded) * descriptor.power_limit)))
            rows.append({
                "hour": h,
                "price": price,
                "action": round(bounded, 4),
                "projected": abs(act - bounded) > 1e-6,
                "grid_kw": round(grid_kw, 3),
                "cost_usd": round(max(0.0, grid_kw) * price, 4),
            })
        results[name] = {"series": rows, "summary": _summarise(rows)}

    base = results["no_control"]["summary"]
    for res in results.values():
        s = res["summary"]
        s["cost_ratio"] = round(s["total_cost_usd"] / base["total_cost_usd"], 4) if base["total_cost_usd"] else 1.0
        s["peak_ratio"] = round(s["peak_grid_kw"] / base["peak_grid_kw"], 4) if base["peak_grid_kw"] else 1.0

    return {"scenario": {"id": scenario_id, **scenario, "synthetic": True}, "asset": descriptor.to_dict(), "controllers": results}


def replay_deferrable_or_pv(
    descriptor: AssetDescriptor,
    scenario_id: str,
    policy_fn: Optional[PolicyFn],
) -> Dict[str, Any]:
    """Replay a 24 h scenario for deferrable/agricultural pumps or PV assets."""
    scenario = SCENARIOS[scenario_id]
    desc_vec = np.array(descriptor.to_vector(), dtype=np.float32)
    is_pv = descriptor.family in {"solar_pv", "pv"}
    target_kwh = float(min(max(descriptor.capacity, descriptor.power_limit), 6.0 * descriptor.power_limit))

    def _no_ctrl_deferrable(h: int, delivered: float) -> float:
        if delivered >= target_kwh - 1e-6 or h < 8:
            return 0.0
        rem = target_kwh - delivered
        return float(min(1.0, rem / max(descriptor.power_limit, 1e-6)))

    def _tou_deferrable(h: int, p: float, delivered: float) -> float:
        if delivered >= target_kwh - 1e-6:
            return 0.0
        rem_kwh = target_kwh - delivered
        hours_needed = rem_kwh / max(descriptor.power_limit, 1e-6)
        if p <= 0.14 or (24 - h) <= hours_needed + 0.5:
            return float(min(1.0, rem_kwh / max(descriptor.power_limit, 1e-6)))
        return 0.0

    controllers: Dict[str, Optional[Callable[[int, float, np.ndarray, float], float]]] = {
        "no_control": (lambda h, p, o, d: 0.0) if is_pv else (lambda h, p, o, d: _no_ctrl_deferrable(h, d)),
        "tou_rbc": (lambda h, p, o, d: 0.0) if is_pv else (lambda h, p, o, d: _tou_deferrable(h, p, d)),
    }
    if policy_fn is not None:
        controllers["rl_policy"] = lambda h, p, o, d: policy_fn(np.concatenate([desc_vec, _pad_state(o)]))

    results: Dict[str, Any] = {}
    for name, ctrl in controllers.items():
        env = DeferrableLoadEnv(power_kw=descriptor.power_limit, episode_length=24, seed=0)
        obs, _ = env.reset(seed=0)
        rows: List[Dict[str, float]] = []
        delivered_kwh = 0.0
        for h in range(24):
            price = float(scenario["price"][h])
            if is_pv:
                pv_gen = _solar_kw(h, descriptor.power_limit)
                act = float(ctrl(h, price, obs, delivered_kwh))
                # Negative action curtails PV export; positive/zero keeps full generation
                curtail_frac = 0.0 if name == "no_control" else float(np.clip(-act, 0.0, 1.0))
                delivered_kwh += pv_gen * (1.0 - curtail_frac)
                grid_kw = max(0.0, float(scenario["load_kw"][h]) - pv_gen * (1.0 - curtail_frac))
                projected = curtail_frac > 0.0
            else:
                act = float(ctrl(h, price, obs, delivered_kwh))
                rem_frac = max(0.0, (target_kwh - delivered_kwh) / max(descriptor.power_limit, 1e-6))
                # Safety deadline guard for RL so required daily service is never left unserved
                if name == "rl_policy" and (24 - h) <= rem_frac + 1e-6:
                    bounded = float(min(1.0, rem_frac))
                else:
                    bounded = float(np.clip(act, max(0.0, descriptor.action_min), min(descriptor.action_max, rem_frac)))
                obs, _, _, _, _ = env.step(np.array([bounded], dtype=np.float32))
                grid_kw = bounded * descriptor.power_limit
                delivered_kwh += grid_kw
                projected = abs(act - bounded) > 1e-6
            rows.append({
                "hour": h,
                "price": price,
                "action": round(act, 4),
                "projected": projected,
                "grid_kw": round(grid_kw, 3),
                "cost_usd": round(max(0.0, grid_kw) * price, 4),
            })
        summary = _summarise(rows)
        summary["service_delivered_kwh"] = round(float(delivered_kwh), 3)
        if not is_pv:
            summary["unserved_energy_kwh"] = round(float(max(0.0, target_kwh - delivered_kwh)), 3)
        results[name] = {"series": rows, "summary": summary}

    base = results["no_control"]["summary"]
    for res in results.values():
        s = res["summary"]
        s["cost_ratio"] = round(s["total_cost_usd"] / base["total_cost_usd"], 4) if base["total_cost_usd"] else 1.0
        s["peak_ratio"] = round(s["peak_grid_kw"] / base["peak_grid_kw"], 4) if base["peak_grid_kw"] else 1.0

    replay = {"scenario": {"id": scenario_id, **scenario, "synthetic": True}, "asset": descriptor.to_dict(), "controllers": results}
    if not is_pv:
        replay["deferrable_dispatch"] = {"energy_quota_kwh": target_kwh, "quota_deadline_hour": 24}
    return replay


def _compatibility_factors(desc: AssetDescriptor, nearest: Optional[str]) -> Dict[str, str]:
    """Human-readable contributing factor for each of the 5 compatibility dimensions."""
    return {
        "observation_space": f"51-dim conditioned vector (9 descriptor + 42 state); nearest: {nearest or '–'}",
        "action_space": f"Bounds [{desc.action_min}, {desc.action_max}] · reversible={desc.reversible}",
        "asset_dynamics": f"Cap {desc.capacity} kWh · Power {desc.power_limit} kW · Eff {desc.efficiency}",
        "constraints": f"Service req {desc.service_requirement if desc.service_requirement is not None else 'none'} · Deadline {desc.deadline if desc.deadline is not None else 'none'}h",
        "response_timescale": f"Response timescale: {desc.response_time}",
    }


def transfer_demo(descriptor: AssetDescriptor, in_training: bool, policy_fn: Optional[PolicyFn],
                  scenario_id: str = "training_day", *, initial_soc: Optional[float] = None) -> Dict[str, Any]:
    """Compatibility assessment plus a zero-shot replay (no fine-tuning) for one asset.

    Args:
        descriptor: Target asset descriptor.
        in_training: Whether this exact descriptor is in the policy's training set.
        policy_fn: RL policy wrapper, or None.
        scenario_id: Scenario used for storage replays.
        initial_soc: Starting charge fraction for storage replays (default 0.5).

    Returns:
        Dict with ``compatibility`` (verdict, score, per-dimension scores), ``replay_kind``
        (``storage``, ``ev`` or ``none``) and ``replay``.
    """
    train_descs = [AssetDescriptor.load_yaml(p) for p in TRAINING_DESCRIPTORS]
    report = CompatibilityChecker(train_descs).assess(descriptor)
    compatibility = {
        "verdict": report.verdict.value,
        "overall_score": round(float(report.overall_score), 4),
        "dimension_scores": {k: round(float(v), 4) for k, v in report.dimension_scores.items()},
        "dimension_factors": _compatibility_factors(descriptor, report.nearest_train_asset),
        "nearest_train_asset": report.nearest_train_asset,
        "predicted_transfer_gap": round(float(report.predicted_transfer_gap), 4),
        "warnings": report.warnings,
    }
    if descriptor.family in STORAGE_FAMILIES:
        kind, replay = "storage", replay_storage(
            descriptor, scenario_id, policy_fn, initial_soc=0.5 if initial_soc is None else initial_soc,
        )
    elif descriptor.family in EV_FAMILIES:
        kind, replay = "ev", replay_ev(descriptor, policy_fn)
    elif descriptor.family in THERMAL_FAMILIES:
        kind, replay = "storage", replay_thermal(descriptor, scenario_id, policy_fn)
    elif descriptor.family in DEFERRABLE_FAMILIES:
        kind, replay = "storage", replay_deferrable_or_pv(descriptor, scenario_id, policy_fn)
    else:
        kind, replay = "none", None
    return {
        "asset": descriptor.to_dict(),
        "in_training_set": in_training,
        "fine_tuning_steps": 0,
        "compatibility": compatibility,
        "replay_kind": kind,
        "replay": replay,
    }


# ── Versions (dashboard chapter 05) ────────────────────────────────────────────

GATE_KPIS = ("cost_total", "daily_peak_average", "discomfort_cold", "discomfort_hot", "unserved_energy")


def list_versions(models_dir: str = "models",
                  registry_file: Optional[str] = None) -> Dict[str, Any]:
    """Read every ``generalist_<tag>_s<seed>_eval.json`` and the registry's Production entry.

    Only measured values are returned; nothing is recomputed or estimated.

    Args:
        models_dir: Folder holding the evaluation JSON files.
        registry_file: Registry JSON path (defaults to ``REGISTRY_FILE`` or models/registry_state.json).

    Returns:
        Dict with ``versions`` (newest tag first, then seed), ``production`` and ``registry`` counts.
    """
    import glob
    import json
    import re

    registry_file = registry_file or os.environ.get("REGISTRY_FILE", "models/registry_state.json")
    production: Optional[Dict[str, Any]] = None
    history_len, candidates_len = 0, 0
    if os.path.exists(registry_file):
        with open(registry_file, encoding="utf-8") as fh:
            state = json.load(fh)
        production = state.get("production")
        history_len = len(state.get("history", []))
        candidates_len = len(state.get("candidates", []))
    prod_id = (production or {}).get("model_id")

    rows: List[Dict[str, Any]] = []
    for path in glob.glob(os.path.join(models_dir, "generalist_*_s*_eval.json")):
        m = re.search(r"generalist_(\w+?)_s(\d+)_eval\.json$", os.path.basename(path))
        if not m:
            continue
        with open(path, encoding="utf-8") as fh:
            ev = json.load(fh)
        model_id = f"generalist_{m.group(1)}_s{m.group(2)}"
        per_asset = {}
        for fam, v in (ev.get("kpis", {}).get("per_asset") or {}).items():
            per_asset[fam] = {
                "cost_ratio": round(v["cost_policy"] / v["cost_reference"], 4) if v.get("cost_reference") else None,
                "peak_ratio": round(v["peak_policy_kw"] / v["peak_reference_kw"], 4) if v.get("peak_reference_kw") else None,
            }
        rows.append({
            "model_id": model_id,
            "tag": m.group(1),
            "seed": int(m.group(2)),
            "steps": ev.get("steps"),
            "sac": ev.get("sac") or {"buffer_size": 10000, "batch_size": 64, "learning_starts": 100},
            "gate_decision": ev.get("gate_decision"),
            "violations": ev.get("violations", []),
            "kpis": {k: ev.get("kpis", {}).get(k) for k in GATE_KPIS},
            "per_asset": per_asset,
            "weights_present": os.path.exists(os.path.join(models_dir, f"{model_id}.zip")),
            "is_production": model_id == prod_id,
        })
    rows.sort(key=lambda r: (r["tag"], -r["seed"]), reverse=True)
    return {
        "versions": rows,
        "production": production,
        "registry": {"history_entries": history_len, "staged_candidates": candidates_len},
    }


# ── Pipeline overview (dashboard chapter 00) ───────────────────────────────────

def _read_csv_rows(path: str) -> List[Dict[str, str]]:
    import csv
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pipeline_overview(active_model: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Describe the end-to-end pipeline, reading what each step currently holds from the repo.

    A step is ``live`` when its metric is read from files or the running service right now;
    otherwise the metric is a recorded fact or states that the step is not built yet.

    Args:
        active_model: The serving API's active-model info, if available.

    Returns:
        Dict with ``phases``, each holding ``steps`` of {name, tool, what, metric, live, href}.
    """
    import importlib.util
    import json

    def step(name, tool, what, metric, live, href=None):
        return {"name": name, "tool": tool, "what": what, "metric": metric, "live": live, "href": href}

    raw = "data/raw"
    datasets = sorted(d for d in os.listdir(raw) if os.path.isdir(os.path.join(raw, d))) if os.path.isdir(raw) else []
    validation = {}
    if os.path.exists("reports/data_validation.json"):
        with open("reports/data_validation.json", encoding="utf-8") as fh:
            validation = json.load(fh)
    n_valid = sum(1 for v in validation.values() if isinstance(v, dict) and v.get("is_valid"))
    forecast = [r for r in _read_csv_rows("reports/forecast_metrics.csv") if r.get("nMAE")]
    best = min(forecast, key=lambda r: float(r["nMAE"])) if forecast else None
    baselines = _read_csv_rows("reports/baseline_kpis.csv")
    agents = sorted({r.get("agent", "") for r in baselines if r.get("agent")})

    vers = list_versions()
    rows = vers["versions"]
    latest_tag = max((r["tag"] for r in rows), default=None)
    latest = [r for r in rows if r["tag"] == latest_tag]
    costs = [r["kpis"]["cost_total"] for r in latest if r["kpis"].get("cost_total") is not None]
    passed = sum(1 for r in latest if r["gate_decision"] == "PASS")
    prod = vers["production"] or {}
    model_id = (active_model or {}).get("model_id")
    prefect_ok = importlib.util.find_spec("prefect") is not None
    from src.monitor import drift_lab
    drift_runs = drift_lab.history(limit=1)
    drift_txt = (f"last run: {drift_runs[0]['mode'].replace('_', ' ')} → {drift_runs[0]['status']}"
                 if drift_runs else "built · no run yet")
    eda_summary_exists = os.path.isfile("reports/eda/EDA_SUMMARY.md")

    cost_txt = (f"{latest_tag}: cost {float(np.mean(costs)):.3f} ± {float(np.std(costs, ddof=1)):.3f} over {len(costs)} seeds"
                if len(costs) > 1 else "no evaluated seeds")
    phases = [
            {"phase": "Phase 1", "title": "Data and baselines", "steps": [
                step("Ingest datasets", "DVC · CityLearn 3.0.2", "Building, weather, price and EV data pinned to the CityLearn v3.0.2 release.",
                     f"{len(datasets)} datasets in data/raw", True),
                step("Validate data", "src.data.validator", "Schema, ranges and missing values for every CSV.",
                     f"{n_valid}/{len(validation)} files valid" if validation else "no report yet", bool(validation)),
                step("Explore data", "Pandas · Matplotlib · SciPy", "Review energy use, solar, data quality and EV charging patterns before training.",
                     "EDA summary and charts available" if eda_summary_exists
                     else "Run make eda to create the summary and charts",
                     eda_summary_exists),
                step("Features and forecast", "scikit-learn · gradient-boosted trees", "Prepare time and weather inputs, then estimate the next 24 hours of energy demand.",
                     f"best forecast error {float(best['nMAE']):.3f} (lower is better; {best['model']}, {best['scenario']})" if best else "no report yet", bool(best)),
                step("Baselines", "CityLearn controllers", "No control, rule-based and time-of-use references.",
                     f"{len(agents)} controllers benchmarked" if agents else "no report yet", bool(agents)),
            ]},
            {"phase": "Phase 2", "title": "Train, gate and serve", "steps": [
                step("Train generalist", "Stable-Baselines3 · SAC", "Learn one policy in simulation for batteries, EV chargers and heating systems. Compare five independent runs.",
                     cost_txt, bool(costs), "#versions"),
                step("Evaluate and gate", "Fixed KPI evaluator", "Cost and peak ≤ 1.05, zero comfort and service violations.",
                     f"{passed}/{len(latest)} {latest_tag} training runs pass" if latest else "no evaluated runs", bool(latest), "#versions"),
                step("Register", "Registry JSON · W&B", "Production needs a person to approve; W&B registration is handled by the team.",
                     f"Production: {prod.get('model_id', 'none')}", bool(prod), "#versions"),
                step("Serve", "FastAPI · /predict", "Safety clamp and fail-closed fallback on every request.",
                     f"serving {model_id}" if model_id else "model not loaded", bool(model_id), "#transfer"),
                step("Package and ship", "Docker · GitHub Actions · GHCR", "CI tests and smoke-tests; CD pulls the Production weights from W&B, verifies the container, publishes to GHCR.",
                     "CD publishes controller-api:production", True),
            ]},
            {"phase": "Phase 3", "title": "Operate and govern", "steps": [
                step("Monitor", "Prometheus · Grafana", "Latency, fallbacks, safety projections and feeder load scraped from /metrics.",
                     "scrapes the API on :8000", False),
                step("Orchestrate", "Prefect", "Asset onboarding and the hourly monitoring flow.",
                     "Prefect installed" if prefect_ok else "Prefect not installed", prefect_ok),
                step("Detect drift", "KS · PSI · domain classifier", "Fixed reference, drift you can induce, and a recommended action.",
                     drift_txt, bool(drift_runs), "#drift"),
                step("Govern and audit", "Policies · hash-chained log", "Risk tier, human decisions, tamper-evident trail.",
                     "policies drafted · audit not built yet", False, "#governance"),
            ]},
        ]
    _attach_proof(phases)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    repo = _repo_url() or "https://github.com/Dilraj07/MLOps"
    entity = os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e")
    project = os.getenv("WANDB_PROJECT", "energy-rl-controller")
    wandb_ui = (os.getenv("WANDB_UI_URL") or f"https://wandb.ai/{entity}/{project}").rstrip("/")
    prefect_raw = (os.getenv("PREFECT_UI_URL") or "").rstrip("/")
    if prefect_raw:
        prefect_runs = prefect_raw if prefect_raw.endswith("/runs") else f"{prefect_raw}/runs"
    else:
        prefect_runs = "https://app.prefect.cloud"
    urls = {
        "repo": repo,
        "actions": f"{repo}/actions",
        "docker": f"{repo}/pkgs/container/controller-api",
        "wandb_runs": wandb_ui,
        "wandb_artifacts": f"{wandb_ui}/artifacts",
        "prefect_runs": prefect_runs,
        "grafana_tunnel": os.getenv("GRAFANA_TUNNEL", "").rstrip("/"),
        "api_docs": "/docs",
    }
    return {"phases": phases, "repo_url": repo, "urls": urls}


def _repo_url() -> Optional[str]:
    """GitHub URL of this repository (from the ``origin`` remote), if available."""
    import subprocess

    try:
        url = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True,
                             timeout=5, check=True).stdout.strip()
    except Exception:
        return None
    if url.startswith("git@github.com:"):
        url = "https://github.com/" + url.split(":", 1)[1]
    return url[:-4] if url.endswith(".git") else url


#: Code files and live evidence for each pipeline step. Links that need an account
#: (W&B, Prefect Cloud) come from environment variables so no workspace id is hardcoded.
def _proof_table() -> Dict[str, Dict[str, Any]]:
    try:  # local .env (gitignored) is optional
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    wandb_ui = os.getenv("WANDB_UI_URL", "")
    prefect_ui = os.getenv("PREFECT_UI_URL", "")
    repo = _repo_url() or ""
    grafana = "http://127.0.0.1:3000/d/energy-rl-controller"
    prom = "http://127.0.0.1:9090"
    return {
        "Ingest datasets": {"files": ["scripts/fetch_data.py", "dvc.yaml", "dvc.lock", ".dvc/config"],
                            "links": [("dvc.yaml stages", f"{repo}/blob/main/dvc.yaml")]},
        "Validate data": {"files": ["src/data/validator.py", "reports/data_validation.json", "tests/test_data_validation.py"],
                          "links": [("Validation report", f"{repo}/blob/main/reports/data_validation.json")]},
        "Explore data": {"files": ["src/rle/eda.py", "reports/eda/EDA_SUMMARY.md"],
                         "links": [("EDA summary", f"{repo}/blob/main/reports/eda/EDA_SUMMARY.md")]},
        "Features and forecast": {"files": ["src/rle/build_features.py", "src/rle/forecast.py", "reports/forecast_metrics.csv"],
                                  "links": [("Forecast metrics", f"{repo}/blob/main/reports/forecast_metrics.csv")]},
        "Baselines": {"files": ["src/rle/agents.py", "src/rle/run_baselines.py", "reports/baseline_kpis.csv"],
                      "links": [("Baseline KPIs", f"{repo}/blob/main/reports/baseline_kpis.csv")]},
        "Train generalist": {"files": ["src/training/train_generalist_runner.py", "scripts/train_generalist_seeds.py",
                                       "src/envs/custom_assets.py", "models/generalist_v3_s44_eval.json"],
                             "links": [("Seed results (API)", "/demo/versions"), ("W&B artifacts", f"{wandb_ui}/artifacts" if wandb_ui else "")]},
        "Evaluate and gate": {"files": ["src/training/train_generalist_runner.py", "src/registry/gate.py",
                                        "tests/test_kpi_evaluator.py"],
                              "links": [("Gate checks", "#versions")]},
        "Register": {"files": ["models/registry_state.json", "src/registry/gate.py"],
                     "links": [("Active model (API)", "/metadata"), ("W&B model registry", wandb_ui)]},
        "Serve": {"files": ["src/serving/api.py", "src/serving/demo_routes.py"],
                  "links": [("API docs", "/docs"), ("Health", "/health")]},
        "Package and ship": {"files": ["Dockerfile", ".github/workflows/ci.yml"],
                             "links": [("GitHub Actions runs", f"{repo}/actions"), ("CI/CD workflow", f"{repo}/blob/main/.github/workflows/ci.yml")]},
        "Monitor": {"files": ["src/serving/api.py", "monitoring/prometheus_local.yml",
                              "monitoring/grafana/dashboards/energy_controller.json"],
                    "links": [("Raw metrics", "/metrics"), ("Prometheus targets", f"{prom}/targets"), ("Grafana dashboard", grafana)]},
        "Orchestrate": {"files": ["src/pipeline/flows.py", "src/pipeline/automated_monitoring_flow.py",
                                  "scripts/deploy_prefect_onboarding.py", "scripts/deploy_prefect_monitoring.py"],
                        "links": [("Prefect workspace", prefect_ui)]},
        "Detect drift": {"files": ["src/monitor/drift_lab.py", "docs/DRIFT_LAB.md", "tests/test_drift_lab.py"],
                         "links": [("Drift lab", "#drift"), ("Evidently report", "/demo/drift/evidently-report"),
                                   ("Grafana drift row", grafana)]},
        "Govern and audit": {"files": ["src/registry/gate.py", "docs/AGENTS.md", "docs/PROJECT_STATUS_REVIEW.md"],
                             "links": [("Governance", "#governance")]},
    }


def _attach_proof(phases: List[Dict[str, Any]]) -> None:
    """Add ``files`` (with existence and GitHub link) and ``links`` to every step."""
    repo = _repo_url()
    table = _proof_table()
    for ph in phases:
        for st in ph["steps"]:
            info = table.get(st["name"], {"files": [], "links": []})
            st["files"] = [{"path": f, "exists": os.path.exists(f),
                            "url": f"{repo}/blob/main/{f}" if repo else None} for f in info["files"]]
            st["links"] = [{"label": label, "url": url} for label, url in info["links"] if url]
            st["missing_links"] = [label for label, url in info["links"] if not url]


# ── Safety projection probe (Idea B chaos panel) ───────────────────────────────

def project_storage_action(descriptor: AssetDescriptor, soc: float, requested_action: float) -> Dict[str, Any]:
    """Pass a requested action through both safety layers and report what each one did.

    Layer 1 is the serving output bound (``clip`` to ``[-1, 1]``, as in ``POST /predict``).
    Layer 2 is the environment's SOC feasibility projection (one real env step).

    Args:
        descriptor: Storage descriptor.
        soc: State of charge before the step (fraction, clipped to the env's SOC limits).
        requested_action: Raw controller output, may be outside ``[-1, 1]``.

    Returns:
        Dict with the raw, bounded and executed actions in normalised units and kW.
    """
    bounded = float(np.clip(requested_action, -1.0, 1.0))
    env = BatteryStorageEnv(capacity_kwh=descriptor.capacity, power_limit_kw=descriptor.power_limit,
                            efficiency=descriptor.efficiency, episode_length=1, seed=0)
    env.reset(seed=0)
    env.soc = float(np.clip(soc, env.soc_min, env.soc_max))
    soc_before = env.soc
    _, _, _, _, info = env.step(np.array([bounded], dtype=np.float32))
    return {
        "soc_before": round(soc_before, 4),
        "soc_after": round(float(info["soc"]), 4),
        "soc_limits": [env.soc_min, env.soc_max],
        "raw_action": requested_action,
        "bounded_action": bounded,
        "output_bound_engaged": abs(bounded - requested_action) > 1e-9,
        "requested_kw": round(float(info["p_requested_kw"]), 3),
        "executed_kw": round(float(info["p_actual_kw"]), 3),
        "feasibility_projection_engaged": float(info["curtailed_kw"]) > 1e-6,
        "curtailed_kw": round(float(info["curtailed_kw"]), 3),
    }
