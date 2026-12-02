"""
Custom Gymnasium environments for asset families NOT natively in CityLearn.
Enables testing transfer to truly unseen assets.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class WaterHeaterEnv(gym.Env):
    """Simplified water heater (thermostatic asset). Maintain temp in comfort band.

    Hourly energy balance of a fully mixed tank, in kJ per 1-hour step:
        q_in     = P_heat [kW] * 3600 s
        q_loss   = UA [W/K] * (T_water - T_ambient) [K] * 3600 s / 1000
        q_demand = draw [L/h] * c_p [kJ/(kg K)] * (T_water - 15 C mains)
        dT       = (q_in - q_loss - q_demand) / (m [kg] * c_p)

    Args:
        heat_loss_w_per_k: Standby loss coefficient UA in W/K. The default of 2.0 W/K is
            about 2 kWh/day at a 40 K temperature difference, typical for a 200 L tank.
    """
    metadata = {"render_modes": []}

    def __init__(self, tank_volume_liters=200.0, max_power_kw=4.5,
                 target_temp_low=55.0, target_temp_high=65.0,
                 ambient_temp=20.0, episode_length=720, seed=None,
                 heat_loss_w_per_k=2.0):
        super().__init__()
        self.tank_volume = tank_volume_liters
        self.max_power = max_power_kw
        self.target_low = target_temp_low
        self.target_high = target_temp_high
        self.ambient_temp = ambient_temp
        self.episode_length = episode_length
        self.specific_heat = 4.186
        self.tank_mass = tank_volume_liters
        self.heat_loss_coeff = float(heat_loss_w_per_k)  # UA in W/K

        self.observation_space = spaces.Box(
            low=np.array([0, -10, -1, -1, 0, 0], dtype=np.float32),
            high=np.array([100, 50, 1, 1, 10, 1], dtype=np.float32),
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
        )
        self._rng = np.random.RandomState(seed)
        self._step_count = 0
        self.water_temp = 60.0
        self._hour = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        self.water_temp = self._rng.uniform(55.0, 65.0)
        self._step_count = 0
        self._hour = self._rng.randint(0, 24)
        return self._get_obs(), {}

    def step(self, action):
        action_val = float(np.clip(action[0], -1.0, 1.0))
        heating_power = max(0.0, action_val) * self.max_power
        demand = self._get_demand()
        q_in = heating_power * 3600
        # W/K * K * 3600 s / 1000 = kJ per hour (previously missing the /1000, i.e. ~20 kW of loss).
        q_loss = self.heat_loss_coeff * (self.water_temp - self.ambient_temp) * 3600 / 1000.0
        q_demand = demand * self.specific_heat * (self.water_temp - 15.0)
        dt = (q_in - q_loss - q_demand) / (self.tank_mass * self.specific_heat)
        self.water_temp = np.clip(self.water_temp + dt, 10.0, 95.0)

        price = self._get_price()
        energy_cost = heating_power * price
        comfort_penalty = 0.0
        if self.water_temp < self.target_low:
            comfort_penalty = (self.target_low - self.water_temp) * 2.0
        elif self.water_temp > self.target_high:
            comfort_penalty = (self.water_temp - self.target_high) * 1.0

        reward = -(energy_cost + comfort_penalty + heating_power * 0.1)
        self._step_count += 1
        self._hour = (self._hour + 1) % 24
        terminated = self._step_count >= self.episode_length
        # Diagnostics only: reported so evaluators can measure energy use and comfort.
        info = {
            "heating_kw": float(heating_power),
            "water_temp_c": float(self.water_temp),
            "price": float(price),
        }
        return self._get_obs(), float(reward), terminated, False, info

    def _get_obs(self):
        return np.array([self.water_temp, self.ambient_temp,
                         np.sin(2 * np.pi * self._hour / 24),
                         np.cos(2 * np.pi * self._hour / 24),
                         self._get_demand(), self._get_price()], dtype=np.float32)

    def _get_demand(self):
        morning = np.exp(-((self._hour - 7) ** 2) / 4.0) * 5.0
        evening = np.exp(-((self._hour - 19) ** 2) / 4.0) * 4.0
        return max(0.0, 0.5 + morning + evening + self._rng.normal(0, 0.3))

    def _get_price(self):
        if 6 <= self._hour <= 9 or 17 <= self._hour <= 21:
            return 0.25 + self._rng.normal(0, 0.02)
        elif 10 <= self._hour <= 16:
            return 0.15 + self._rng.normal(0, 0.01)
        return 0.08 + self._rng.normal(0, 0.01)


class DeferrableLoadEnv(gym.Env):
    """Deferrable load (washing machine/dishwasher). Must complete cycles before deadline."""
    metadata = {"render_modes": []}

    def __init__(self, cycle_duration_hours=2, power_kw=2.0, max_deadline_hours=12,
                 n_tasks_per_episode=5, episode_length=720, seed=None):
        super().__init__()
        self.cycle_duration = cycle_duration_hours
        self.power_kw = power_kw
        self.max_deadline = max_deadline_hours
        self.n_tasks = n_tasks_per_episode
        self.episode_length = episode_length

        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, -1, -1, 0], dtype=np.float32),
            high=np.array([1, max_deadline_hours, 1, 1, 1, n_tasks_per_episode], dtype=np.float32),
        )
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
        )
        self._rng = np.random.RandomState(seed)
        self._step_count = 0
        self._hour = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        self._step_count = 0
        self._hour = self._rng.randint(0, 24)
        self._tasks_remaining = self.n_tasks
        self._current_progress = 0.0
        self._current_deadline = float(self._rng.randint(4, self.max_deadline + 1))
        self._missed_deadlines = 0
        return self._get_obs(), {}

    def step(self, action):
        run_fraction = float(np.clip(action[0], 0.0, 1.0))
        self._current_progress += run_fraction / self.cycle_duration
        self._current_deadline -= 1.0
        price = self._get_price()
        energy_cost = run_fraction * self.power_kw * price

        task_complete_bonus = 0.0
        if self._current_progress >= 1.0:
            task_complete_bonus = 2.0
            self._tasks_remaining -= 1
            self._current_progress = 0.0
            self._current_deadline = float(self._rng.randint(4, self.max_deadline + 1))

        deadline_penalty = 0.0
        if self._current_deadline <= 0 and self._current_progress < 1.0:
            deadline_penalty = 5.0
            self._missed_deadlines += 1
            self._current_progress = 0.0
            self._current_deadline = float(self._rng.randint(4, self.max_deadline + 1))

        reward = -(energy_cost + deadline_penalty) + task_complete_bonus
        self._step_count += 1
        self._hour = (self._hour + 1) % 24
        terminated = self._step_count >= self.episode_length or self._tasks_remaining <= 0
        return self._get_obs(), float(reward), terminated, False, {"missed_deadlines": self._missed_deadlines}

    def _get_obs(self):
        return np.array([self._current_progress, self._current_deadline, self._get_price(),
                         np.sin(2 * np.pi * self._hour / 24),
                         np.cos(2 * np.pi * self._hour / 24),
                         float(self._tasks_remaining)], dtype=np.float32)

    def _get_price(self):
        if 6 <= self._hour <= 9 or 17 <= self._hour <= 21:
            return 0.25
        elif 10 <= self._hour <= 16:
            return 0.15
        return 0.08


class BatteryStorageEnv(gym.Env):
    """
    Stationary electrical battery storage (BESS).
    Models state-of-charge dynamics, round-trip efficiency, degradation, and time-of-use arbitrage.

    Reward per 1-hour step (all in $):
        grid_kw = building_load_kw + p_battery_kw
        energy  = (max(0, grid_kw) - building_load_kw) * price   # extra import vs idle; exports earn nothing
        peak    = lambda_peak * max(0, grid_kw - peak_threshold_kw)
        reward  = -(energy + peak + 0.005 * |p_battery_kw|)

    Args:
        peak_threshold_kw: Grid import above this level is penalised. Default 4.0 kW is the
            uncontrolled peak of the building load profile.
        lambda_peak: Penalty in $ per kW of import above the threshold, per hour.
    """
    metadata = {"render_modes": []}

    def __init__(self, capacity_kwh: float = 13.5, power_limit_kw: float = 5.0,
                 efficiency: float = 0.95, soc_min: float = 0.10, soc_max: float = 0.95,
                 episode_length: int = 720, seed: int = None,
                 peak_threshold_kw: float = 4.0, lambda_peak: float = 1.0):
        super().__init__()
        self.capacity = float(capacity_kwh)
        self.power_limit = float(power_limit_kw)
        self.efficiency = float(efficiency)
        self.soc_min = float(soc_min)
        self.soc_max = float(soc_max)
        self.episode_length = episode_length
        self.peak_threshold_kw = float(peak_threshold_kw)
        self.lambda_peak = float(lambda_peak)

        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -10.0, -1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 50.0, 1.0, 1.0, 1.0], dtype=np.float32),
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
        )
        self._rng = np.random.RandomState(seed)
        self._step_count = 0
        self.soc = 0.50
        self._hour = 0
        self.cumulative_degradation = 0.0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        self._step_count = 0
        self.soc = float(self._rng.uniform(0.40, 0.60))
        self._hour = int(self._rng.randint(0, 24))
        self.cumulative_degradation = 0.0
        return self._get_obs(), {}

    def step(self, action):
        action_val = float(np.clip(action[0], -1.0, 1.0))
        p_req = action_val * self.power_limit

        # Physical safety projection
        dt = 1.0  # 1 hour
        eta = np.sqrt(self.efficiency)
        if p_req >= 0:
            max_p_charge = max(0.0, (self.soc_max - self.soc) * self.capacity / (dt * eta))
            p_actual = min(p_req, max_p_charge)
            delta_e = p_actual * dt * eta
        else:
            max_p_discharge = max(0.0, (self.soc - self.soc_min) * self.capacity / (dt / eta))
            p_actual = max(p_req, -max_p_discharge)
            delta_e = p_actual * dt / eta

        eff_cap = max(1e-3, self.capacity)
        self.soc = float(np.clip(self.soc + delta_e / eff_cap, self.soc_min, self.soc_max))
        price = self._get_price()
        load = self._get_load()
        net_load = load + p_actual

        # Extra grid cost vs idling (no export credit), peak penalty, and cycling wear
        energy_cost = (max(0.0, net_load) - load) * price
        peak_excess = max(0.0, net_load - self.peak_threshold_kw)
        cycle_wear = 0.005 * abs(p_actual)
        self.cumulative_degradation += cycle_wear * 0.0001
        reward = -(energy_cost + self.lambda_peak * peak_excess + cycle_wear)

        self._step_count += 1
        self._hour = (self._hour + 1) % 24
        terminated = self._step_count >= self.episode_length
        info = {
            "p_actual_kw": p_actual,
            "p_requested_kw": p_req,
            "soc": self.soc,
            "net_load_kw": net_load,
            "grid_kw": net_load,
            "peak_excess_kw": peak_excess,
            "curtailed_kw": abs(p_req - p_actual),
        }
        return self._get_obs(), float(reward), terminated, False, info

    def _get_obs(self):
        return np.array([
            self.soc,
            self._get_price(),
            self._get_load(),
            np.sin(2 * np.pi * self._hour / 24),
            np.cos(2 * np.pi * self._hour / 24),
            1.0 - self.cumulative_degradation,
        ], dtype=np.float32)

    def _get_price(self):
        if 6 <= self._hour <= 9 or 17 <= self._hour <= 21:
            return 0.28
        elif 10 <= self._hour <= 16:
            return 0.14
        return 0.07

    def _get_load(self):
        base = 2.5 + np.sin(np.pi * self._hour / 12) * 1.5
        return float(max(0.2, base + self._rng.normal(0, 0.2)))


class EVChargingEnv(gym.Env):
    """
    Electric Vehicle Smart Charging (EVSE).
    Models session connection windows, departure deadlines, target SOC, and unserved energy.
    """
    metadata = {"render_modes": []}

    def __init__(self, battery_capacity_kwh: float = 60.0, power_limit_kw: float = 7.4,
                 efficiency: float = 0.92, target_soc: float = 0.85,
                 deadline_hours: float = 8.0, episode_length: int = 720, seed: int = None):
        super().__init__()
        self.capacity = float(battery_capacity_kwh)
        self.power_limit = float(power_limit_kw)
        self.efficiency = float(efficiency)
        self.target_soc = float(target_soc)
        self.deadline_hours = float(deadline_hours)
        self.episode_length = episode_length

        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 48.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        )
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
        )
        self._rng = np.random.RandomState(seed)
        self._step_count = 0
        self.soc = 0.30
        self.hours_remaining = self.deadline_hours
        self._hour = 0
        self.unserved_energy_kwh = 0.0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        self._step_count = 0
        self.soc = float(self._rng.uniform(0.20, 0.40))
        self.hours_remaining = float(self.deadline_hours)
        self._hour = int(self._rng.randint(0, 24))
        self.unserved_energy_kwh = 0.0
        return self._get_obs(), {}

    def step(self, action):
        charge_fraction = float(np.clip(action[0], 0.0, 1.0))
        p_req = charge_fraction * self.power_limit

        # Cannot charge beyond 1.0 SOC
        max_p = max(0.0, (1.0 - self.soc) * self.capacity / (1.0 * self.efficiency))
        p_actual = min(p_req, max_p)
        delta_e = p_actual * 1.0 * self.efficiency
        self.soc = float(np.clip(self.soc + delta_e / self.capacity, 0.0, 1.0))

        price = self._get_price()
        energy_cost = p_actual * price

        self.hours_remaining -= 1.0
        departure_bonus = 0.0
        unserved_penalty = 0.0

        if self.hours_remaining <= 0:
            if self.soc >= self.target_soc:
                departure_bonus = 5.0
            else:
                deficit_kwh = (self.target_soc - self.soc) * self.capacity
                self.unserved_energy_kwh += deficit_kwh
                unserved_penalty = deficit_kwh * 2.0  # Strict comfort penalty

            # Next EV arrives
            self.soc = float(self._rng.uniform(0.20, 0.40))
            self.hours_remaining = float(self.deadline_hours)

        reward = -(energy_cost + unserved_penalty) + departure_bonus
        self._step_count += 1
        self._hour = (self._hour + 1) % 24
        terminated = self._step_count >= self.episode_length
        info = {
            "p_actual_kw": p_actual,
            "soc": self.soc,
            "unserved_energy_kwh": self.unserved_energy_kwh,
        }
        return self._get_obs(), float(reward), terminated, False, info

    def _get_obs(self):
        return np.array([
            self.soc,
            self.hours_remaining,
            self.target_soc,
            self._get_price(),
            np.sin(2 * np.pi * self._hour / 24),
            np.cos(2 * np.pi * self._hour / 24),
        ], dtype=np.float32)

    def _get_price(self):
        if 6 <= self._hour <= 9 or 17 <= self._hour <= 21:
            return 0.28
        elif 10 <= self._hour <= 16:
            return 0.14
        return 0.07


class ThermalStorageEnv(gym.Env):
    """
    Thermal Storage Environment (PCM / Chilled Water Storage).
    Decouples chillers/heat-pumps from peak building thermal demand.

    A chiller (COP 3.2) must meet the building's cooling demand D every hour. Discharging
    the storage covers part of D; charging it adds chiller load:
        from_storage = min(max(0, -p_storage), D)
        chiller_kw   = (D - from_storage + max(0, p_storage)) / COP
        reward       = -chiller_kw * price
    Discharge beyond D is wasted but still drains the storage.
    """
    metadata = {"render_modes": []}

    def __init__(self, capacity_kwh_th: float = 25.0, power_limit_kw: float = 6.0,
                 efficiency: float = 0.90, standby_loss: float = 0.015,
                 episode_length: int = 720, seed: int = None):
        super().__init__()
        self.capacity = float(capacity_kwh_th)
        self.power_limit = float(power_limit_kw)
        self.efficiency = float(efficiency)
        self.standby_loss = float(standby_loss)
        self.episode_length = episode_length

        self.observation_space = spaces.Box(
            low=np.array([0.0, -10.0, 0.0, 0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 45.0, 25.0, 1.0, 1.0, 1.0], dtype=np.float32),
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
        )
        self._rng = np.random.RandomState(seed)
        self._step_count = 0
        self.soc = 0.50
        self._hour = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        self._step_count = 0
        self.soc = float(self._rng.uniform(0.40, 0.60))
        self._hour = int(self._rng.randint(0, 24))
        return self._get_obs(), {}

    def step(self, action):
        action_val = float(np.clip(action[0], -1.0, 1.0))
        p_req = action_val * self.power_limit

        # Apply standby decay
        self.soc = max(0.0, self.soc * (1.0 - self.standby_loss))

        if p_req >= 0:
            max_chg = (1.0 - self.soc) * self.capacity / self.efficiency
            p_actual = min(p_req, max_chg)
            self.soc = min(1.0, self.soc + (p_actual * self.efficiency) / self.capacity)
        else:
            max_dis = self.soc * self.capacity * self.efficiency
            p_actual = max(p_req, -max_dis)
            self.soc = max(0.0, self.soc + (p_actual / self.efficiency) / self.capacity)

        cooling_demand = self._get_cooling_demand()
        price = self._get_price()
        from_storage = min(max(0.0, -p_actual), cooling_demand)
        chiller_th_kw = cooling_demand - from_storage + max(0.0, p_actual)
        chiller_p_elec = chiller_th_kw / 3.2  # COP = 3.2
        energy_cost = chiller_p_elec * price

        reward = -energy_cost
        self._step_count += 1
        self._hour = (self._hour + 1) % 24
        terminated = self._step_count >= self.episode_length
        info = {"soc": self.soc, "chiller_kw": chiller_p_elec, "thermal_p_kw": p_actual,
                "cooling_demand_kw_th": cooling_demand}
        return self._get_obs(), float(reward), terminated, False, info

    def _get_obs(self):
        return np.array([
            self.soc,
            self._get_ambient_temp(),
            self._get_cooling_demand(),
            self._get_price(),
            np.sin(2 * np.pi * self._hour / 24),
            np.cos(2 * np.pi * self._hour / 24),
        ], dtype=np.float32)

    def _get_ambient_temp(self):
        return float(22.0 + 8.0 * np.sin(np.pi * (self._hour - 8) / 12))

    def _get_cooling_demand(self):
        t_amb = self._get_ambient_temp()
        return float(max(0.0, (t_amb - 22.0) * 1.8 + self._rng.normal(0, 0.3)))

    def _get_price(self):
        if 13 <= self._hour <= 19:
            return 0.30
        elif 9 <= self._hour <= 12 or 20 <= self._hour <= 22:
            return 0.16
        return 0.08


class FleetVPPEnv(gym.Env):
    """
    Virtual Power Plant (VPP) Aggregator Environment.
    Coordinates heterogeneous asset families (Battery, EV, Heat Pump / Water Heater, Pump)
    under a shared substation demand cap (e.g. 45 kW) with coordinated safety projection.
    """
    metadata = {"render_modes": []}

    def __init__(self, sub_envs: list, max_substation_kw: float = 45.0,
                 episode_length: int = 720, seed: int = None):
        super().__init__()
        self.sub_envs = sub_envs
        self.num_assets = len(sub_envs)
        self.max_substation_kw = float(max_substation_kw)
        self.episode_length = episode_length

        self.action_space = spaces.Box(
            low=np.array([-1.0] * self.num_assets, dtype=np.float32),
            high=np.array([1.0] * self.num_assets, dtype=np.float32),
        )

        total_obs_dim = sum(e.observation_space.shape[0] for e in self.sub_envs) + 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(total_obs_dim,), dtype=np.float32
        )
        self._step_count = 0
        self.seed_val = seed

    def _composite_price(self) -> float:
        for env in self.sub_envs:
            if hasattr(env, "_get_price"):
                try:
                    return float(env._get_price())
                except Exception:
                    pass
        return 0.15

    def reset(self, seed=None, options=None):
        self._step_count = 0
        eff_seed = self.seed_val if seed is None else seed
        obs_list = []
        for i, env in enumerate(self.sub_envs):
            s = (eff_seed + i) if eff_seed is not None else None
            o, _ = env.reset(seed=s)
            obs_list.append(o)
        composite = np.concatenate(obs_list + [np.array([0.0, self._composite_price()], dtype=np.float32)])
        return composite, {}

    def step(self, action):
        total_requested_kw = 0.0
        env_actions = []

        for i, env in enumerate(self.sub_envs):
            a = float(action[i])
            power_lim = getattr(env, "power_limit", getattr(env, "max_power", 5.0))
            p_req = max(0.0, a) * power_lim
            total_requested_kw += p_req
            env_actions.append(a)

        curtailment_ratio = 1.0
        if total_requested_kw > self.max_substation_kw and total_requested_kw > 0:
            curtailment_ratio = self.max_substation_kw / total_requested_kw

        obs_list = []
        total_reward = 0.0
        all_info = {}
        actual_total_kw = 0.0

        for i, env in enumerate(self.sub_envs):
            # Only curtail positive (load/charging) actions; discharging relieves the feeder
            act_val = env_actions[i] * curtailment_ratio if env_actions[i] > 0 else env_actions[i]
            adjusted_action = np.array([act_val], dtype=np.float32)
            o, r, term, trunc, inf = env.step(adjusted_action)
            obs_list.append(o)
            total_reward += r
            p_act = float(
                inf.get(
                    "p_actual_kw",
                    inf.get("heating_kw", inf.get("chiller_kw", inf.get("heating_power", 0.0))),
                )
            )
            actual_total_kw += p_act
            all_info[f"asset_{i}"] = inf

        self._step_count += 1
        terminated = self._step_count >= self.episode_length
        composite_obs = np.concatenate(obs_list + [np.array([actual_total_kw, self._composite_price()], dtype=np.float32)])
        all_info["total_fleet_kw"] = actual_total_kw
        all_info["substation_headroom_kw"] = max(0.0, self.max_substation_kw - actual_total_kw)
        all_info["grid_curtailment_active"] = curtailment_ratio < 1.0

        return composite_obs, float(total_reward), terminated, False, all_info


