"""
Custom Gymnasium environments for asset families NOT natively in CityLearn.
Enables testing transfer to truly unseen assets.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class WaterHeaterEnv(gym.Env):
    """Simplified water heater (thermostatic asset). Maintain temp in comfort band."""
    metadata = {"render_modes": []}

    def __init__(self, tank_volume_liters=200.0, max_power_kw=4.5,
                 target_temp_low=55.0, target_temp_high=65.0,
                 ambient_temp=20.0, episode_length=720, seed=None):
        super().__init__()
        self.tank_volume = tank_volume_liters
        self.max_power = max_power_kw
        self.target_low = target_temp_low
        self.target_high = target_temp_high
        self.ambient_temp = ambient_temp
        self.episode_length = episode_length
        self.specific_heat = 4.186
        self.tank_mass = tank_volume_liters
        self.heat_loss_coeff = 0.5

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
        q_loss = self.heat_loss_coeff * (self.water_temp - self.ambient_temp) * 3600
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
        return self._get_obs(), float(reward), terminated, False, {}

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

