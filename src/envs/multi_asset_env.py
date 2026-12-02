"""
Multi-asset training environment that cycles through different
asset-conditioned environments, enabling multi-task RL.
"""
from typing import Callable, List, Tuple

import gymnasium as gym
import numpy as np

from src.assets.schema import AssetDescriptor
from src.envs.asset_conditioned_wrapper import AssetConditionedWrapper


class MultiAssetEnv(gym.Env):
    """Cycles through (env, descriptor) pairs on each reset()."""

    def __init__(self, env_descriptor_pairs: List[Tuple[Callable, AssetDescriptor]],
                 sampling: str = "round_robin", seed: int = None):
        super().__init__()
        self.env_factories = env_descriptor_pairs
        self.sampling = sampling
        self._rng = np.random.RandomState(seed)
        self._current_idx = 0
        self._current_env = None
        self.n_envs = len(env_descriptor_pairs)

        # Inspect all child environments so observation_space and action_space cover every asset
        obs_lows, obs_highs, act_lows, act_highs = [], [], [], []
        for env_fn, desc in env_descriptor_pairs:
            probe = AssetConditionedWrapper(env_fn(), desc)
            obs_lows.append(probe.observation_space.low.flatten())
            obs_highs.append(probe.observation_space.high.flatten())
            act_lows.append(probe.action_space.low.flatten())
            act_highs.append(probe.action_space.high.flatten())
            try:
                probe.close()
            except Exception:
                pass

        self._obs_dim = max(len(x) for x in obs_lows)
        self._act_dim = max(len(x) for x in act_lows)
        unified_obs_low = np.full(self._obs_dim, np.inf, dtype=np.float32)
        unified_obs_high = np.full(self._obs_dim, -np.inf, dtype=np.float32)
        for lo, hi in zip(obs_lows, obs_highs):
            unified_obs_low[:len(lo)] = np.minimum(unified_obs_low[:len(lo)], lo)
            unified_obs_high[:len(hi)] = np.maximum(unified_obs_high[:len(hi)], hi)
        unified_obs_low = np.where(np.isinf(unified_obs_low) & (unified_obs_low > 0), -np.inf, unified_obs_low)
        unified_obs_high = np.where(np.isinf(unified_obs_high) & (unified_obs_high < 0), np.inf, unified_obs_high)

        act_low = np.min([np.pad(a, (0, self._act_dim - len(a))) for a in act_lows], axis=0).astype(np.float32)
        act_high = np.max([np.pad(a, (0, self._act_dim - len(a))) for a in act_highs], axis=0).astype(np.float32)

        self._switch_env(0)
        self.observation_space = gym.spaces.Box(low=unified_obs_low, high=unified_obs_high, dtype=np.float32)
        self.action_space = gym.spaces.Box(low=act_low, high=act_high, dtype=np.float32)

    def _switch_env(self, idx: int):
        if self._current_env is not None:
            try:
                self._current_env.close()
            except Exception:
                pass
        env_fn, descriptor = self.env_factories[idx]
        base_env = env_fn()
        self._current_env = AssetConditionedWrapper(base_env, descriptor)
        self._current_idx = idx

    def _next_env_idx(self) -> int:
        if self.sampling == "round_robin":
            return (self._current_idx + 1) % self.n_envs
        return self._rng.randint(0, self.n_envs)

    def _align_obs(self, obs: np.ndarray) -> np.ndarray:
        flat = np.asarray(obs, dtype=np.float32).flatten()
        if len(flat) < self._obs_dim:
            return np.pad(flat, (0, self._obs_dim - len(flat))).astype(np.float32)
        return flat[:self._obs_dim].astype(np.float32)

    def reset(self, **kwargs):
        self._switch_env(self._next_env_idx())
        obs, info = self._current_env.reset(**kwargs)
        return self._align_obs(obs), info

    def step(self, action):
        child_space = self._current_env.action_space
        child_dim = child_space.shape[0]
        act_arr = np.asarray(action, dtype=np.float32).flatten()[:child_dim]
        act_arr = np.clip(act_arr, child_space.low, child_space.high)
        obs, reward, terminated, truncated, info = self._current_env.step(act_arr)
        return self._align_obs(obs), reward, terminated, truncated, info

    def close(self):
        if self._current_env is not None:
            self._current_env.close()

    @property
    def current_descriptor(self) -> AssetDescriptor:
        _, desc = self.env_factories[self._current_idx]
        return desc

