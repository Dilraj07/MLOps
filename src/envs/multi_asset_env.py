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
        self._switch_env(0)
        self.observation_space = self._current_env.observation_space
        self.action_space = self._current_env.action_space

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

    def reset(self, **kwargs):
        self._switch_env(self._next_env_idx())
        return self._current_env.reset(**kwargs)

    def step(self, action):
        return self._current_env.step(action)

    def close(self):
        if self._current_env is not None:
            self._current_env.close()

    @property
    def current_descriptor(self) -> AssetDescriptor:
        _, desc = self.env_factories[self._current_idx]
        return desc

