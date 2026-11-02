"""
Domain randomization wrapper for improving generalization.
Adds noise to observations and can perturb asset descriptor parameters.
Addresses Risk R2 (sim-to-real gap).
"""
import gymnasium as gym
import numpy as np

from src.assets.schema import AssetDescriptor


class DomainRandomizationWrapper(gym.Wrapper):
    """
    Applies domain randomization during training:
    - Gaussian noise on observations (sensor noise)
    - Optional reward noise for robustness
    """

    def __init__(self, env: gym.Env, obs_noise_std: float = 0.01, seed: int = None):
        super().__init__(env)
        self.obs_noise_std = obs_noise_std
        self._rng = np.random.RandomState(seed)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._add_noise(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = self._add_noise(obs)
        reward = reward + self._rng.normal(0, 0.001)
        return obs, reward, terminated, truncated, info

    def _add_noise(self, obs: np.ndarray) -> np.ndarray:
        noise = self._rng.normal(0, self.obs_noise_std, size=obs.shape)
        return (obs + noise).astype(np.float32)

    @staticmethod
    def randomize_asset_descriptor(descriptor: AssetDescriptor, noise_pct: float = 0.10,
                                    rng: np.random.RandomState = None) -> AssetDescriptor:
        """Create a perturbed copy of an asset descriptor."""
        if rng is None:
            rng = np.random.RandomState()

        def jitter(val, lo=None, hi=None):
            noisy = val * (1.0 + rng.uniform(-noise_pct, noise_pct))
            if lo is not None:
                noisy = max(noisy, lo)
            if hi is not None:
                noisy = min(noisy, hi)
            return round(noisy, 6)

        return AssetDescriptor(
            asset_id=descriptor.asset_id + "_rand",
            family=descriptor.family,
            capacity=jitter(descriptor.capacity, lo=0.1),
            power_limit=jitter(descriptor.power_limit, lo=0.1),
            efficiency=jitter(descriptor.efficiency, lo=0.5, hi=1.0),
            action_type=descriptor.action_type,
            action_min=descriptor.action_min,
            action_max=descriptor.action_max,
            service_requirement=(
                jitter(descriptor.service_requirement, lo=0.0, hi=1.0)
                if descriptor.service_requirement is not None else None
            ),
            deadline=(
                jitter(descriptor.deadline, lo=1.0)
                if descriptor.deadline is not None else None
            ),
            response_time=descriptor.response_time,
            reversible=descriptor.reversible,
            notes=f"Domain-randomized from {descriptor.asset_id}",
        )

