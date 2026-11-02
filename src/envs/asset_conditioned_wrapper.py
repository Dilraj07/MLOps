"""
Gymnasium wrapper that prepends the asset descriptor vector to observations.
Enables a single generalist policy to know WHAT asset it is controlling.
"""
import gymnasium as gym
import numpy as np

from src.assets.schema import AssetDescriptor


class AssetConditionedWrapper(gym.ObservationWrapper):
    """
    Prepends the 9-dim asset descriptor vector to every observation.
    The descriptor intentionally omits family name so the policy
    cannot memorize asset types — it must learn from physics.
    """

    def __init__(self, env: gym.Env, descriptor: AssetDescriptor):
        super().__init__(env)
        self.descriptor = descriptor
        self.descriptor_vec = np.array(descriptor.to_vector(), dtype=np.float32)
        self.descriptor_dim = len(self.descriptor_vec)

        orig_low = self.observation_space.low
        orig_high = self.observation_space.high
        desc_low = np.full(self.descriptor_dim, -1.0, dtype=np.float32)
        desc_high = np.full(self.descriptor_dim, 1000.0, dtype=np.float32)

        self.observation_space = gym.spaces.Box(
            low=np.concatenate([desc_low, orig_low]),
            high=np.concatenate([desc_high, orig_high]),
            dtype=np.float32,
        )

    def observation(self, obs):
        obs_flat = np.asarray(obs, dtype=np.float32).flatten()
        return np.concatenate([self.descriptor_vec, obs_flat])

