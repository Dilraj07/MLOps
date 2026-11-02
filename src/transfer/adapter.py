"""
Observation/action adapters for partial compatibility transfer.
Used when CompatibilityChecker returns ADAPTER_NEEDED verdict.
"""
import numpy as np

from src.assets.schema import AssetDescriptor


class ActionAdapter:
    """Rescales policy output to match target asset's action space."""

    def __init__(self, source_min=-1.0, source_max=1.0,
                 target_min=-1.0, target_max=1.0):
        self.source_min = source_min
        self.source_max = source_max
        self.target_min = target_min
        self.target_max = target_max

    def adapt(self, action: np.ndarray) -> np.ndarray:
        """Map action from source range to target range."""
        source_range = self.source_max - self.source_min
        target_range = self.target_max - self.target_min
        if source_range == 0:
            return np.full_like(action, (self.target_min + self.target_max) / 2)
        normalized = (action - self.source_min) / source_range
        return normalized * target_range + self.target_min

    @classmethod
    def from_descriptors(cls, source: AssetDescriptor,
                         target: AssetDescriptor) -> "ActionAdapter":
        return cls(source.action_min, source.action_max,
                   target.action_min, target.action_max)


class ObservationAdapter:
    """Pads or truncates observations to match expected input dimension."""

    def __init__(self, source_dim: int, target_dim: int, fill_value: float = 0.0):
        self.source_dim = source_dim
        self.target_dim = target_dim
        self.fill_value = fill_value

    def adapt(self, obs: np.ndarray) -> np.ndarray:
        obs_flat = obs.flatten()
        if len(obs_flat) >= self.target_dim:
            return obs_flat[:self.target_dim]
        padding = np.full(self.target_dim - len(obs_flat), self.fill_value, dtype=np.float32)
        return np.concatenate([obs_flat, padding])


class ConstraintMask:
    """Hard constraint mask to prevent unsafe actions. (Risk R1 mitigation)"""

    def __init__(self, descriptor: AssetDescriptor):
        self.descriptor = descriptor

    def apply(self, action: np.ndarray, current_state: dict) -> np.ndarray:
        """Clip action to safe bounds given current asset state."""
        action = np.clip(action, self.descriptor.action_min, self.descriptor.action_max)

        # Prevent overcharging/over-discharging for storage assets
        soc = current_state.get("soc")
        if soc is not None:
            if soc >= 0.95 and action.mean() > 0:
                action = np.clip(action, self.descriptor.action_min, 0.0)
            elif soc <= 0.05 and action.mean() < 0:
                action = np.clip(action, 0.0, self.descriptor.action_max)

        return action

