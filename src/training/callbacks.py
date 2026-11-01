"""
Stable-Baselines3 callbacks for training monitoring, checkpointing, and W&B logging.
"""
import os
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

try:
    import wandb
except ImportError:
    wandb = None


class WandbTrainingCallback(BaseCallback):
    """Logs training metrics to W&B."""

    def __init__(self, log_freq: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0 and wandb is not None:
            log_dict = {"train/timestep": self.num_timesteps}
            if len(self.model.ep_info_buffer) > 0:
                ep_rewards = [ep["r"] for ep in self.model.ep_info_buffer]
                ep_lengths = [ep["l"] for ep in self.model.ep_info_buffer]
                log_dict["train/mean_episode_reward"] = np.mean(ep_rewards)
                log_dict["train/mean_episode_length"] = np.mean(ep_lengths)
            wandb.log(log_dict)
        return True


class SafetyConstraintCallback(BaseCallback):
    """Monitors comfort/safety constraint violations during training. (Risk R1)"""

    def __init__(self, comfort_low=20.0, comfort_high=26.0,
                 max_violation_rate=0.10, check_freq=500, verbose=0):
        super().__init__(verbose)
        self.comfort_low = comfort_low
        self.comfort_high = comfort_high
        self.max_violation_rate = max_violation_rate
        self.check_freq = check_freq
        self._violations = 0
        self._total_steps = 0

    def _on_step(self) -> bool:
        self._total_steps += 1
        infos = self.locals.get("infos", [])
        for info in infos:
            if isinstance(info, dict):
                temp = info.get("indoor_temperature")
                if temp is not None and (temp < self.comfort_low or temp > self.comfort_high):
                    self._violations += 1
        if self._total_steps % self.check_freq == 0:
            rate = self._violations / max(self._total_steps, 1)
            if wandb is not None:
                wandb.log({"safety/violation_rate": rate, "safety/total_violations": self._violations})
        return True


class CheckpointCallback(BaseCallback):
    """Save model checkpoints periodically and log to W&B as artifacts."""

    def __init__(self, save_freq=5000, save_path="models/checkpoints",
                 name_prefix="generalist", verbose=0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix

    def _init_callback(self) -> None:
        os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.save_path, f"{self.name_prefix}_{self.num_timesteps}")
            self.model.save(path)
            if wandb is not None:
                artifact = wandb.Artifact(
                    name=f"{self.name_prefix}-checkpoint",
                    type="model-checkpoint",
                    metadata={"timesteps": self.num_timesteps},
                )
                artifact.add_file(path + ".zip")
                wandb.log_artifact(artifact)
        return True

