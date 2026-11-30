"""
Stable-Baselines3 callbacks for training monitoring, checkpointing, W&B logging,
and Parquet trajectory storage.
"""
import os

import numpy as np
import pandas as pd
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
        if self.n_calls % self.log_freq == 0 and wandb is not None and wandb.run is not None:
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
            if wandb is not None and wandb.run is not None:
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
            if wandb is not None and wandb.run is not None:
                artifact = wandb.Artifact(
                    name=f"{self.name_prefix}-checkpoint",
                    type="model-checkpoint",
                    metadata={"timesteps": self.num_timesteps},
                )
                artifact.add_file(path + ".zip")
                wandb.log_artifact(artifact)
        return True



class TrajectoryParquetCallback(BaseCallback):
    """Save RL trajectories (obs, action, reward, next_obs, done) to Parquet files.

    Writes a Parquet file every `flush_freq` steps to `save_dir`.
    This fulfills the Parquet data management requirement for storing RL trajectories.
    """

    def __init__(self, save_dir: str = "data/trajectories", flush_freq: int = 5000,
                 run_name: str = "default", verbose: int = 0):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.flush_freq = flush_freq
        self.run_name = run_name
        self._buffer = []

    def _init_callback(self) -> None:
        os.makedirs(self.save_dir, exist_ok=True)

    def _on_step(self) -> bool:
        obs = self.locals.get("obs_tensor")
        if obs is None:
            obs = self.locals.get("new_obs")
        actions = self.locals.get("actions")
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")

        if obs is not None and actions is not None and rewards is not None:
            obs_np = obs.cpu().numpy() if hasattr(obs, "cpu") else np.asarray(obs)
            act_np = actions.cpu().numpy() if hasattr(actions, "cpu") else np.asarray(actions)
            rew_np = rewards.cpu().numpy() if hasattr(rewards, "cpu") else np.asarray(rewards)
            done_np = dones.cpu().numpy() if hasattr(dones, "cpu") else np.asarray(dones) if dones is not None else np.zeros_like(rew_np)

            for i in range(len(rew_np)):
                row = {"timestep": self.num_timesteps, "reward": float(rew_np[i]),
                       "done": bool(done_np[i])}
                obs_flat = obs_np[i].flatten() if obs_np.ndim > 1 else obs_np.flatten()
                for j, val in enumerate(obs_flat):
                    row[f"obs_{j}"] = float(val)
                act_flat = act_np[i].flatten() if act_np.ndim > 1 else act_np.flatten()
                for j, val in enumerate(act_flat):
                    row[f"action_{j}"] = float(val)
                self._buffer.append(row)

        if self.n_calls % self.flush_freq == 0 and self._buffer:
            self._flush()
        return True

    def _flush(self):
        """Write buffered trajectories to a Parquet file."""
        if not self._buffer:
            return
        df = pd.DataFrame(self._buffer)
        filename = f"{self.run_name}_step_{self.num_timesteps}.parquet"
        filepath = os.path.join(self.save_dir, filename)
        df.to_parquet(filepath, engine="pyarrow", index=False)
        if self.verbose >= 1:
            print(f"Saved {len(self._buffer)} trajectory rows to {filepath}")

        if wandb is not None and wandb.run is not None:
            artifact = wandb.Artifact(name=f"trajectory-{self.run_name}",
                                       type="trajectory",
                                       metadata={"timestep": self.num_timesteps,
                                                  "n_rows": len(self._buffer)})
            artifact.add_file(filepath)
            wandb.log_artifact(artifact)

        self._buffer = []

    def _on_training_end(self) -> None:
        """Flush remaining buffer at end of training."""
        self._flush()
