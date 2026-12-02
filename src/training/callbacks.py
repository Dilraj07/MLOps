"""
Stable-Baselines3 callbacks for training monitoring, checkpointing, W&B logging,
and Parquet trajectory storage.
"""
import os

import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback

from src.pipeline.telemetry import collect_system_metrics, log_wandb_artifact

try:
    import wandb
except ImportError:
    wandb = None


class WandbTrainingCallback(BaseCallback):
    """Logs training curves, SB3 losses/LR, and system resource metrics to W&B."""

    def __init__(self, log_freq: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0 and wandb is not None and wandb.run is not None:
            log_dict = {"Training/Step": self.num_timesteps}
            if len(self.model.ep_info_buffer) > 0:
                ep_rewards = [ep["r"] for ep in self.model.ep_info_buffer]
                ep_lengths = [ep["l"] for ep in self.model.ep_info_buffer]
                log_dict["Training/Mean Episode Reward"] = float(np.mean(ep_rewards))
                log_dict["Training/Mean Episode Length"] = float(np.mean(ep_lengths))

            # Extract SB3 internal training losses & learning rate when available
            sb3_logger = getattr(self.model, "logger", None)
            name_to_val = getattr(sb3_logger, "name_to_value", {}) if sb3_logger else {}
            sb3_map = {
                "train/actor_loss": "Training/Actor Loss",
                "train/critic_loss": "Training/Critic Loss",
                "train/loss": "Training/Policy Loss",
                "train/ent_coef": "Training/Entropy Coefficient",
                "train/learning_rate": "Training/Learning Rate",
            }
            for src_key, dst_key in sb3_map.items():
                if src_key in name_to_val and name_to_val[src_key] is not None:
                    log_dict[dst_key] = float(name_to_val[src_key])

            log_dict.update(collect_system_metrics())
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
                wandb.log({
                    "Training/Step": self.num_timesteps,
                    "Safety/Constraint Violation Rate": float(rate),
                    "Safety/Total Violations": int(self._violations),
                })
        return True


class CheckpointCallback(BaseCallback):
    """Save model checkpoints periodically and log to W&B as training-checkpoint artifacts."""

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
                log_wandb_artifact(
                    wandb,
                    name=f"training-checkpoint-{self.name_prefix.replace('_', '-')}",
                    artifact_type="training-checkpoint",
                    file_paths=[path + ".zip"],
                    description=f"Periodic training checkpoint for {self.name_prefix} at step {self.num_timesteps}.",
                    metadata={"timesteps": self.num_timesteps, "artifact_category": "Model Training"},
                )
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
        self._flushed_files = []
        self._total_rows = 0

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
        self._flushed_files.append(filepath)
        self._total_rows += len(self._buffer)
        if self.verbose >= 1:
            print(f"Saved {len(self._buffer)} trajectory rows to {filepath}")

        self._buffer = []

    def _on_training_end(self) -> None:
        """Flush remaining buffer and log consolidated trajectory artifact once."""
        self._flush()
        if self._flushed_files and wandb is not None and wandb.run is not None:
            log_wandb_artifact(
                wandb,
                name=f"training-trajectories-{self.run_name.replace('_', '-')}",
                artifact_type="training-trajectory",
                file_paths=self._flushed_files,
                description=f"Consolidated RL training trajectories for {self.run_name} ({self._total_rows} rows).",
                metadata={
                    "timestep": self.num_timesteps,
                    "n_rows": self._total_rows,
                    "n_files": len(self._flushed_files),
                    "artifact_category": "Model Training",
                },
                aliases=["latest"],
            )
