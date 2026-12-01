"""
Generalist SAC/PPO trainer: single policy trained across ALL asset types.
Conditioned on the 9-dim descriptor vector prepended to observations.
"""
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

try:
    import wandb
except ImportError:
    wandb = None

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList

from src.assets.schema import AssetDescriptor
from src.envs.asset_conditioned_wrapper import AssetConditionedWrapper
from src.envs.domain_randomization import DomainRandomizationWrapper
from src.envs.multi_asset_env import MultiAssetEnv
from src.pipeline.telemetry import init_wandb_run, log_wandb_artifact
from src.rle.common import make_env
from src.training.callbacks import (
    CheckpointCallback,
    SafetyConstraintCallback,
    TrajectoryParquetCallback,
    WandbTrainingCallback,
)


def _wrap_citylearn_env(scenario, start, end, descriptor):
    """Create a CityLearn env wrapped for generalist training."""
    from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper
    env = make_env(scenario, start=start, end=end, central_agent=True)
    env = StableBaselines3Wrapper(NormalizedObservationWrapper(env))
    env = AssetConditionedWrapper(env, descriptor)
    return env


class GeneralistTrainer:
    """Trains a single SAC or PPO policy across multiple asset types."""

    def __init__(self, config: dict):
        self.config = config
        self.algorithm = config.get("algorithm", "SAC")
        self.total_timesteps = config.get("train_timesteps", 50000)
        self.lr = config.get("learning_rate", 3e-4)
        self.buffer_size = config.get("buffer_size", 50000)
        self.batch_size = config.get("batch_size", 256)
        self.gamma = config.get("gamma", 0.99)
        self.tau = config.get("tau", 0.005)
        self.seed = config.get("seed", 0)
        self.save_dir = config.get("save_dir", "models")
        self.domain_randomize = config.get("domain_randomization", True)

    def train(self, scenario_descriptor_pairs: List[Tuple[str, dict, AssetDescriptor]],
              holdout_families: Optional[List[str]] = None,
              run_name: str = "generalist_sac") -> Dict[str, Any]:
        holdout_families = holdout_families or []
        train_pairs = [
            (sc, cfg, desc) for sc, cfg, desc in scenario_descriptor_pairs
            if desc.family not in holdout_families
        ]
        if not train_pairs:
            raise ValueError(f"No training scenarios after excluding {holdout_families}")

        print(f"Training generalist {self.algorithm} on {len(train_pairs)} assets "
              f"(holdout: {holdout_families})")

        if len(train_pairs) == 1:
            sc_name, sc_cfg, descriptor = train_pairs[0]
            env = _wrap_citylearn_env(
                sc_name, sc_cfg.get("train_start", 0), sc_cfg.get("train_end", 6000), descriptor
            )
        else:
            env_factories = [
                (
                    lambda sc=sc_name, cfg=sc_cfg, d=desc: _wrap_citylearn_env(
                        sc, cfg.get("train_start", 0), cfg.get("train_end", 6000), d
                    ).env,
                    desc,
                )
                for sc_name, sc_cfg, desc in train_pairs
            ]
            env = MultiAssetEnv(env_factories, sampling="round_robin", seed=self.seed)
        if self.domain_randomize:
            env = DomainRandomizationWrapper(env, obs_noise_std=0.02, seed=self.seed)

        if wandb is not None:
            init_wandb_run(
                wandb,
                name=run_name,
                job_type="generalist-training",
                group="generalist-training",
                tags=["generalist", self.algorithm.lower()],
                config={
                    **self.config,
                    "model_type": f"Generalist {self.algorithm}",
                    "n_train_assets": len(train_pairs),
                    "holdout_families": holdout_families,
                },
            )

        AlgClass = SAC if self.algorithm == "SAC" else PPO
        model_kwargs = {
            "policy": "MlpPolicy", "env": env, "learning_rate": self.lr,
            "seed": self.seed, "verbose": 1, "gamma": self.gamma,
        }
        if self.algorithm == "SAC":
            model_kwargs.update({"buffer_size": self.buffer_size,
                                  "batch_size": self.batch_size, "tau": self.tau})
        else:
            model_kwargs.update({"n_steps": self.config.get("n_steps", 2048),
                                  "batch_size": min(self.batch_size, 64)})

        model = AlgClass(**model_kwargs)
        callbacks = CallbackList([
            WandbTrainingCallback(log_freq=100),
            SafetyConstraintCallback(check_freq=500),
            CheckpointCallback(save_freq=max(self.total_timesteps // 5, 1000),
                               save_path=os.path.join(self.save_dir, "checkpoints"),
                               name_prefix=f"generalist_{self.algorithm.lower()}"),
            TrajectoryParquetCallback(save_dir="data/trajectories",
                                       flush_freq=max(self.total_timesteps // 10, 1000),
                                       run_name=run_name),
        ])

        t0 = time.time()
        model.learn(total_timesteps=self.total_timesteps, callback=callbacks)
        training_time = time.time() - t0

        os.makedirs(self.save_dir, exist_ok=True)
        model_path = os.path.join(self.save_dir, f"generalist_{self.algorithm.lower()}.zip")
        model.save(model_path)

        if wandb is not None and wandb.run is not None:
            wandb.log({"Training/Duration (s)": round(training_time, 2)})
            log_wandb_artifact(
                wandb,
                name=f"model-release-generalist-{self.algorithm.lower()}",
                artifact_type="model",
                file_paths=[model_path],
                description=f"Trained Generalist {self.algorithm} policy across {len(train_pairs)} asset families.",
                metadata={
                    "timesteps": self.total_timesteps,
                    "training_time_s": round(training_time, 2),
                    "algorithm": self.algorithm,
                    "artifact_category": "Model Release",
                },
                aliases=["latest"],
            )
            wandb.finish()

        return {"model_path": model_path, "training_time_s": round(training_time, 1),
                "algorithm": self.algorithm, "n_train_assets": len(train_pairs),
                "holdout_families": holdout_families, "total_timesteps": self.total_timesteps}

    @staticmethod
    def load_model(model_path: str, algorithm: str = "SAC"):
        AlgClass = SAC if algorithm == "SAC" else PPO
        return AlgClass.load(model_path)

