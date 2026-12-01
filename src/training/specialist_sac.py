"""
Specialist SAC/PPO trainer: one policy PER asset/scenario.
Baseline for Experiment E1 (Specialist vs Generalist comparison).
"""
import os
import time
from typing import Any, Dict

try:
    import wandb
except ImportError:
    wandb = None

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CallbackList

from src.assets.schema import AssetDescriptor
from src.pipeline.telemetry import init_wandb_run, log_wandb_artifact, log_wandb_evaluation_kpis
from src.rle.common import district_kpis, make_env
from src.training.callbacks import (
    CheckpointCallback,
    TrajectoryParquetCallback,
    WandbTrainingCallback,
)


class SpecialistTrainer:
    """Trains one SAC/PPO policy per (scenario, asset)."""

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
        self.save_dir = config.get("save_dir", "models/specialists")

    def train(self, scenario_name: str, scenario_config: dict,
              descriptor: AssetDescriptor, run_name: str = None) -> Dict[str, Any]:
        run_name = run_name or f"specialist_{scenario_name}_{descriptor.asset_id}"
        train_start = scenario_config.get("train_start", 0)
        train_end = scenario_config.get("train_end", 6000)
        test_start = scenario_config.get("test_start", 6000)
        test_end = scenario_config.get("test_end", 8760)

        from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper
        train_env = make_env(scenario_name, start=train_start, end=train_end, central_agent=True)
        wrapped_train = StableBaselines3Wrapper(NormalizedObservationWrapper(train_env))

        if wandb is not None:
            init_wandb_run(
                wandb,
                name=run_name,
                job_type="specialist-training",
                group=f"specialist-{scenario_name}",
                tags=["specialist", self.algorithm.lower(), scenario_name],
                config={
                    **self.config,
                    "model_type": f"Specialist {self.algorithm}",
                    "scenario": scenario_name,
                    "asset_id": descriptor.asset_id,
                    "asset_family": descriptor.family,
                },
            )

        AlgClass = SAC if self.algorithm == "SAC" else PPO
        model_kwargs = {"policy": "MlpPolicy", "env": wrapped_train,
                        "learning_rate": self.lr, "seed": self.seed,
                        "verbose": 1, "gamma": self.gamma}
        if self.algorithm == "SAC":
            model_kwargs.update({"buffer_size": self.buffer_size,
                                  "batch_size": self.batch_size, "tau": self.tau})
        else:
            model_kwargs.update({"n_steps": self.config.get("n_steps", 2048),
                                  "batch_size": min(self.batch_size, 64)})

        model = AlgClass(**model_kwargs)
        callbacks = CallbackList([
            WandbTrainingCallback(log_freq=100),
            CheckpointCallback(save_freq=max(self.total_timesteps // 3, 1000),
                               save_path=os.path.join(self.save_dir, "checkpoints"),
                               name_prefix=f"specialist_{scenario_name}"),
            TrajectoryParquetCallback(save_dir="data/trajectories",
                                       flush_freq=max(self.total_timesteps // 10, 1000),
                                       run_name=run_name),
        ])

        t0 = time.time()
        model.learn(total_timesteps=self.total_timesteps, callback=callbacks)
        training_time = time.time() - t0

        # Evaluate on test split
        test_env = make_env(scenario_name, start=test_start, end=test_end, central_agent=True)
        wrapped_test = StableBaselines3Wrapper(NormalizedObservationWrapper(test_env))
        obs, _ = wrapped_test.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = wrapped_test.step(action)
            done = terminated or truncated
        kpis = district_kpis(test_env)

        os.makedirs(self.save_dir, exist_ok=True)
        model_path = os.path.join(self.save_dir, f"specialist_{self.algorithm.lower()}_{scenario_name}.zip")
        model.save(model_path)

        if wandb is not None and wandb.run is not None:
            wandb.log({"Training/Duration (s)": round(training_time, 2)})
            log_wandb_evaluation_kpis(
                wandb,
                kpis,
                evaluation_mode="specialist",
                asset_id=descriptor.asset_id,
            )
            log_wandb_artifact(
                wandb,
                name=f"model-release-specialist-{scenario_name.replace('_', '-')}",
                artifact_type="model",
                file_paths=[model_path],
                description=f"Specialist {self.algorithm} policy for {scenario_name} ({descriptor.asset_id}).",
                metadata={
                    "kpis": kpis,
                    "scenario": scenario_name,
                    "asset_id": descriptor.asset_id,
                    "artifact_category": "Model Release",
                },
                aliases=["latest"],
            )
            wandb.finish()

        return {"model_path": model_path, "kpis": kpis, "training_time_s": round(training_time, 1),
                "scenario": scenario_name, "asset_id": descriptor.asset_id}

