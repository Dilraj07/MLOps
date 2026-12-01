"""
Few-shot fine-tuning: adapt a generalist policy with limited target-specific experience.
"""
import os
import time
from typing import Any, Dict

import numpy as np
from stable_baselines3 import PPO, SAC

from src.assets.schema import AssetDescriptor
from src.envs.asset_conditioned_wrapper import AssetConditionedWrapper
from src.pipeline.telemetry import log_wandb_evaluation_kpis
from src.rle.common import district_kpis, make_env

try:
    import wandb
except ImportError:
    wandb = None


class FewShotFinetuner:
    """Fine-tune a pretrained generalist with limited interaction budget."""

    def __init__(self, model_path: str, algorithm: str = "SAC"):
        self.model_path = model_path
        self.algorithm = algorithm

    def finetune(self, scenario_name: str, scenario_config: dict,
                 descriptor: AssetDescriptor, budget_steps: int = 5000,
                 lr: float = 1e-4) -> Dict[str, Any]:
        """
        Fine-tune on target with limited steps.
        Uses lower learning rate to preserve generalist knowledge.
        """
        AlgClass = SAC if self.algorithm == "SAC" else PPO
        model = AlgClass.load(self.model_path, custom_objects={"learning_rate": lr})

        train_start = scenario_config.get("train_start", 0)
        train_end = scenario_config.get("train_end", 6000)
        test_start = scenario_config.get("test_start", 6000)
        test_end = scenario_config.get("test_end", 8760)

        from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper
        train_env = make_env(scenario_name, start=train_start, end=train_end, central_agent=True)
        train_env = StableBaselines3Wrapper(NormalizedObservationWrapper(train_env))
        train_env = AssetConditionedWrapper(train_env, descriptor)

        model.set_env(train_env)
        model.learning_rate = lr
        if hasattr(model, "_setup_lr_schedule"):
            model._setup_lr_schedule()

        t0 = time.time()
        model.learn(total_timesteps=budget_steps)
        ft_time = time.time() - t0

        # Evaluate
        test_env = make_env(scenario_name, start=test_start, end=test_end, central_agent=True)
        raw_test = test_env
        test_env = StableBaselines3Wrapper(NormalizedObservationWrapper(test_env))
        test_env = AssetConditionedWrapper(test_env, descriptor)

        obs, _ = test_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = test_env.step(action)
            done = terminated or truncated

        kpis = district_kpis(raw_test)

        # Save fine-tuned model
        save_dir = "models/finetuned"
        os.makedirs(save_dir, exist_ok=True)
        ft_path = os.path.join(save_dir, f"fewshot_{descriptor.asset_id}_{budget_steps}steps.zip")
        model.save(ft_path)

        if wandb is not None and wandb.run is not None:
            log_wandb_evaluation_kpis(
                wandb,
                kpis,
                evaluation_mode=f"few_shot_{budget_steps}steps",
                asset_id=descriptor.asset_id,
            )
            wandb.log({"Training/Few-Shot Duration (s)": round(ft_time, 2)})

        return {
            "model_path": ft_path,
            "kpis": kpis,
            "budget_steps": budget_steps,
            "finetune_time_s": round(ft_time, 1),
            "descriptor_id": descriptor.asset_id,
        }

