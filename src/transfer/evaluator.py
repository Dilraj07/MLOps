"""
Transfer learning evaluator: zero-shot and few-shot evaluation.
"""
import os
import time
from typing import Any, Dict, Optional

import numpy as np
from stable_baselines3 import PPO, SAC

from src.assets.schema import AssetDescriptor
from src.envs.asset_conditioned_wrapper import AssetConditionedWrapper
from src.rle.common import district_kpis, make_env


class TransferEvaluator:
    """Evaluate a trained generalist policy on unseen assets."""

    def __init__(self, model_path: str, algorithm: str = "SAC"):
        AlgClass = SAC if algorithm == "SAC" else PPO
        self.model = AlgClass.load(model_path)
        self.algorithm = algorithm

    def evaluate_zero_shot(self, scenario_name: str, scenario_config: dict,
                            descriptor: AssetDescriptor) -> Dict[str, Any]:
        """Evaluate policy on unseen asset WITHOUT any adaptation."""
        test_start = scenario_config.get("test_start", 6000)
        test_end = scenario_config.get("test_end", 8760)

        from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper
        env = make_env(scenario_name, start=test_start, end=test_end, central_agent=True)
        raw_env = env
        env = StableBaselines3Wrapper(NormalizedObservationWrapper(env))
        env = AssetConditionedWrapper(env, descriptor)

        obs, _ = env.reset()
        done = False
        actions_log = []
        states_log = []

        model_dim = self.model.observation_space.shape[0]
        while not done:
            if obs.shape[0] == model_dim:
                pred_obs = obs
            elif hasattr(env, "descriptor_dim") and obs.shape[0] - env.descriptor_dim == model_dim:
                pred_obs = obs[env.descriptor_dim:]
            elif obs.shape[0] > model_dim:
                pred_obs = obs[:model_dim]
            else:
                pred_obs = np.pad(obs, (0, model_dim - obs.shape[0]))

            action, _ = self.model.predict(pred_obs, deterministic=True)
            actions_log.append(action.copy())
            states_log.append(obs.copy())

            step_action = action
            if hasattr(env, "action_space") and env.action_space.shape:
                act_dim = env.action_space.shape[0]
                if action.shape[0] > act_dim:
                    step_action = action[:act_dim]
                elif action.shape[0] < act_dim:
                    step_action = np.pad(action, (0, act_dim - action.shape[0]))
                if hasattr(env.action_space, "low") and hasattr(env.action_space, "high"):
                    step_action = np.clip(step_action, env.action_space.low, env.action_space.high)

            obs, _, terminated, truncated, _ = env.step(step_action)
            done = terminated or truncated

        kpis = district_kpis(raw_env)
        return {
            "kpis": kpis,
            "action_log": np.array(actions_log),
            "state_log": np.array(states_log),
            "transfer_type": "zero_shot",
            "descriptor_id": descriptor.asset_id,
        }

    def evaluate_specialist_baseline(self, scenario_name: str,
                                      scenario_config: dict) -> Dict[str, Any]:
        """Evaluate without descriptor conditioning (specialist-style)."""
        test_start = scenario_config.get("test_start", 6000)
        test_end = scenario_config.get("test_end", 8760)

        from citylearn.wrappers import NormalizedObservationWrapper, StableBaselines3Wrapper
        env = make_env(scenario_name, start=test_start, end=test_end, central_agent=True)
        raw_env = env
        env = StableBaselines3Wrapper(NormalizedObservationWrapper(env))

        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        return {"kpis": district_kpis(raw_env), "transfer_type": "specialist_baseline"}

