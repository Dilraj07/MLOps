"""Compute policy explanations on a fixed residential battery sandbox replay."""

from typing import Any

import numpy as np

from src.assets.schema import AssetDescriptor
from src.explain.shapley import group_shapley_values
from src.serving import demo

# BatteryStorageEnv._get_obs() order. Keep sine and cosine together so all
# hybrid rows encode an actual time of day.
BATTERY_GROUPS = (
    ("State of charge", (0,)),
    ("Electricity tariff", (1,)),
    ("Net building load", (2,)),
    ("Time of day", (3, 4)),
    ("Battery health", (5,)),
)
SCENARIO_ID = "heatwave_peak"


def explain_battery_policy(model: Any) -> dict[str, Any]:
    """Return global and hourly contributions in normalized battery action units."""
    descriptor = AssetDescriptor.load_yaml(demo.TRAINING_DESCRIPTORS[0])
    offset = len(descriptor.to_vector())
    if tuple(model.observation_space.shape) != (offset + demo.STATE_DIM,) or tuple(
        model.action_space.shape
    ) != (1,):
        raise ValueError("The active policy does not use the supported 51-input, single-action model format.")

    observations: list[np.ndarray] = []
    predict_one = demo.make_policy_fn(model)

    def capture_observation(observation: np.ndarray) -> float:
        observations.append(observation)
        return predict_one(observation)

    demo.replay_storage(descriptor, SCENARIO_ID, capture_observation)

    def predict_batch(batch: np.ndarray) -> np.ndarray:
        actions, _ = model.predict(batch, deterministic=True)
        return np.clip(np.asarray(actions).reshape(-1), -1.0, 1.0)

    groups = [tuple(offset + column for column in columns) for _, columns in BATTERY_GROUPS]
    baseline, actions, contributions = group_shapley_values(predict_batch, np.stack(observations), groups)
    if not np.isfinite(contributions).all() or not np.isfinite(actions).all() or not np.isfinite(baseline):
        raise ValueError("The active policy returned non-finite predictions during the replay.")
    return {
        "scenario": demo.SCENARIOS[SCENARIO_ID]["label"],
        "asset_id": descriptor.asset_id,
        "baseline_action": baseline,
        "features": [label for label, _ in BATTERY_GROUPS],
        "importance": np.abs(contributions).mean(axis=0).tolist(),
        "hours": [
            {"hour": hour, "action": float(action), "contributions": values.tolist()}
            for hour, (action, values) in enumerate(zip(actions, contributions, strict=True))
        ],
    }
