"""
5-dimension compatibility assessment engine for cross-asset transfer learning.
Checks: observation, action space, dynamics, constraints, timescale compatibility.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np

from src.assets.schema import AssetDescriptor


class TransferVerdict(Enum):
    DIRECT_TRANSFER = "direct_transfer"
    ADAPTER_NEEDED = "adapter_based_transfer"
    FEW_SHOT_REQUIRED = "few_shot_adaptation"
    REJECTED = "rejected"


@dataclass
class CompatibilityReport:
    target_asset: AssetDescriptor
    verdict: TransferVerdict
    overall_score: float
    dimension_scores: dict
    warnings: list = field(default_factory=list)
    recommendations: list = field(default_factory=list)
    nearest_train_asset: str = ""


FAMILY_GROUPS = {
    "storage": {"electrical_storage", "electric_vehicle_storage", "supercapacitor_buffer",
                "thermal_storage", "cooling_storage"},
    "thermal": {"cooling_device", "heating_device", "water_heater", "heat_pump"},
    "deferrable": {"washing_machine", "dishwasher", "deferrable_load"},
    "generation": {"pv", "wind_turbine", "solar_pv"},
}


class CompatibilityChecker:
    """Assesses whether a trained generalist can handle a new target asset."""

    def __init__(self, training_descriptors: List[AssetDescriptor]):
        self.training_descriptors = training_descriptors
        self.training_vectors = np.array([d.to_vector() for d in training_descriptors])

    def assess(self, target: AssetDescriptor) -> CompatibilityReport:
        target_vec = np.array(target.to_vector())
        scores = {}
        warnings = []
        recommendations = []

        scores["observation"] = self._check_observation_compat(target)
        scores["action_space"] = self._check_action_compat(target)
        if scores["action_space"] < 0.5:
            warnings.append(f"Action range [{target.action_min}, {target.action_max}] "
                          "differs significantly from training distribution")
            recommendations.append("Consider action-space adapter/rescaling")

        scores["dynamics"] = self._check_dynamics_similarity(target_vec)
        scores["constraints"] = self._check_constraint_compat(target)
        if target.service_requirement and target.service_requirement > 0.9:
            warnings.append("Tight service requirement may cause constraint violations")

        scores["timescale"] = self._check_timescale_compat(target)

        weights = {"observation": 0.15, "action_space": 0.25,
                    "dynamics": 0.30, "constraints": 0.20, "timescale": 0.10}
        overall = sum(scores[k] * weights[k] for k in scores)
        verdict = self._determine_verdict(overall, scores, warnings)

        distances = np.linalg.norm(self.training_vectors - target_vec, axis=1)
        nearest_idx = int(np.argmin(distances))

        return CompatibilityReport(
            target_asset=target, verdict=verdict, overall_score=round(overall, 4),
            dimension_scores=scores, warnings=warnings, recommendations=recommendations,
            nearest_train_asset=self.training_descriptors[nearest_idx].asset_id,
        )

    def _check_observation_compat(self, target: AssetDescriptor) -> float:
        train_families = {d.family for d in self.training_descriptors}
        if target.family in train_families:
            return 1.0
        for group_assets in FAMILY_GROUPS.values():
            if target.family in group_assets and group_assets & train_families:
                return 0.7
        return 0.3

    def _check_action_compat(self, target: AssetDescriptor) -> float:
        train_mins = [d.action_min for d in self.training_descriptors]
        train_maxs = [d.action_max for d in self.training_descriptors]
        target_range = target.action_max - target.action_min
        if target_range == 0:
            return 0.0
        overlap_low = max(min(train_mins), target.action_min)
        overlap_high = min(max(train_maxs), target.action_max)
        overlap = max(0, overlap_high - overlap_low)
        return float(np.clip(overlap / target_range, 0.0, 1.0))

    def _check_dynamics_similarity(self, target_vec: np.ndarray) -> float:
        distances = np.linalg.norm(self.training_vectors - target_vec, axis=1)
        min_dist = float(np.min(distances))
        return float(np.exp(-min_dist / 10.0))

    def _check_constraint_compat(self, target: AssetDescriptor) -> float:
        score = 1.0
        if target.service_requirement is not None:
            train_srs = [d.service_requirement for d in self.training_descriptors
                        if d.service_requirement is not None]
            if not train_srs:
                score -= 0.3
            elif target.service_requirement > max(train_srs) * 1.2:
                score -= 0.2
        if target.deadline is not None:
            train_dl = [d.deadline for d in self.training_descriptors
                       if d.deadline is not None]
            if not train_dl:
                score -= 0.3
        return max(0.0, score)

    def _check_timescale_compat(self, target: AssetDescriptor) -> float:
        speed_map = {"fast": 0, "medium": 1, "slow": 2}
        target_speed = speed_map.get(target.response_time, 1)
        train_speeds = [speed_map.get(d.response_time, 1) for d in self.training_descriptors]
        min_diff = min(abs(target_speed - s) for s in train_speeds)
        return 1.0 - (min_diff / 2.0)

    def _determine_verdict(self, overall, scores, warnings) -> TransferVerdict:
        if overall >= 0.8 and not warnings:
            return TransferVerdict.DIRECT_TRANSFER
        elif overall >= 0.6:
            return TransferVerdict.ADAPTER_NEEDED
        elif overall >= 0.35:
            return TransferVerdict.FEW_SHOT_REQUIRED
        return TransferVerdict.REJECTED

