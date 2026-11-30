"""
5-dimension compatibility assessment engine for cross-asset transfer learning.
Checks: observation, action space, dynamics, constraints, timescale compatibility.
Includes hierarchical taxonomy and empirical transferability estimation.
"""
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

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
    predicted_transfer_gap: float = 0.0
    confidence_score: float = 0.90

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to serializable dictionary."""
        return {
            "target_asset_id": self.target_asset.asset_id,
            "target_family": self.target_asset.family,
            "verdict": self.verdict.value,
            "overall_score": round(self.overall_score, 4),
            "dimension_scores": {k: round(v, 4) for k, v in self.dimension_scores.items()},
            "warnings": list(self.warnings),
            "recommendations": list(self.recommendations),
            "nearest_train_asset": self.nearest_train_asset,
            "predicted_transfer_gap": round(self.predicted_transfer_gap, 4),
            "confidence_score": round(self.confidence_score, 4),
        }


FAMILY_GROUPS = {
    "storage": {
        "electrical_storage", "battery_storage", "flow_battery", "supercapacitor_buffer",
        "flywheel_storage", "electric_vehicle_storage",
    },
    "thermal_storage": {
        "thermal_storage", "cooling_storage", "chilled_water_storage", "hot_water_storage",
        "ice_storage", "phase_change_material",
    },
    "thermal": {
        "cooling_device", "heating_device", "water_heater", "heat_pump", "hvac",
        "refrigeration_compressor",
    },
    "electric_mobility": {
        "electric_vehicle_storage", "ev_charger", "fleet_evse", "v2g_bidirectional_charger",
    },
    "deferrable": {
        "washing_machine", "dishwasher", "deferrable_load", "industrial_batch_load",
        "agricultural_pump",
    },
    "generation": {
        "pv", "solar_pv", "wind_turbine", "curtailable_load",
    },
}

# Cross-family affinity matrix (between behavioral groups)
GROUP_AFFINITY = {
    ("storage", "electric_mobility"): 0.85,
    ("storage", "thermal_storage"): 0.70,
    ("thermal_storage", "thermal"): 0.75,
    ("deferrable", "storage"): 0.40,
    ("generation", "storage"): 0.45,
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

        # 1. Observation / Schema compatibility
        scores["observation"] = self._check_observation_compat(target)
        if scores["observation"] < 0.5:
            warnings.append(
                f"Asset family '{target.family}' is structurally distant from training fleet"
            )
            recommendations.append("Deploy state feature adapter or retrain with similar asset family")

        # 2. Action space compatibility
        scores["action_space"] = self._check_action_compat(target)
        if scores["action_space"] < 0.5:
            warnings.append(
                f"Action range [{target.action_min}, {target.action_max}] "
                "differs significantly from training distribution"
            )
            recommendations.append("Consider action-space adapter/rescaling (ActionAdapter)")

        if not target.reversible and any(d.reversible and d.action_min < 0 for d in self.training_descriptors):
            if target.action_min < 0:
                warnings.append("Non-reversible asset has negative action bounds")
                recommendations.append("Clamp action_min to 0.0 and install unipolar ActionAdapter")

        # 3. Physical dynamics similarity
        scores["dynamics"] = self._check_dynamics_similarity(target_vec, target)

        # 4. Constraints compatibility
        scores["constraints"] = self._check_constraint_compat(target)
        if target.service_requirement and target.service_requirement > 0.9:
            warnings.append("Tight service requirement (>90%) may cause constraint violations")
            recommendations.append("Implement priority charging window or relaxed service threshold")

        if target.deadline is not None:
            # Check physical feasibility of meeting deadline
            hours_avail = max(0.5, target.deadline)
            energy_req = target.capacity * (target.service_requirement or 0.80)
            p_min = energy_req / (hours_avail * max(0.1, target.efficiency))
            if p_min > target.power_limit:
                warnings.append(
                    f"Physical infeasibility: required power ({p_min:.1f} kW) exceeds power_limit ({target.power_limit:.1f} kW)"
                )
                recommendations.append(
                    f"Optimize asset hardware: increase power_limit to >= {p_min:.1f} kW or extend deadline"
                )

        # 5. Timescale compatibility
        scores["timescale"] = self._check_timescale_compat(target)
        if scores["timescale"] < 0.6:
            warnings.append(f"Response time '{target.response_time}' diverges from training speed profile")
            recommendations.append("Apply temporal low-pass filter or multi-step action hold")

        # Weighted multi-attribute score
        weights = {
            "observation": 0.15,
            "action_space": 0.25,
            "dynamics": 0.30,
            "constraints": 0.20,
            "timescale": 0.10,
        }
        overall = sum(scores[k] * weights[k] for k in scores)
        verdict = self._determine_verdict(overall, scores, warnings)

        # Nearest training asset
        distances = np.linalg.norm(self.training_vectors - target_vec, axis=1)
        nearest_idx = int(np.argmin(distances))
        nearest_asset = self.training_descriptors[nearest_idx].asset_id

        # Empirical Transfer Gap prediction: J_gap = max(0, (1.0 - overall) * 0.45)
        pred_gap = max(0.0, float((1.0 - overall) * 0.42))
        confidence = float(np.clip(1.0 - (distances[nearest_idx] / 30.0), 0.5, 0.98))

        return CompatibilityReport(
            target_asset=target,
            verdict=verdict,
            overall_score=round(overall, 4),
            dimension_scores=scores,
            warnings=warnings,
            recommendations=recommendations,
            nearest_train_asset=nearest_asset,
            predicted_transfer_gap=round(pred_gap, 4),
            confidence_score=round(confidence, 4),
        )

    def _check_observation_compat(self, target: AssetDescriptor) -> float:
        train_families = {d.family for d in self.training_descriptors}
        if target.family in train_families:
            return 1.0

        target_group = None
        for g_name, g_members in FAMILY_GROUPS.items():
            if target.family in g_members:
                target_group = g_name
                break

        train_groups = set()
        for d in self.training_descriptors:
            for g_name, g_members in FAMILY_GROUPS.items():
                if d.family in g_members:
                    train_groups.add(g_name)

        if target_group and target_group in train_groups:
            return 0.75

        # Check cross-group affinity
        for tg in train_groups:
            pair = (target_group, tg)
            pair_rev = (tg, target_group)
            if pair in GROUP_AFFINITY:
                return GROUP_AFFINITY[pair]
            if pair_rev in GROUP_AFFINITY:
                return GROUP_AFFINITY[pair_rev]

        return 0.30

    def _check_action_compat(self, target: AssetDescriptor) -> float:
        train_mins = [d.action_min for d in self.training_descriptors]
        train_maxs = [d.action_max for d in self.training_descriptors]
        target_range = target.action_max - target.action_min
        if target_range <= 0:
            return 0.0

        overlap_low = max(min(train_mins), target.action_min)
        overlap_high = min(max(train_maxs), target.action_max)
        overlap = max(0.0, overlap_high - overlap_low)
        overlap_score = float(np.clip(overlap / target_range, 0.0, 1.0))

        # Reversibility penalty
        reversibility_match = 1.0
        for d in self.training_descriptors:
            if d.reversible != target.reversible:
                reversibility_match = min(reversibility_match, 0.85)

        return float(overlap_score * reversibility_match)

    def _check_dynamics_similarity(self, target_vec: np.ndarray, target: Optional[AssetDescriptor] = None) -> float:
        # Normalize each descriptor dimension by training spread so large-magnitude
        # fields (e.g. capacity in kWh) do not drown out efficiency or power bounds.
        scales = np.maximum(np.std(self.training_vectors, axis=0), 1.0)
        norm_train = self.training_vectors / scales
        norm_target = target_vec / scales
        distances = np.linalg.norm(norm_train - norm_target, axis=1)
        min_dist = float(np.min(distances))
        base_similarity = float(np.exp(-min_dist / 4.0))

        if target is not None:
            # Efficiency consistency
            train_effs = [d.efficiency for d in self.training_descriptors]
            eff_diff = min(abs(target.efficiency - e) for e in train_effs)
            eff_factor = max(0.5, 1.0 - eff_diff)
            return float(base_similarity * eff_factor)

        return base_similarity

    def _check_constraint_compat(self, target: AssetDescriptor) -> float:
        score = 1.0
        if target.service_requirement is not None:
            train_srs = [
                d.service_requirement
                for d in self.training_descriptors
                if d.service_requirement is not None
            ]
            if not train_srs:
                score -= 0.3
            elif target.service_requirement > max(train_srs) * 1.2:
                score -= 0.2

        if target.deadline is not None:
            train_dl = [d.deadline for d in self.training_descriptors if d.deadline is not None]
            if not train_dl:
                score -= 0.3

        return max(0.0, score)

    def _check_timescale_compat(self, target: AssetDescriptor) -> float:
        speed_map = {"fast": 0, "medium": 1, "slow": 2}
        target_speed = speed_map.get(target.response_time, 1)
        train_speeds = [speed_map.get(d.response_time, 1) for d in self.training_descriptors]
        min_diff = min(abs(target_speed - s) for s in train_speeds)
        return float(1.0 - (min_diff / 2.0))

    def _determine_verdict(self, overall: float, scores: dict, warnings: list) -> TransferVerdict:
        # Preserve threshold rules
        if overall >= 0.80 and not warnings:
            return TransferVerdict.DIRECT_TRANSFER
        elif overall >= 0.60:
            return TransferVerdict.ADAPTER_NEEDED
        elif overall >= 0.35:
            return TransferVerdict.FEW_SHOT_REQUIRED
        return TransferVerdict.REJECTED

