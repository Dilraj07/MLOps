"""
Transfer failure root-cause analysis and corrective recommendations.
Key research contribution: not just 'transfer failed' but WHY and HOW TO FIX.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np

from src.assets.schema import AssetDescriptor
from src.compatibility.checker import CompatibilityReport


class FailureCause(Enum):
    ACTION_SPACE_MISMATCH = "action_space_mismatch"
    DYNAMICS_MISMATCH = "dynamics_mismatch"
    CONSTRAINT_VIOLATION = "constraint_violation"
    OBSERVATION_GAP = "observation_gap"
    TRAINING_DIVERSITY_INSUFFICIENT = "training_diversity_insufficient"
    REWARD_SCALE_MISMATCH = "reward_scale_mismatch"
    TIMESCALE_MISMATCH = "timescale_mismatch"


@dataclass
class DiagnosisResult:
    primary_cause: FailureCause
    secondary_causes: List[FailureCause] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)
    recommended_fixes: List[str] = field(default_factory=list)
    estimated_fix_effort: str = "medium"
    retrain_budget: int = 5000


class TransferFailureDiagnoser:
    """
    Analyzes a failed transfer attempt to identify root cause.
    Uses evidence from compatibility report, KPIs, action/state logs.
    """

    def diagnose(self, compatibility_report: CompatibilityReport,
                 eval_kpis: dict, action_log: np.ndarray,
                 state_log: np.ndarray,
                 target_descriptor: AssetDescriptor) -> DiagnosisResult:

        causes = []
        evidence = {}
        fixes = []

        # 1. Action distribution analysis
        action_analysis = self._analyze_actions(action_log, target_descriptor)
        if action_analysis["out_of_bounds_pct"] > 0.1:
            causes.append(FailureCause.ACTION_SPACE_MISMATCH)
            evidence["action_oob_pct"] = action_analysis["out_of_bounds_pct"]
            evidence["action_mean"] = action_analysis["mean"]
            evidence["action_std"] = action_analysis["std"]
            fixes.append(
                f"Rescale action space: add ActionAdapter mapping policy output to "
                f"[{target_descriptor.action_min}, {target_descriptor.action_max}]"
            )

        # 2. Constraint violations
        discomfort = eval_kpis.get("discomfort_cold", 0) + eval_kpis.get("discomfort_hot", 0)
        unserved = eval_kpis.get("unserved_energy", 0)
        if discomfort > 0 or unserved > 0:
            causes.append(FailureCause.CONSTRAINT_VIOLATION)
            evidence["discomfort"] = discomfort
            evidence["unserved_energy"] = unserved
            if target_descriptor.service_requirement:
                fixes.append(f"Add hard constraint masking for service_requirement="
                           f"{target_descriptor.service_requirement}")
            if target_descriptor.deadline:
                fixes.append(f"Add deadline-aware action filter (deadline="
                           f"{target_descriptor.deadline}h)")

        # 3. State visitation analysis (policy inactive = dynamics mismatch)
        state_analysis = self._analyze_state_visitation(state_log)
        if state_analysis["stationary_pct"] > 0.5:
            causes.append(FailureCause.DYNAMICS_MISMATCH)
            evidence["stationary_states_pct"] = state_analysis["stationary_pct"]
            fixes.append("Policy is inactive — unfamiliar dynamics. "
                        "Recommend few-shot fine-tuning with 5000-10000 steps")

        # 4. Training diversity
        compat_score = compatibility_report.overall_score
        if compat_score < 0.5:
            causes.append(FailureCause.TRAINING_DIVERSITY_INSUFFICIENT)
            evidence["compatibility_score"] = compat_score
            evidence["nearest_train_asset"] = compatibility_report.nearest_train_asset
            fixes.append(f"Retrain generalist with assets closer to target. "
                        f"Nearest: {compatibility_report.nearest_train_asset}")

        # 5. Timescale mismatch
        if compatibility_report.dimension_scores.get("timescale", 1.0) < 0.5:
            causes.append(FailureCause.TIMESCALE_MISMATCH)
            evidence["timescale_score"] = compatibility_report.dimension_scores["timescale"]
            fixes.append("Target operates at different timescale. "
                        "Consider temporal adapter or re-discretization")

        # 6. Cost performance check
        cost = eval_kpis.get("cost_total", 1.0)
        if cost > 1.2:
            evidence["cost_ratio"] = cost
            if FailureCause.DYNAMICS_MISMATCH not in causes:
                causes.append(FailureCause.REWARD_SCALE_MISMATCH)
                fixes.append("Reward scale may differ. Consider reward normalization "
                           "or reward adapter for target environment")

        primary = causes[0] if causes else FailureCause.DYNAMICS_MISMATCH
        secondary = causes[1:] if len(causes) > 1 else []

        # Estimate effort and budget
        if primary in (FailureCause.ACTION_SPACE_MISMATCH, FailureCause.TIMESCALE_MISMATCH):
            effort, budget = "low", 0
        elif primary == FailureCause.CONSTRAINT_VIOLATION:
            effort, budget = "low", 2000
        elif primary == FailureCause.DYNAMICS_MISMATCH:
            effort, budget = "medium", 10000
        elif primary == FailureCause.TRAINING_DIVERSITY_INSUFFICIENT:
            effort, budget = "high", 50000
        else:
            effort, budget = "medium", 5000

        return DiagnosisResult(
            primary_cause=primary, secondary_causes=secondary,
            evidence=evidence, recommended_fixes=fixes,
            estimated_fix_effort=effort, retrain_budget=budget,
        )

    def _analyze_actions(self, actions, descriptor):
        flat = actions.flatten()
        oob = np.mean((flat < descriptor.action_min) | (flat > descriptor.action_max))
        return {"out_of_bounds_pct": float(oob), "mean": float(np.mean(flat)),
                "std": float(np.std(flat)), "min": float(np.min(flat)),
                "max": float(np.max(flat))}

    def _analyze_state_visitation(self, states):
        if len(states) < 2:
            return {"stationary_pct": 0.0}
        diffs = np.diff(states, axis=0)
        stationary = np.mean(np.abs(diffs) < 1e-6)
        return {"stationary_pct": float(stationary)}

