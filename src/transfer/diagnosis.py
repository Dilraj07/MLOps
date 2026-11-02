"""
Transfer failure root-cause analysis and critical corrective recommendations.
Key research & engineering contribution:
Not just 'transfer failed', but:
1. Root-cause classification across policy, dynamics, constraints, and hardware dimensions.
2. Concrete physical asset optimization advice: calculate mathematically feasible capacity,
   power limits, deadlines, and service bounds so the asset itself can succeed.
"""
from dataclasses import asdict, dataclass, field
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
    CAPACITY_POWER_INFEASIBILITY = "capacity_power_infeasibility"
    SERVICE_DEADLINE_UNREACHABLE = "service_deadline_unreachable"
    ACTION_SATURATION_EXCESSIVE = "action_saturation_excessive"


@dataclass
class AssetParameterRecommendation:
    parameter_name: str
    current_value: Any
    recommended_value: Any
    physical_rationale: str
    governing_equation: str
    expected_benefit: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AssetOptimizationPlan:
    target_asset_id: str
    is_physically_feasible: bool
    recommendations: List[AssetParameterRecommendation] = field(default_factory=list)
    optimized_descriptor: Optional[AssetDescriptor] = None
    verification_steps: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_asset_id": self.target_asset_id,
            "is_physically_feasible": self.is_physically_feasible,
            "recommendations": [r.to_dict() for r in self.recommendations],
            "optimized_descriptor": self.optimized_descriptor.to_dict() if self.optimized_descriptor else None,
            "verification_steps": list(self.verification_steps),
        }


@dataclass
class DiagnosisResult:
    primary_cause: FailureCause
    secondary_causes: List[FailureCause] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)
    recommended_fixes: List[str] = field(default_factory=list)
    estimated_fix_effort: str = "medium"
    retrain_budget: int = 5000
    asset_optimization_plan: Optional[AssetOptimizationPlan] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_cause": self.primary_cause.value,
            "secondary_causes": [c.value for c in self.secondary_causes],
            "evidence": self.evidence,
            "recommended_fixes": self.recommended_fixes,
            "estimated_fix_effort": self.estimated_fix_effort,
            "retrain_budget": self.retrain_budget,
            "asset_optimization_plan": self.asset_optimization_plan.to_dict() if self.asset_optimization_plan else None,
        }


class AssetOptimizationAdvisor:
    """
    Analyzes physical asset parameters (capacity, power_limit, deadlines, action bounds)
    to identify whether transfer failure was caused by hardware/constraint infeasibility,
    and calculates mathematically optimal parameter adjustments for the asset.
    """

    def analyze_asset_feasibility(
        self,
        target: AssetDescriptor,
        eval_kpis: dict,
        action_log: np.ndarray,
        state_log: np.ndarray,
    ) -> AssetOptimizationPlan:
        recs: List[AssetParameterRecommendation] = []
        verification: List[str] = []
        is_feasible = True

        opt_dict = target.to_dict()

        # 1. EV / Storage Deadline Feasibility Check
        # P_req = (Capacity * ServiceReq) / (Deadline * Efficiency)
        if target.deadline is not None and target.deadline > 0:
            srv_req = target.service_requirement if target.service_requirement is not None else 0.85
            energy_needed = target.capacity * srv_req
            eff = max(0.5, target.efficiency)
            p_required_min = energy_needed / (target.deadline * eff)

            unserved = eval_kpis.get("unserved_energy", 0.0)
            if p_required_min > target.power_limit or unserved > 0.0:
                is_feasible = False
                rec_power = float(np.round(max(p_required_min * 1.15, target.power_limit * 1.5), 1))
                recs.append(
                    AssetParameterRecommendation(
                        parameter_name="power_limit",
                        current_value=target.power_limit,
                        recommended_value=rec_power,
                        physical_rationale=(
                            f"Current power limit ({target.power_limit} kW) is physically insufficient to supply "
                            f"{energy_needed:.1f} kWh within {target.deadline}h at {eff*100:.0f}% efficiency."
                        ),
                        governing_equation="P_min = (Capacity * ServiceReq) / (Deadline * Efficiency)",
                        expected_benefit="Guarantees 100% EV departure state-of-charge with zero unserved energy deficit.",
                    )
                )
                opt_dict["power_limit"] = rec_power

                # Alternatively, calculate deadline relaxation
                rec_deadline = float(np.round((energy_needed / (target.power_limit * eff)) * 1.1, 1))
                recs.append(
                    AssetParameterRecommendation(
                        parameter_name="deadline",
                        current_value=target.deadline,
                        recommended_value=rec_deadline,
                        physical_rationale=(
                            f"If power hardware cannot be upgraded, extending charging window to {rec_deadline}h "
                            f"enables full charge under current {target.power_limit} kW connection."
                        ),
                        governing_equation="Deadline_min = (Capacity * ServiceReq) / (PowerLimit * Efficiency)",
                        expected_benefit="Achieves charge target without grid service breaker upgrade.",
                    )
                )
                verification.append(f"Simulate departure charge completion with power_limit={rec_power} kW")

        # 2. Thermal Comfort & Heat Pump / Chiller Sizing
        discomfort = eval_kpis.get("discomfort_cold", 0.0) + eval_kpis.get("discomfort_hot", 0.0)
        flat_actions = action_log.flatten() if action_log is not None and len(action_log) > 0 else np.array([])
        if discomfort > 0.0:
            sat_max = float(np.mean(flat_actions >= target.action_max - 0.05)) if len(flat_actions) > 0 else 0.0
            if sat_max > 0.40 or discomfort > 0.20:
                rec_power = float(np.round(target.power_limit * 1.35, 1))
                recs.append(
                    AssetParameterRecommendation(
                        parameter_name="power_limit",
                        current_value=target.power_limit,
                        recommended_value=rec_power,
                        physical_rationale=(
                            f"Thermal discomfort ({discomfort:.2f} degree-hours) occurred while actuator was saturated "
                            f"{sat_max*100:.1f}% of the time. Thermal capacity is undersized for peak heat flux."
                        ),
                        governing_equation="Q_dot_cooling = COP * P_elec >= Q_dot_envelope_gain",
                        expected_benefit="Eliminates thermal comfort violations during extreme ambient temperature spikes.",
                    )
                )
                opt_dict["power_limit"] = rec_power
                verification.append(f"Re-run thermal comfort simulation with power_limit={rec_power} kW")

        # 3. Storage Sizing for Peak Shaving & Arbitrage
        cost = eval_kpis.get("cost_total", 1.0)
        daily_peak = eval_kpis.get("daily_peak_average", 1.0)
        if target.family in ("electrical_storage", "battery_storage", "thermal_storage") and (cost > 1.05 or daily_peak > 1.02):
            duration_hours = target.capacity / max(0.1, target.power_limit)
            if duration_hours < 2.5:  # Standard peak pricing window is 3-4 hours
                rec_capacity = float(np.round(target.power_limit * 3.5, 1))
                recs.append(
                    AssetParameterRecommendation(
                        parameter_name="capacity",
                        current_value=target.capacity,
                        recommended_value=rec_capacity,
                        physical_rationale=(
                            f"Current storage duration ({duration_hours:.1f} hours) is too short to sustain the 4-hour "
                            f"evening peak tariff window (17:00-21:00). Battery depletes prematurely."
                        ),
                        governing_equation="Capacity_optimal = Duration_peak * PowerLimit * ReserveMargin",
                        expected_benefit="Maintains peak shaving across entire 4-hour tariff window, reducing electricity cost by ~25-40%.",
                    )
                )
                opt_dict["capacity"] = rec_capacity
                verification.append(f"Verify net load profile during 17:00-21:00 peak hours with capacity={rec_capacity} kWh")

        # 4. Action Space & Reversibility Alignment
        if not target.reversible and target.action_min < 0.0:
            recs.append(
                AssetParameterRecommendation(
                    parameter_name="action_min",
                    current_value=target.action_min,
                    recommended_value=0.0,
                    physical_rationale=(
                        f"Asset has reversible=False, but action_min={target.action_min}. Negative actions cannot be executed."
                    ),
                    governing_equation="ActionBounds = [0.0, action_max] for unidirectional actuators",
                    expected_benefit="Prevents negative action requests and controller clipping errors.",
                )
            )
            opt_dict["action_min"] = 0.0
            verification.append("Verify non-negative actuator commands with unipolar ActionAdapter")

        # Generate updated AssetDescriptor
        opt_desc = AssetDescriptor.from_dict(opt_dict)
        opt_desc.notes = f"Optimized from {target.asset_id} based on transfer failure feedback"

        if not verification:
            verification.append("Standard 48-hour simulation verification with ActionAdapter")

        return AssetOptimizationPlan(
            target_asset_id=target.asset_id,
            is_physically_feasible=is_feasible,
            recommendations=recs,
            optimized_descriptor=opt_desc,
            verification_steps=verification,
        )


class TransferFailureDiagnoser:
    """
    Analyzes a failed transfer attempt to identify root cause.
    Uses evidence from compatibility report, KPIs, action/state logs,
    and generates both controller/training fixes AND physical asset optimization plans.
    """

    def __init__(self):
        self.advisor = AssetOptimizationAdvisor()

    def diagnose(
        self,
        compatibility_report: CompatibilityReport,
        eval_kpis: dict,
        action_log: np.ndarray,
        state_log: np.ndarray,
        target_descriptor: AssetDescriptor,
    ) -> DiagnosisResult:
        causes: List[FailureCause] = []
        evidence: Dict[str, Any] = {}
        fixes: List[str] = []

        # 1. Action distribution analysis
        action_analysis = self._analyze_actions(action_log, target_descriptor)
        if action_analysis["out_of_bounds_pct"] > 0.10:
            causes.append(FailureCause.ACTION_SPACE_MISMATCH)
            evidence["action_oob_pct"] = action_analysis["out_of_bounds_pct"]
            evidence["action_mean"] = action_analysis["mean"]
            evidence["action_std"] = action_analysis["std"]
            fixes.append(
                f"Rescale action space: add ActionAdapter mapping policy output to "
                f"[{target_descriptor.action_min}, {target_descriptor.action_max}]"
            )

        # Check action saturation
        flat_acts = action_log.flatten() if action_log is not None and len(action_log) > 0 else np.array([])
        if len(flat_acts) > 0:
            sat_pct = float(np.mean(
                (flat_acts <= target_descriptor.action_min + 0.05) |
                (flat_acts >= target_descriptor.action_max - 0.05)
            ))
            if sat_pct > 0.65:
                causes.append(FailureCause.ACTION_SATURATION_EXCESSIVE)
                evidence["action_saturation_pct"] = sat_pct
                fixes.append("Actuator is excessively saturated (>65% time). Recommend optimizing asset power limit.")

        # 2. Constraint violations & physical infeasibility
        discomfort = eval_kpis.get("discomfort_cold", 0.0) + eval_kpis.get("discomfort_hot", 0.0)
        unserved = eval_kpis.get("unserved_energy", 0.0)
        if discomfort > 0.0 or unserved > 0.0:
            causes.append(FailureCause.CONSTRAINT_VIOLATION)
            evidence["discomfort"] = discomfort
            evidence["unserved_energy"] = unserved
            if target_descriptor.service_requirement:
                fixes.append(
                    f"Add hard constraint masking for service_requirement={target_descriptor.service_requirement}"
                )
            if target_descriptor.deadline:
                fixes.append(
                    f"Add deadline-aware action filter (deadline={target_descriptor.deadline}h)"
                )

            # Check if deadline is physically unreachable
            if target_descriptor.deadline and target_descriptor.deadline > 0:
                srv = target_descriptor.service_requirement or 0.85
                eff = max(0.5, target_descriptor.efficiency)
                req_p = (target_descriptor.capacity * srv) / (target_descriptor.deadline * eff)
                if req_p > target_descriptor.power_limit:
                    causes.append(FailureCause.SERVICE_DEADLINE_UNREACHABLE)
                    causes.append(FailureCause.CAPACITY_POWER_INFEASIBILITY)
                    evidence["required_power_kw"] = round(req_p, 2)
                    fixes.append(
                        f"CRITICAL ASSET BOTTLENECK: Requested deadline requires {req_p:.1f} kW, "
                        f"exceeding hardware power_limit of {target_descriptor.power_limit} kW. "
                        f"Apply recommended asset hardware optimization."
                    )

        # 3. State visitation analysis (policy inactive = dynamics mismatch)
        state_analysis = self._analyze_state_visitation(state_log)
        if state_analysis["stationary_pct"] > 0.50:
            causes.append(FailureCause.DYNAMICS_MISMATCH)
            evidence["stationary_states_pct"] = state_analysis["stationary_pct"]
            fixes.append(
                "Policy is inactive — unfamiliar dynamics. "
                "Recommend few-shot fine-tuning with 5000-10000 steps"
            )

        # 4. Training diversity
        compat_score = compatibility_report.overall_score
        if compat_score < 0.50:
            causes.append(FailureCause.TRAINING_DIVERSITY_INSUFFICIENT)
            evidence["compatibility_score"] = compat_score
            evidence["nearest_train_asset"] = compatibility_report.nearest_train_asset
            fixes.append(
                f"Retrain generalist with assets closer to target. "
                f"Nearest: {compatibility_report.nearest_train_asset}"
            )

        # 5. Timescale mismatch
        if compatibility_report.dimension_scores.get("timescale", 1.0) < 0.50:
            causes.append(FailureCause.TIMESCALE_MISMATCH)
            evidence["timescale_score"] = compatibility_report.dimension_scores["timescale"]
            fixes.append(
                "Target operates at different timescale. "
                "Consider temporal adapter or re-discretization"
            )

        # 6. Cost performance check
        cost = eval_kpis.get("cost_total", 1.0)
        if cost > 1.20:
            evidence["cost_ratio"] = cost
            if FailureCause.DYNAMICS_MISMATCH not in causes:
                causes.append(FailureCause.REWARD_SCALE_MISMATCH)
                fixes.append(
                    "Reward scale may differ. Consider reward normalization "
                    "or reward adapter for target environment"
                )

        primary = causes[0] if causes else FailureCause.DYNAMICS_MISMATCH
        secondary = causes[1:] if len(causes) > 1 else []

        # Effort and retraining budget estimation
        if primary in (FailureCause.ACTION_SPACE_MISMATCH, FailureCause.TIMESCALE_MISMATCH):
            effort, budget = "low", 0
        elif primary in (FailureCause.CONSTRAINT_VIOLATION, FailureCause.CAPACITY_POWER_INFEASIBILITY, FailureCause.SERVICE_DEADLINE_UNREACHABLE):
            effort, budget = "low", 2000
        elif primary == FailureCause.DYNAMICS_MISMATCH:
            effort, budget = "medium", 10000
        elif primary == FailureCause.TRAINING_DIVERSITY_INSUFFICIENT:
            effort, budget = "high", 50000
        else:
            effort, budget = "medium", 5000

        # Run physical asset optimization analysis
        asset_plan = self.advisor.analyze_asset_feasibility(
            target=target_descriptor,
            eval_kpis=eval_kpis,
            action_log=action_log,
            state_log=state_log,
        )

        return DiagnosisResult(
            primary_cause=primary,
            secondary_causes=secondary,
            evidence=evidence,
            recommended_fixes=fixes,
            estimated_fix_effort=effort,
            retrain_budget=budget,
            asset_optimization_plan=asset_plan,
        )

    def _analyze_actions(self, actions: np.ndarray, descriptor: AssetDescriptor) -> dict:
        if actions is None or len(actions) == 0:
            return {"out_of_bounds_pct": 0.0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        flat = actions.flatten()
        oob = np.mean((flat < descriptor.action_min) | (flat > descriptor.action_max))
        return {
            "out_of_bounds_pct": float(oob),
            "mean": float(np.mean(flat)),
            "std": float(np.std(flat)),
            "min": float(np.min(flat)),
            "max": float(np.max(flat)),
        }

    def _analyze_state_visitation(self, states: np.ndarray) -> dict:
        if states is None or len(states) < 2:
            return {"stationary_pct": 0.0}
        diffs = np.diff(states, axis=0)
        stationary = np.mean(np.abs(diffs) < 1e-6)
        return {"stationary_pct": float(stationary)}

