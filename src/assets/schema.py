"""
Asset descriptor module for generic, asset-conditioned RL controller onboarding.
Descriptor fields are designed to carry enough physics for zero-shot transfer (L2)
without revealing the asset family name to the policy.
"""
import os
from typing import Any, Dict, Optional

import yaml


class AssetDescriptor:
    """
    Standardized physical metadata descriptor for a flexible energy asset.
    Allows asset-conditioned policies to consume hardware parameters
    without hardcoding observation schemas.
    """
    def __init__(
        self,
        asset_id: str,
        family: str,
        capacity: float,
        power_limit: float,
        efficiency: float = 0.90,
        action_type: str = "continuous",
        action_min: float = -1.0,
        action_max: float = 1.0,
        service_requirement: Optional[float] = None,
        deadline: Optional[float] = None,
        response_time: str = "fast",
        reversible: bool = True,
        notes: str = ""
    ):
        self.asset_id = asset_id
        self.family = family  # e.g., electrical_storage, thermal_storage, ev_charger, cooling_device
        self.capacity = float(capacity)
        self.power_limit = float(power_limit)
        self.efficiency = float(efficiency)
        self.action_type = action_type
        self.action_min = float(action_min)
        self.action_max = float(action_max)
        self.service_requirement = float(service_requirement) if service_requirement is not None else None
        self.deadline = float(deadline) if deadline is not None else None  # e.g., EV departure hour
        self.response_time = response_time  # 'fast' (battery), 'medium', 'slow' (thermal)
        self.reversible = reversible  # Can asset both charge and discharge?
        self.notes = notes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "family": self.family,
            "capacity": self.capacity,
            "power_limit": self.power_limit,
            "efficiency": self.efficiency,
            "action_type": self.action_type,
            "action_min": self.action_min,
            "action_max": self.action_max,
            "service_requirement": self.service_requirement,
            "deadline": self.deadline,
            "response_time": self.response_time,
            "reversible": self.reversible,
            "notes": self.notes,
        }

    def to_vector(self) -> list:
        """Convert descriptor to a fixed-length numeric vector for policy conditioning.
        This is concatenated with the observation to enable zero-shot transfer (L2).
        The vector intentionally omits family name so the policy cannot memorize families."""
        return [
            self.capacity,
            self.power_limit,
            self.efficiency,
            self.action_min,
            self.action_max,
            self.service_requirement if self.service_requirement is not None else 0.0,
            self.deadline if self.deadline is not None else -1.0,
            {"fast": 0.0, "medium": 0.5, "slow": 1.0}.get(self.response_time, 0.0),
            1.0 if self.reversible else 0.0,
        ]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AssetDescriptor":
        return cls(
            asset_id=data.get("asset_id", "unknown_asset"),
            family=data.get("family", "electrical_storage"),
            capacity=data.get("capacity", 10.0),
            power_limit=data.get("power_limit", 5.0),
            efficiency=data.get("efficiency", 0.90),
            action_type=data.get("action_type", "continuous"),
            action_min=data.get("action_min", -1.0),
            action_max=data.get("action_max", 1.0),
            service_requirement=data.get("service_requirement"),
            deadline=data.get("deadline"),
            response_time=data.get("response_time", "fast"),
            reversible=data.get("reversible", True),
            notes=data.get("notes", "")
        )

    def save_yaml(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load_yaml(cls, path: str) -> "AssetDescriptor":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    def validate(self) -> bool:
        """Validate physical plausibility of descriptor fields."""
        assert len(self.asset_id) > 0, "asset_id cannot be empty"
        assert self.capacity >= 0.0, "capacity must be non-negative"
        assert self.power_limit >= 0.0, "power_limit must be non-negative"
        assert 0.0 < self.efficiency <= 1.0, "efficiency must be in (0, 1]"
        assert self.action_min <= self.action_max, "action_min must be <= action_max"
        assert self.response_time in ("fast", "medium", "slow"), "response_time must be fast/medium/slow"
        assert isinstance(self.reversible, bool), "reversible must be boolean"
        vec = self.to_vector()
        assert len(vec) == 9, f"descriptor vector must be length 9, got {len(vec)}"
        return True
