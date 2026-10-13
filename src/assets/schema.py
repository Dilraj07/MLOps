"""
Asset descriptor module for generic, asset-conditioned RL controller onboarding.
"""
from typing import Dict, Any, Optional
import os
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
            "notes": self.notes,
        }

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
        """Validate physical physical plausibility."""
        assert len(self.asset_id) > 0, "asset_id cannot be empty"
        assert self.capacity >= 0.0, "capacity must be non-negative"
        assert self.power_limit >= 0.0, "power_limit must be non-negative"
        assert 0.0 < self.efficiency <= 1.0, "efficiency must be in (0, 1]"
        assert self.action_min <= self.action_max, "action_min must be <= action_max"
        return True
