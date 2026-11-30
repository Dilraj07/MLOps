"""
Multi-Building District Grid Interconnect & Feeder Coordinator.
Coordinates heterogeneous building assets across multi-feeder microgrids
under dynamic substation and distribution transformer limits.
Strictly simulation only — no live grid actuation.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.assets.schema import AssetDescriptor


@dataclass
class BuildingNode:
    """A building node in the microgrid district network."""
    building_id: str
    building_type: str  # residential, commercial, ev_depot, agricultural
    descriptors: List[AssetDescriptor]
    base_load_profile: List[float]  # 24-hour profile in kW
    pv_generation_profile: List[float] = field(default_factory=list)  # 24-hour PV in kW
    priority_weight: float = 1.0  # priority for constraint allocation


@dataclass
class DistrictCoordinationResult:
    """Timestep coordination dispatch across all microgrid buildings."""
    hour: int
    uncoordinated_demand_kw: float
    coordinated_demand_kw: float
    feeder_capacity_kw: float
    curtailment_kw: float
    is_constrained: bool
    building_dispatches: Dict[str, Dict[str, float]]
    voltage_stability_pu: float
    carbon_emissions_kg: float
    district_cost_inr: float


class DistrictGridCoordinator:
    """
    District Grid Coordinator optimizing power flow across multiple interconnected buildings.
    Enforces distribution transformer limits and feeder safety projections.
    """

    def __init__(self, buildings: List[BuildingNode],
                 feeder_capacity_kw: float = 55.0,
                 grid_resistance_ohms: float = 0.05,
                 nominal_voltage_v: float = 400.0):
        self.buildings = buildings
        self.feeder_capacity_kw = float(feeder_capacity_kw)
        self.grid_resistance = float(grid_resistance_ohms)
        self.nominal_voltage = float(nominal_voltage_v)

    def dispatch_timestep(self, hour: int,
                          requested_actions: Optional[Dict[str, float]] = None) -> DistrictCoordinationResult:
        """
        Coordinate all buildings for a given simulation hour of the day.
        """
        hr_idx = hour % 24
        price_per_kwh = self._get_tariff(hr_idx)
        carbon_factor_kg_per_kwh = 0.72  # Typical Indian Grid carbon intensity factor

        building_demands = {}
        total_unconstrained = 0.0

        for b in self.buildings:
            base = b.base_load_profile[hr_idx] if hr_idx < len(b.base_load_profile) else 2.5
            pv = b.pv_generation_profile[hr_idx] if hr_idx < len(b.pv_generation_profile) else 0.0
            net_building = base - pv

            # Process requested asset actions
            asset_power = 0.0
            if requested_actions and b.building_id in requested_actions:
                act = requested_actions[b.building_id]
                for desc in b.descriptors:
                    asset_power += act * desc.power_limit
            else:
                # Default heuristic dispatch based on price
                for desc in b.descriptors:
                    if price_per_kwh < 0.12:
                        asset_power += desc.power_limit * 0.75  # charge/run off-peak
                    elif price_per_kwh > 0.22 and desc.reversible:
                        asset_power -= desc.power_limit * 0.75  # discharge peak

            requested_total = net_building + asset_power
            building_demands[b.building_id] = {
                "base_kw": round(base, 2),
                "pv_kw": round(pv, 2),
                "requested_asset_kw": round(asset_power, 2),
                "unconstrained_net_kw": round(requested_total, 2),
                "priority": b.priority_weight,
            }
            total_unconstrained += max(0.0, requested_total)

        # Apply Feeder Headroom Safety Projection
        total_inelastic_net = sum(max(0.0, d["base_kw"] - d["pv_kw"]) for d in building_demands.values())
        total_flexible_requested = sum(max(0.0, d["requested_asset_kw"]) for d in building_demands.values())
        is_constrained = total_unconstrained > self.feeder_capacity_kw

        headroom_kw = max(0.0, self.feeder_capacity_kw - total_inelastic_net)
        curtailment_kw = 0.0
        allocated_flexible: Dict[str, float] = {}

        if is_constrained:
            curtailment_kw = total_unconstrained - self.feeder_capacity_kw
            # Priority-weighted allocation of available headroom across flexible loads
            flex_bids = {
                b_id: d["requested_asset_kw"]
                for b_id, d in building_demands.items()
                if d["requested_asset_kw"] > 0
            }
            remaining_headroom = headroom_kw
            active = dict(flex_bids)
            while active and remaining_headroom > 1e-9:
                weighted_sum = sum(max(0.01, building_demands[b]["priority"]) * req for b, req in active.items())
                if weighted_sum <= 0:
                    break
                next_active = {}
                used = 0.0
                for b, req in active.items():
                    share = remaining_headroom * (max(0.01, building_demands[b]["priority"]) * req / weighted_sum)
                    if share >= req:
                        allocated_flexible[b] = req
                        used += req
                    else:
                        allocated_flexible[b] = share
                        next_active[b] = req
                if len(next_active) == len(active):
                    break
                remaining_headroom = max(0.0, remaining_headroom - used)
                active = next_active

        total_coordinated = 0.0
        for b_id, d in building_demands.items():
            net_inelastic = max(0.0, d["base_kw"] - d["pv_kw"])
            if is_constrained:
                if d["requested_asset_kw"] > 0:
                    adjusted_asset = allocated_flexible.get(b_id, 0.0)
                else:
                    # Discharging batteries actually relieves the feeder
                    adjusted_asset = d["requested_asset_kw"]
                final_net = max(0.0, net_inelastic + adjusted_asset)
            else:
                final_net = max(0.0, d["unconstrained_net_kw"])

            d["coordinated_net_kw"] = round(final_net, 2)
            total_coordinated += final_net

        # Enforce strict feeder cap boundary and keep per-building dispatches consistent
        if total_coordinated > self.feeder_capacity_kw and total_coordinated > 0:
            excess = total_coordinated - self.feeder_capacity_kw
            scale = self.feeder_capacity_kw / total_coordinated
            for d in building_demands.values():
                d["coordinated_net_kw"] = round(d["coordinated_net_kw"] * scale, 2)
            total_coordinated = self.feeder_capacity_kw
            curtailment_kw += excess

        # Voltage stability calculation: V_pu = 1.0 - (I * R / V_nom)
        feeder_current_a = (total_coordinated * 1000.0) / (np.sqrt(3) * self.nominal_voltage)
        voltage_drop = feeder_current_a * self.grid_resistance
        voltage_stability_pu = round(float(1.0 - (voltage_drop / self.nominal_voltage)), 4)

        district_cost = total_coordinated * price_per_kwh * 83.0  # Converted to INR (1 USD ~ 83 INR)
        carbon_emissions = total_coordinated * carbon_factor_kg_per_kwh

        return DistrictCoordinationResult(
            hour=hr_idx,
            uncoordinated_demand_kw=round(total_unconstrained, 2),
            coordinated_demand_kw=round(total_coordinated, 2),
            feeder_capacity_kw=self.feeder_capacity_kw,
            curtailment_kw=round(curtailment_kw, 2),
            is_constrained=is_constrained,
            building_dispatches=building_demands,
            voltage_stability_pu=voltage_stability_pu,
            carbon_emissions_kg=round(carbon_emissions, 2),
            district_cost_inr=round(district_cost, 2),
        )

    def simulate_24h_cycle(self) -> List[DistrictCoordinationResult]:
        """Simulate a complete 24-hour coordination cycle across all microgrid nodes."""
        results = []
        for h in range(24):
            res = self.dispatch_timestep(h)
            results.append(res)
        return results

    def _get_tariff(self, hour: int) -> float:
        """Time-of-Day Tariff (USD/kWh)."""
        if 6 <= hour <= 9 or 17 <= hour <= 21:
            return 0.28  # Peak
        elif 10 <= hour <= 16:
            return 0.14  # Solar hours
        return 0.07  # Night off-peak
