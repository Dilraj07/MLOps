"""Tests for Multi-Building District Grid Interconnect & Feeder Coordinator."""
import numpy as np
import pytest

from src.assets.schema import AssetDescriptor
from src.envs.district_coordinator import (
    BuildingNode,
    DistrictGridCoordinator,
)


@pytest.fixture
def sample_district():
    bat_desc = AssetDescriptor(
        asset_id="bess_10kw", family="electrical_storage",
        capacity=14.0, power_limit=5.0, efficiency=0.95,
        action_min=-1.0, action_max=1.0, reversible=True
    )
    ev_desc = AssetDescriptor(
        asset_id="ev_11kw", family="electric_vehicle_storage",
        capacity=60.0, power_limit=11.0, efficiency=0.92,
        action_min=0.0, action_max=1.0, reversible=False
    )
    chiller_desc = AssetDescriptor(
        asset_id="chiller_20kw", family="cooling_device",
        capacity=40.0, power_limit=20.0, efficiency=0.85,
        action_min=0.0, action_max=1.0, reversible=False
    )

    b1 = BuildingNode(
        building_id="bldg_1", building_type="residential",
        descriptors=[bat_desc],
        base_load_profile=[3.0] * 24,
        pv_generation_profile=[5.0 if 10 <= h <= 15 else 0.0 for h in range(24)],
        priority_weight=1.0,
    )
    b2 = BuildingNode(
        building_id="bldg_2", building_type="commercial",
        descriptors=[chiller_desc],
        base_load_profile=[15.0 if 8 <= h <= 18 else 3.0 for h in range(24)],
        priority_weight=1.2,
    )
    b3 = BuildingNode(
        building_id="bldg_3", building_type="ev_depot",
        descriptors=[ev_desc],
        base_load_profile=[2.0] * 24,
        priority_weight=1.5,
    )

    return DistrictGridCoordinator([b1, b2, b3], feeder_capacity_kw=25.0)


def test_district_dispatch_under_feeder_limit(sample_district):
    # Test during unconstrained night hour (hour 2)
    res = sample_district.dispatch_timestep(2)
    assert res.hour == 2
    assert res.coordinated_demand_kw <= sample_district.feeder_capacity_kw
    assert res.voltage_stability_pu >= 0.95


def test_district_curtailment_enforced_when_exceeding_capacity(sample_district):
    # Force heavy actions exceeding 25 kW feeder limit
    # b1 base (3) + b2 base (15) + chiller (20) + ev (11) = 49 kW
    forced_actions = {"bldg_1": 1.0, "bldg_2": 1.0, "bldg_3": 1.0}
    res = sample_district.dispatch_timestep(14, forced_actions)

    assert res.uncoordinated_demand_kw > sample_district.feeder_capacity_kw
    assert res.is_constrained is True
    assert res.curtailment_kw > 0.0
    # Coordinated total must not exceed the feeder limit
    assert res.coordinated_demand_kw <= sample_district.feeder_capacity_kw + 0.01


def test_district_simulate_24h_cycle(sample_district):
    results = sample_district.simulate_24h_cycle()
    assert len(results) == 24
    for r in results:
        assert r.coordinated_demand_kw <= sample_district.feeder_capacity_kw + 0.01
        assert r.voltage_stability_pu > 0.90
        assert r.district_cost_inr >= 0.0


def test_district_priority_and_consistent_inelastic_cap():
    """Higher-priority buildings keep more flexible headroom, and inelastic overload stays summed."""
    desc = AssetDescriptor(
        asset_id="ev_10kw", family="electric_vehicle_storage",
        capacity=50.0, power_limit=10.0, efficiency=0.92,
        action_min=0.0, action_max=1.0, reversible=False,
    )
    low_p = BuildingNode("b_low", "residential", [desc], [2.0] * 24, priority_weight=1.0)
    high_p = BuildingNode("b_high", "ev_depot", [desc], [2.0] * 24, priority_weight=3.0)
    coord = DistrictGridCoordinator([low_p, high_p], feeder_capacity_kw=14.0)
    res = coord.dispatch_timestep(14, {"b_low": 1.0, "b_high": 1.0})
    assert res.building_dispatches["b_high"]["coordinated_net_kw"] > res.building_dispatches["b_low"]["coordinated_net_kw"]

    # Inelastic overload case (base load 20 kW > 14 kW cap)
    over = DistrictGridCoordinator(
        [BuildingNode("b1", "commercial", [], [10.0] * 24), BuildingNode("b2", "commercial", [], [10.0] * 24)],
        feeder_capacity_kw=14.0,
    )
    res_over = over.dispatch_timestep(12)
    sum_b = sum(d["coordinated_net_kw"] for d in res_over.building_dispatches.values())
    assert sum_b == pytest.approx(res_over.coordinated_demand_kw, abs=0.05)
