"""Tests for the compatibility assessment system."""
import pytest

from src.assets.schema import AssetDescriptor
from src.compatibility.checker import CompatibilityChecker, TransferVerdict
from src.compatibility.metrics import action_space_overlap, cosine_similarity, euclidean_distance
from src.compatibility.report import format_report


@pytest.fixture
def training_descriptors():
    return [
        AssetDescriptor(asset_id="battery_10kwh", family="electrical_storage",
                        capacity=10.0, power_limit=5.0, efficiency=0.95,
                        action_min=-1.0, action_max=1.0, response_time="fast",
                        reversible=True),
        AssetDescriptor(asset_id="chiller_50kw", family="cooling_device",
                        capacity=50.0, power_limit=50.0, efficiency=0.85,
                        action_min=0.0, action_max=1.0, response_time="medium",
                        reversible=False),
        AssetDescriptor(asset_id="ev_charger_7kw", family="electric_vehicle_storage",
                        capacity=60.0, power_limit=7.0, efficiency=0.90,
                        action_min=0.0, action_max=1.0, service_requirement=0.85,
                        deadline=7.0, response_time="fast", reversible=False),
    ]


def test_compatible_asset_gets_high_score(training_descriptors):
    """An asset similar to training should score high."""
    checker = CompatibilityChecker(training_descriptors)
    target = AssetDescriptor(asset_id="battery_20kwh", family="electrical_storage",
                             capacity=20.0, power_limit=10.0, efficiency=0.92,
                             action_min=-1.0, action_max=1.0, response_time="fast",
                             reversible=True)
    report = checker.assess(target)
    assert report.overall_score > 0.6
    assert report.verdict in (TransferVerdict.DIRECT_TRANSFER, TransferVerdict.ADAPTER_NEEDED)


def test_unseen_family_gets_lower_score(training_descriptors):
    """A completely unseen family should score lower."""
    checker = CompatibilityChecker(training_descriptors)
    target = AssetDescriptor(asset_id="supercap_buffer", family="supercapacitor_buffer",
                             capacity=1.0, power_limit=100.0, efficiency=0.98,
                             action_min=-1.0, action_max=1.0, response_time="fast",
                             reversible=True)
    report = checker.assess(target)
    # Supercapacitor is in the storage family group so observation compat = 0.7
    assert report.overall_score > 0.3  # Not rejected
    assert report.nearest_train_asset != ""


def test_incompatible_action_space_warns(training_descriptors):
    """Action space mismatch should generate warnings."""
    checker = CompatibilityChecker(training_descriptors)
    target = AssetDescriptor(asset_id="weird_asset", family="deferrable_load",
                             capacity=5.0, power_limit=2.0, efficiency=0.80,
                             action_min=0.0, action_max=10.0, response_time="slow",
                             reversible=False)
    report = checker.assess(target)
    assert report.dimension_scores["action_space"] < 0.5
    assert len(report.warnings) > 0


def test_report_formatting(training_descriptors):
    checker = CompatibilityChecker(training_descriptors)
    target = AssetDescriptor(asset_id="test_asset", family="electrical_storage",
                             capacity=10.0, power_limit=5.0, efficiency=0.90,
                             response_time="fast", reversible=True)
    report = checker.assess(target)
    text = format_report(report)
    assert "test_asset" in text
    assert "Verdict" in text


def test_distance_metrics():
    d1 = AssetDescriptor(asset_id="a", family="electrical_storage",
                         capacity=10.0, power_limit=5.0, efficiency=0.90)
    d2 = AssetDescriptor(asset_id="b", family="electrical_storage",
                         capacity=10.0, power_limit=5.0, efficiency=0.90)
    assert euclidean_distance(d1, d2) == 0.0
    assert cosine_similarity(d1, d2) == pytest.approx(1.0, abs=0.01)

    d3 = AssetDescriptor(asset_id="c", family="cooling_device",
                         capacity=50.0, power_limit=50.0, efficiency=0.80)
    assert euclidean_distance(d1, d3) > 0
    assert action_space_overlap(d1, d3) > 0  # Both include [0, 1] overlap


def test_compatibility_report_to_dict(training_descriptors):
    """Verify serialization to dictionary for API and UI rendering."""
    checker = CompatibilityChecker(training_descriptors)
    target = AssetDescriptor(asset_id="test_bat", family="electrical_storage",
                             capacity=15.0, power_limit=5.0, efficiency=0.92)
    report = checker.assess(target)
    d = report.to_dict()
    assert d["target_asset_id"] == "test_bat"
    assert "verdict" in d
    assert "overall_score" in d
    assert "dimension_scores" in d
    assert "predicted_transfer_gap" in d
    assert "confidence_score" in d


def test_cross_family_hierarchical_scoring(training_descriptors):
    """Test hierarchical distance: related families score higher than completely disjoint families."""
    checker = CompatibilityChecker(training_descriptors)
    # Electric mobility is in the electric_mobility group, allied to storage
    ev = AssetDescriptor(asset_id="ev_fleet", family="electric_vehicle_storage",
                         capacity=50.0, power_limit=11.0, efficiency=0.92)
    ev_report = checker.assess(ev)

    # Deferrable load is far from electrical storage
    wash = AssetDescriptor(asset_id="washer", family="washing_machine",
                            capacity=2.5, power_limit=2.0, efficiency=0.85,
                            action_min=0.0, action_max=1.0, response_time="slow",
                            reversible=False)
    wash_report = checker.assess(wash)

    assert ev_report.dimension_scores["observation"] > wash_report.dimension_scores["observation"]


def test_physical_deadline_infeasibility_warning(training_descriptors):
    """Verify warning when target has unreachable deadline given power limit."""
    checker = CompatibilityChecker(training_descriptors)
    # Needs 50 kWh in 1 hour with only 5 kW charger -> impossible!
    impossible_ev = AssetDescriptor(asset_id="impossible_ev", family="electric_vehicle_storage",
                                    capacity=60.0, power_limit=5.0, efficiency=0.90,
                                    service_requirement=0.85, deadline=1.0)
    report = checker.assess(impossible_ev)
    assert any("Physical infeasibility" in w for w in report.warnings)
    assert any("Optimize asset hardware" in r for r in report.recommendations)


def test_dynamics_similarity_handles_capacity_scaling(training_descriptors):
    """Normalized dynamics distance should not collapse to ~0 solely due to kWh capacity scale."""
    checker = CompatibilityChecker(training_descriptors)
    large_bat = AssetDescriptor(
        asset_id="large_battery_100kwh",
        family="electrical_storage",
        capacity=100.0,
        power_limit=20.0,
        efficiency=0.95,
        action_min=-1.0,
        action_max=1.0,
        response_time="fast",
        reversible=True,
    )
    report = checker.assess(large_bat)
    assert report.dimension_scores["dynamics"] > 0.15

