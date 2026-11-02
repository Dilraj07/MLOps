import os

import pytest

from src.assets.manager import extract_scenario_descriptors
from src.assets.schema import AssetDescriptor


def test_asset_descriptor_validation():
    d = AssetDescriptor(
        asset_id="test_bat",
        family="electrical_storage",
        capacity=15.0,
        power_limit=7.5,
        efficiency=0.92
    )
    assert d.validate() is True
    assert d.to_dict()["capacity"] == 15.0

def test_descriptor_yaml_roundtrip(tmp_path):
    d = AssetDescriptor(
        asset_id="flow_battery_50",
        family="flow_battery",
        capacity=50.0,
        power_limit=25.0,
        efficiency=0.88,
        notes="Vanadium redox flow battery"
    )
    p = str(tmp_path / "flow_battery.yaml")
    d.save_yaml(p)
    assert os.path.exists(p)

    loaded = AssetDescriptor.load_yaml(p)
    assert loaded.asset_id == "flow_battery_50"
    assert loaded.family == "flow_battery"
    assert loaded.capacity == 50.0
    assert loaded.validate() is True

def test_unseen_dummy_asset_onboarding():
    """Verify Section 3.9 requirement: dummy new asset flows through pipeline with no code change."""
    dummy_yaml = "configs/descriptors/unseen_supercapacitor_buffer.yaml"
    assert os.path.exists(dummy_yaml)
    desc = AssetDescriptor.load_yaml(dummy_yaml)
    assert desc.validate() is True
    assert desc.family == "supercapacitor_buffer"
    assert desc.power_limit == 15.0


def test_all_registered_descriptors_valid():
    """Verify all fleet descriptors in configs/descriptors/ load and validate successfully."""
    desc_dir = "configs/descriptors"
    assert os.path.exists(desc_dir)
    yaml_files = [f for f in os.listdir(desc_dir) if f.endswith((".yaml", ".yml"))]
    assert len(yaml_files) >= 8, f"Expected at least 8 descriptors, found {len(yaml_files)}"
    for yf in yaml_files:
        d = AssetDescriptor.load_yaml(os.path.join(desc_dir, yf))
        assert d.validate() is True
        assert len(d.to_vector()) == 9

def test_descriptor_to_vector():
    """Verify descriptor-to-vector conversion for policy conditioning (L2 zero-shot transfer).
    The vector must be fixed-length (9), numeric, and omit the family name."""
    d = AssetDescriptor(
        asset_id="test_battery",
        family="electrical_storage",
        capacity=10.0,
        power_limit=5.0,
        efficiency=0.92,
        action_min=-1.0,
        action_max=1.0,
        service_requirement=None,
        deadline=None,
        response_time="fast",
        reversible=True
    )
    vec = d.to_vector()
    assert len(vec) == 9, f"Expected length 9, got {len(vec)}"
    assert all(isinstance(v, (int, float)) for v in vec), "All vector elements must be numeric"
    # Verify specific values
    assert vec[0] == 10.0  # capacity
    assert vec[1] == 5.0   # power_limit
    assert vec[2] == 0.92  # efficiency
    assert vec[5] == 0.0   # service_requirement (None -> 0.0)
    assert vec[6] == -1.0  # deadline (None -> -1.0)
    assert vec[7] == 0.0   # response_time fast -> 0.0
    assert vec[8] == 1.0   # reversible True -> 1.0

def test_descriptor_expanded_fields():
    """Verify new descriptor fields: deadline, response_time, reversible.
    These enable the policy to distinguish asset physics without knowing the family."""
    ev = AssetDescriptor(
        asset_id="ev_charger_test",
        family="electric_vehicle_storage",
        capacity=60.0,
        power_limit=7.4,
        efficiency=0.95,
        action_min=0.0,
        action_max=1.0,
        service_requirement=0.85,
        deadline=7.0,
        response_time="fast",
        reversible=False
    )
    assert ev.validate() is True
    assert ev.deadline == 7.0
    assert ev.response_time == "fast"
    assert ev.reversible is False

    vec = ev.to_vector()
    assert vec[6] == 7.0   # deadline
    assert vec[8] == 0.0   # reversible=False -> 0.0

    # Thermal storage: slow, reversible, no deadline
    thermal = AssetDescriptor(
        asset_id="thermal_test",
        family="cooling_storage",
        capacity=20.0,
        power_limit=8.0,
        efficiency=0.85,
        response_time="slow",
        reversible=True
    )
    assert thermal.validate() is True
    tvec = thermal.to_vector()
    assert tvec[7] == 1.0  # response_time slow -> 1.0
    assert tvec[8] == 1.0  # reversible True -> 1.0
    assert tvec[6] == -1.0 # no deadline -> -1.0

    # YAML roundtrip preserves new fields
    import os as _os
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False, dir="configs/descriptors") as f:
        path = f.name
    try:
        ev.save_yaml(path)
        loaded = AssetDescriptor.load_yaml(path)
        assert loaded.deadline == 7.0
        assert loaded.response_time == "fast"
        assert loaded.reversible is False
        assert loaded.to_vector() == ev.to_vector()
    finally:
        _os.unlink(path)

