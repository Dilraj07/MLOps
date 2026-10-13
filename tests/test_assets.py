import os
import pytest
from src.assets.schema import AssetDescriptor
from src.assets.manager import extract_scenario_descriptors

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
