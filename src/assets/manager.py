"""
Asset Manager for extracting descriptors from CityLearn schemas and onboarding new assets.
"""
import json
import os
from typing import Dict, List, Optional

from src.assets.schema import AssetDescriptor
from src.rle.common import resolve_dataset_path


def extract_scenario_descriptors(scenario_or_path: str) -> List[AssetDescriptor]:
    """Parse scenario schema.json and extract standard AssetDescriptors for active controllable assets."""
    data_dir = resolve_dataset_path(scenario_or_path)
    schema_path = os.path.join(data_dir, "schema.json")
    if not os.path.exists(schema_path):
        return []

    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    descriptors = []
    buildings = schema.get("buildings", {})

    for b_name, b_meta in buildings.items():
        # 1. Electrical Storage (Battery)
        bat = b_meta.get("electrical_storage")
        if bat and isinstance(bat, dict):
            attrs = bat.get("attributes", {})
            cap = float(attrs.get("capacity", 10.0))
            eff = float(attrs.get("round_trip_efficiency", 0.90))
            descriptors.append(AssetDescriptor(
                asset_id=f"{b_name}_battery",
                family="electrical_storage",
                capacity=cap,
                power_limit=cap * 0.5,
                efficiency=eff,
                action_type="continuous",
                action_min=-1.0,
                action_max=1.0,
                response_time="fast",
                reversible=True,
                notes=f"Stationary battery for {b_name}"
            ))

        # 2. Cooling Storage (Thermal Tank)
        cs = b_meta.get("cooling_storage")
        if cs and isinstance(cs, dict):
            attrs = cs.get("attributes", {})
            cap = float(attrs.get("capacity", 20.0))
            descriptors.append(AssetDescriptor(
                asset_id=f"{b_name}_cooling_storage",
                family="cooling_storage",
                capacity=cap,
                power_limit=cap * 0.4,
                efficiency=0.85,
                action_type="continuous",
                action_min=-1.0,
                action_max=1.0,
                response_time="slow",
                reversible=True,
                notes=f"Chilled water thermal storage tank for {b_name}"
            ))

        # 3. Cooling Device (Heat pump)
        cd = b_meta.get("cooling_device")
        if cd and isinstance(cd, dict):
            attrs = cd.get("attributes", {})
            nom_power = float(attrs.get("nominal_power", 5.0))
            descriptors.append(AssetDescriptor(
                asset_id=f"{b_name}_heat_pump",
                family="cooling_device",
                capacity=nom_power,
                power_limit=nom_power,
                efficiency=0.95,
                action_type="continuous",
                action_min=0.0,
                action_max=1.0,
                response_time="medium",
                reversible=False,
                notes=f"Cooling heat pump for {b_name} (non-negative power fraction)"
            ))

    return descriptors

def generate_default_descriptors(out_dir: str = "configs/descriptors"):
    """Export standard sample descriptors and a dummy test asset for zero-shot testing."""
    os.makedirs(out_dir, exist_ok=True)

    defaults = [
        AssetDescriptor(
            asset_id="residential_battery_10kwh",
            family="electrical_storage",
            capacity=10.0,
            power_limit=5.0,
            efficiency=0.92,
            action_type="continuous",
            action_min=-1.0,
            action_max=1.0,
            response_time="fast",
            reversible=True,
            notes="Residential Lithium Iron Phosphate battery"
        ),
        AssetDescriptor(
            asset_id="commercial_chiller_50kw",
            family="cooling_device",
            capacity=50.0,
            power_limit=50.0,
            efficiency=0.94,
            action_type="continuous",
            action_min=0.0,
            action_max=1.0,
            response_time="medium",
            reversible=False,
            notes="Commercial variable-speed HVAC chiller"
        ),
        AssetDescriptor(
            asset_id="fleet_ev_charger_7kw",
            family="electric_vehicle_storage",
            capacity=60.0,
            power_limit=7.4,
            efficiency=0.95,
            action_type="continuous",
            action_min=0.0,
            action_max=1.0,
            service_requirement=0.85,
            deadline=7.0,
            response_time="fast",
            reversible=False,
            notes="Smart Level-2 EV fleet charger with departure SOC constraint"
        ),
        # Unseen dummy asset for Section 3.9 zero-shot onboarding test (L2 evaluation)
        AssetDescriptor(
            asset_id="unseen_supercapacitor_buffer",
            family="supercapacitor_buffer",
            capacity=2.5,
            power_limit=15.0,
            efficiency=0.98,
            action_type="continuous",
            action_min=-1.0,
            action_max=1.0,
            response_time="fast",
            reversible=True,
            notes="Unseen fast-response supercapacitor frequency buffer (held-out test asset)"
        ),
    ]

    for d in defaults:
        p = os.path.join(out_dir, f"{d.asset_id}.yaml")
        d.save_yaml(p)
    print(f"Exported {len(defaults)} asset descriptors to {out_dir}/")

if __name__ == "__main__":
    generate_default_descriptors()
