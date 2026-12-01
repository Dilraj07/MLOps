"""
IBM AI Fairness 360 (AIF360) Data Bias Audit & Preprocessing Debiasing.

Measures representation and outcome bias across heterogeneous energy asset groups
(e.g., primary battery/residential vs. EV, thermal, and commercial assets) using
``BinaryLabelDatasetMetric`` (Disparate Impact & Statistical Parity Difference), and
computes debiasing instance weights via ``aif360.algorithms.preprocessing.Reweighing``.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.assets.schema import AssetDescriptor
from src.envs.district_coordinator import BuildingNode, DistrictGridCoordinator


def _collect_eval_records(models_dir: str = "models") -> List[Dict[str, Any]]:
    """Collect real per-asset evaluation records from ``models/*_eval.json``."""
    records: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(models_dir, "generalist_*_s*_eval.json"))):
        try:
            with open(path, encoding="utf-8") as fh:
                ev = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        model_id = os.path.basename(path).replace("_eval.json", "")
        per_asset = (ev.get("kpis") or {}).get("per_asset") or {}
        for fam, vals in per_asset.items():
            ref = float(vals.get("cost_reference") or 0.0)
            pol = float(vals.get("cost_policy") or 0.0)
            cost_ratio = pol / ref if ref > 0 else 1.0
            is_priv = 1.0 if ("battery" in fam or "residential" in fam) else 0.0
            favorable = 1.0 if cost_ratio <= 0.95 else 0.0
            records.append({
                "source": model_id,
                "asset_family": fam,
                "is_privileged_asset": is_priv,
                "cost_ratio": round(cost_ratio, 4),
                "favorable_outcome": favorable,
            })
    return records


def _collect_district_records(feeder_capacity_kw: float = 38.0) -> List[Dict[str, Any]]:
    """Collect 24-hour district dispatch records across residential vs. commercial/EV nodes."""
    descs = [
        AssetDescriptor.load_yaml("configs/descriptors/residential_battery_10kwh.yaml"),
        AssetDescriptor.load_yaml("configs/descriptors/commercial_chiller_50kw.yaml"),
        AssetDescriptor.load_yaml("configs/descriptors/fleet_ev_charger_7kw.yaml"),
    ]
    buildings = [
        BuildingNode(
            building_id="bldg_residential_01",
            building_type="residential",
            descriptors=[descs[0]],
            base_load_profile=[2.0 + float(np.sin(h / 3)) * 1.5 for h in range(24)],
            pv_generation_profile=[
                max(0.0, 15.0 * float(np.sin(np.pi * (h - 6) / 12))) if 6 <= h <= 18 else 0.0
                for h in range(24)
            ],
            priority_weight=1.0,
        ),
        BuildingNode(
            building_id="bldg_commercial_02",
            building_type="commercial",
            descriptors=[descs[1]],
            base_load_profile=[18.0 if 9 <= h <= 18 else 4.0 for h in range(24)],
            pv_generation_profile=[0.0] * 24,
            priority_weight=1.2,
        ),
        BuildingNode(
            building_id="bldg_ev_depot_03",
            building_type="ev_depot",
            descriptors=[descs[2]],
            base_load_profile=[1.0] * 24,
            pv_generation_profile=[0.0] * 24,
            priority_weight=1.5,
        ),
    ]
    coord = DistrictGridCoordinator(buildings, feeder_capacity_kw=feeder_capacity_kw)
    records: List[Dict[str, Any]] = []
    for h in range(24):
        res = coord.dispatch_timestep(h)
        for b_id, d in res.building_dispatches.items():
            req = float(d.get("unconstrained_net_kw", 0.0))
            got = float(d.get("coordinated_net_kw", 0.0))
            curtailed = max(0.0, req - got)
            is_priv = 1.0 if "residential" in b_id else 0.0
            favorable = 1.0 if curtailed <= 0.5 else 0.0
            records.append({
                "source": f"district_h{h:02d}",
                "asset_family": b_id,
                "is_privileged_asset": is_priv,
                "cost_ratio": round(curtailed, 4),
                "favorable_outcome": favorable,
            })
    return records


def run_aif360_bias_audit(
    models_dir: str = "models",
    custom_rows: Optional[List[Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Run IBM AIF360 ``BinaryLabelDatasetMetric`` and ``Reweighing`` debiasing.

    Args:
        models_dir: Directory containing ``generalist_*_eval.json`` files.
        custom_rows: Optional explicit rows with ``is_privileged_asset``,
            ``cost_ratio``, and ``favorable_outcome`` for testing.

    Returns:
        Structured dictionary with before/after Disparate Impact, Statistical Parity
        Difference, group positive rates, and AIF360 ``Reweighing`` sample weights.
    """
    from aif360.algorithms.preprocessing import Reweighing
    from aif360.datasets import BinaryLabelDataset
    from aif360.metrics import BinaryLabelDatasetMetric

    if custom_rows is not None:
        rows = list(custom_rows)
        data_source = "custom_dataset"
    else:
        eval_rows = _collect_eval_records(models_dir=models_dir)
        district_rows = _collect_district_records()
        rows = eval_rows + district_rows
        data_source = f"{len(eval_rows)} model-eval rows + {len(district_rows)} district-dispatch rows"

    df = pd.DataFrame(rows)
    if df.empty or df["is_privileged_asset"].nunique() < 2:
        return {
            "library": "aif360",
            "status": "insufficient_groups",
            "sample_count": int(len(df)),
            "data_source": data_source,
        }

    # Ensure both favorable (1.0) and unfavorable (0.0) labels exist for Reweighing
    feat_df = df[["is_privileged_asset", "cost_ratio", "favorable_outcome"]].astype(float)
    privileged_groups = [{"is_privileged_asset": 1.0}]
    unprivileged_groups = [{"is_privileged_asset": 0.0}]

    dataset = BinaryLabelDataset(
        df=feat_df,
        label_names=["favorable_outcome"],
        protected_attribute_names=["is_privileged_asset"],
        favorable_label=1.0,
        unfavorable_label=0.0,
    )

    metric_before = BinaryLabelDatasetMetric(
        dataset,
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups,
    )

    rw = Reweighing(
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups,
    )
    debiased = rw.fit_transform(dataset)
    metric_after = BinaryLabelDatasetMetric(
        debiased,
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups,
    )

    def _safe_float(val: float, default: float = 0.0) -> float:
        return round(float(val), 4) if np.isfinite(val) else default

    df["debiased_weight"] = np.round(debiased.instance_weights, 4)
    group_weights: List[Dict[str, Any]] = []
    for (priv_val, fav_val), grp in df.groupby(["is_privileged_asset", "favorable_outcome"]):
        group_weights.append({
            "group": "Battery / Residential (Privileged)" if priv_val == 1.0 else "EV / Thermal / Commercial (Unprivileged)",
            "outcome": "Favorable" if fav_val == 1.0 else "Unfavorable",
            "count": int(len(grp)),
            "reweighing_weight": round(float(grp["debiased_weight"].mean()), 4),
        })

    spd_before = _safe_float(metric_before.statistical_parity_difference())
    di_before = _safe_float(metric_before.disparate_impact(), 1.0)
    spd_after = _safe_float(metric_after.statistical_parity_difference())
    di_after = _safe_float(metric_after.disparate_impact(), 1.0)

    return {
        "library": "IBM AI Fairness 360 (aif360)",
        "algorithm": "Reweighing (Preprocessing Bias Mitigation)",
        "data_source": data_source,
        "sample_count": int(len(df)),
        "protected_attribute": "asset_family_group (Battery/Residential vs EV/Thermal/Commercial)",
        "favorable_label": "Cost savings <= 0.95 & uncurtailed dispatch",
        "before": {
            "statistical_parity_difference": spd_before,
            "disparate_impact": di_before,
            "privileged_positive_rate": _safe_float(metric_before.base_rate(privileged=True)),
            "unprivileged_positive_rate": _safe_float(metric_before.base_rate(privileged=False)),
        },
        "after": {
            "statistical_parity_difference": spd_after,
            "disparate_impact": di_after,
            "privileged_positive_rate": _safe_float(metric_after.base_rate(privileged=True)),
            "unprivileged_positive_rate": _safe_float(metric_after.base_rate(privileged=False)),
        },
        "bias_removed": abs(spd_after) <= abs(spd_before) and abs(spd_after) < 0.05,
        "group_weights": group_weights,
    }
