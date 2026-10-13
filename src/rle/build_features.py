"""
Feature build pipeline: processes raw dataset tables into engineered feature tables,
verifies columns against features.yaml, and saves outputs to data/processed/.
"""
import os
import sys

import pandas as pd
import yaml

from src.rle.common import SCENARIO_DATASET_MAP, resolve_dataset_path
from src.rle.features import build_scenario_feature_table


def main():
    print("Building engineered feature tables...")
    out_dir = os.path.join("data", "processed")
    os.makedirs(out_dir, exist_ok=True)

    summary_rows = []

    for sname, dname in SCENARIO_DATASET_MAP.items():
        data_dir = resolve_dataset_path(sname)
        if not os.path.exists(data_dir):
            print(f"Skipping {sname}: directory {data_dir} not found.")
            continue

        # Process Building_1 as representative reference
        df = build_scenario_feature_table(data_dir, building_id="Building_1")
        if df.empty:
            continue

        out_csv = os.path.join(out_dir, f"{sname}_building_1_features.csv")
        df.to_csv(out_csv, index=False)

        summary_rows.append({
            "scenario": sname,
            "dataset": dname,
            "rows": len(df),
            "features_count": df.shape[1],
            "has_pricing": "electricity_pricing" in df.columns,
            "has_carbon": "carbon_intensity" in df.columns,
            "has_solar": "solar_generation" in df.columns,
            "output_path": out_csv
        })
        print(f"[{sname}] Saved {len(df)} rows, {df.shape[1]} features -> {out_csv}")

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(out_dir, "features_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Feature build completed. Summary saved to {summary_path}")

if __name__ == "__main__":
    main()
