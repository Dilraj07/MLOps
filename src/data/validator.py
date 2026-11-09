"""
Automated schema, physical range, and temporal integrity validator for building energy datasets.
Ensures raw and processed tabular datasets satisfy physical constraints, contain zero
unexpected NaN/Inf corruptions, and adhere to monotonic temporal boundaries.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Physical operational bounds across typical building HVAC, solar, and grid environments
PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "outdoor_dry_bulb_temperature": (-40.0, 60.0),      # deg C
    "indoor_dry_bulb_temperature": (5.0, 45.0),         # deg C
    "outdoor_relative_humidity": (0.0, 100.0),          # percentage
    "diffuse_solar_irradiance": (0.0, 1300.0),          # W/m^2
    "direct_solar_irradiance": (0.0, 1300.0),           # W/m^2
    "solar_generation": (0.0, 1000.0),                  # kW
    "non_shiftable_load": (0.0, 2500.0),                # kW
    "cooling_demand": (0.0, 2500.0),                    # kW
    "heating_demand": (0.0, 2500.0),                    # kW
    "dhw_demand": (0.0, 2500.0),                        # kW
    "electricity_pricing": (0.0, 10.0),                 # $/kWh
    "carbon_intensity": (0.0, 5.0),                     # kg CO2/kWh
    "net_load": (-1000.0, 2500.0),                      # kW
    "hour": (0.0, 24.0),                                # Hour of day
    "month": (1.0, 12.0),                               # Month of year
    "day_type": (1.0, 8.0),                             # Day of week / holiday
}


@dataclass
class DataValidationReport:
    """Detailed summary report for dataset schema and physical validation."""
    is_valid: bool
    total_rows: int
    total_columns: int
    columns: List[str]
    missing_counts: Dict[str, int] = field(default_factory=dict)
    out_of_bounds_counts: Dict[str, int] = field(default_factory=dict)
    violations: List[str] = field(default_factory=list)
    column_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DataValidator:
    """
    Validates tabular datasets against physical engineering constraints,
    schema completeness, and temporal regularity.
    """

    def __init__(
        self,
        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        max_missing_ratio: float = 0.0,
        enforce_temporal_continuity: bool = True,
    ):
        self.bounds = bounds or PHYSICAL_BOUNDS
        self.max_missing_ratio = max_missing_ratio
        self.enforce_temporal_continuity = enforce_temporal_continuity

    def validate_dataframe(self, df: pd.DataFrame, dataset_name: str = "dataset") -> DataValidationReport:
        """
        Validate a pandas DataFrame against physical limits and schema integrity.
        """
        violations: List[str] = []
        missing_counts: Dict[str, int] = {}
        out_of_bounds_counts: Dict[str, int] = {}
        column_stats: Dict[str, Dict[str, Any]] = {}

        total_rows = len(df)
        if total_rows == 0:
            return DataValidationReport(
                is_valid=False,
                total_rows=0,
                total_columns=len(df.columns),
                columns=list(df.columns),
                violations=["DataFrame is completely empty (0 rows)."],
            )

        # 1. Missing Values & Infs
        for col in df.columns:
            series = df[col]
            nan_count = int(series.isna().sum())
            inf_count = int(np.isinf(series).sum()) if np.issubdtype(series.dtype, np.number) else 0
            total_missing = nan_count + inf_count
            missing_counts[col] = total_missing

            missing_ratio = total_missing / total_rows
            if missing_ratio > self.max_missing_ratio:
                violations.append(
                    f"Column '{col}' has {total_missing} missing/inf values "
                    f"({missing_ratio:.2%}), exceeding threshold {self.max_missing_ratio:.2%}."
                )

            if np.issubdtype(series.dtype, np.number):
                valid_vals = series.dropna()
                valid_vals = valid_vals[~np.isinf(valid_vals)]
                if len(valid_vals) > 0:
                    min_val = float(valid_vals.min())
                    max_val = float(valid_vals.max())
                    mean_val = float(valid_vals.mean())
                    column_stats[col] = {
                        "min": round(min_val, 4),
                        "max": round(max_val, 4),
                        "mean": round(mean_val, 4),
                    }
                else:
                    column_stats[col] = {"min": None, "max": None, "mean": None}

        # 2. Physical Operational Bounds
        for col, (min_allowed, max_allowed) in self.bounds.items():
            if col in df.columns and np.issubdtype(df[col].dtype, np.number):
                series = df[col].dropna()
                series = series[~np.isinf(series)]
                oob_mask = (series < min_allowed) | (series > max_allowed)
                oob_count = int(oob_mask.sum())
                out_of_bounds_counts[col] = oob_count

                if oob_count > 0:
                    obs_min = float(series.min())
                    obs_max = float(series.max())
                    violations.append(
                        f"Column '{col}' has {oob_count} samples outside physical bounds "
                        f"[{min_allowed}, {max_allowed}]. Observed range: [{obs_min:.2f}, {obs_max:.2f}]."
                    )

        # 3. Temporal Continuity Check
        if self.enforce_temporal_continuity and "hour" in df.columns:
            hours = df["hour"].dropna().values
            if len(hours) > 1:
                # Check for negative step backwards (except standard 23 -> 0 or 24 -> 1 roll)
                diffs = np.diff(hours)
                for idx, diff in enumerate(diffs):
                    # Step should be +1, or roll from 24->1 or 23->0
                    is_valid_step = (diff == 1) or (diff < 0 and abs(diff) in [23, 24, 22])
                    if not is_valid_step and abs(diff) > 2:
                        violations.append(
                            f"Temporal discontinuity detected at index {idx}: "
                            f"step from hour {hours[idx]} to hour {hours[idx+1]} (diff={diff})."
                        )
                        break

        is_valid = len(violations) == 0
        return DataValidationReport(
            is_valid=is_valid,
            total_rows=total_rows,
            total_columns=len(df.columns),
            columns=list(df.columns),
            missing_counts=missing_counts,
            out_of_bounds_counts=out_of_bounds_counts,
            violations=violations,
            column_stats=column_stats,
        )

    def validate_file(self, file_path: str) -> DataValidationReport:
        """Validate a CSV file on disk."""
        if not os.path.exists(file_path):
            return DataValidationReport(
                is_valid=False,
                total_rows=0,
                total_columns=0,
                columns=[],
                violations=[f"File not found: {file_path}"],
            )
        try:
            df = pd.read_csv(file_path)
            return self.validate_dataframe(df, dataset_name=os.path.basename(file_path))
        except Exception as e:
            return DataValidationReport(
                is_valid=False,
                total_rows=0,
                total_columns=0,
                columns=[],
                violations=[f"Failed to parse CSV '{file_path}': {str(e)}"],
            )

    def validate_directory(
        self, dir_path: str, glob_pattern: str = "*.csv"
    ) -> Dict[str, DataValidationReport]:
        """Validate all matching CSV files in a directory."""
        search_path = os.path.join(dir_path, "**", glob_pattern)
        files = glob.glob(search_path, recursive=True)
        results = {}
        for f in files:
            results[f] = self.validate_file(f)
        return results


def validate_dataframe(df: pd.DataFrame, strict: bool = True) -> DataValidationReport:
    """Convenience helper to validate a DataFrame directly."""
    validator = DataValidator(max_missing_ratio=0.0 if strict else 0.05)
    return validator.validate_dataframe(df)


def main():
    parser = argparse.ArgumentParser(description="Automated Data Validation for Building Energy Datasets")
    parser.add_argument("--input", required=True, help="Input CSV file or directory of CSV files")
    parser.add_argument("--output", default="reports/data_validation.json", help="Path to write validation report JSON")
    parser.add_argument("--strict", action="store_true", default=True, help="Enforce 0% missing values")
    args = parser.parse_args()

    validator = DataValidator(max_missing_ratio=0.0 if args.strict else 0.05)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    if os.path.isfile(args.input):
        report = validator.validate_file(args.input)
        out_data = {args.input: report.to_dict()}
    elif os.path.isdir(args.input):
        reports = validator.validate_directory(args.input)
        out_data = {k: v.to_dict() for k, v in reports.items()}
    else:
        print(f"Error: Input path '{args.input}' does not exist.", file=sys.stderr)
        sys.exit(1)

    all_valid = all(v["is_valid"] for v in out_data.values())
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    print(f"Validation complete. Valid: {all_valid}. Report written to {args.output}")
    if not all_valid:
        for fpath, rep in out_data.items():
            if not rep["is_valid"]:
                print(f"FAILED: {fpath} -> {rep['violations']}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

