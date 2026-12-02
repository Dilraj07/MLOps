"""
Common utilities for CityLearn environment creation, evaluation KPI extraction,
and W&B experiment tracking.
"""
import json
import logging
import os
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# W&B imports (lazy loaded or initialized gracefully)
try:
    import wandb
except ImportError:
    wandb = None

logger = logging.getLogger(__name__)

SCENARIO_DATASET_MAP = {
    "smoke_2023": "citylearn_challenge_2023_phase_1",
    "hvac_cz1": "citylearn_challenge_2020_climate_zone_1",
    "hvac_cz2": "citylearn_challenge_2020_climate_zone_2",
    "hvac_cz3": "citylearn_challenge_2020_climate_zone_3",
    "hvac_cz4": "citylearn_challenge_2020_climate_zone_4",
    "ev_2022": "citylearn_challenge_2022_phase_all_plus_evs",
}

def resolve_dataset_path(scenario_or_dataset: str) -> str:
    """Resolve scenario name or dataset name to local raw data directory."""
    dataset_name = SCENARIO_DATASET_MAP.get(scenario_or_dataset, scenario_or_dataset)
    candidates = [
        os.path.join("data", "raw", dataset_name),
        os.path.join("..", "data", "raw", dataset_name),
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", dataset_name)
    ]
    for c in candidates:
        abs_c = os.path.abspath(c)
        if os.path.exists(abs_c):
            return abs_c
    return dataset_name

def get_building_pv_nominal_power(data_dir: str, building_id: str = "Building_1") -> float:
    """Extract PV nominal capacity (kW) for a building from scenario schema.json."""
    schema_path = os.path.join(data_dir, "schema.json")
    if os.path.exists(schema_path):
        try:
            with open(schema_path, "r", encoding="utf-8") as f:
                schema = json.load(f)
            b_meta = schema.get("buildings", {}).get(building_id, {})
            pv_meta = b_meta.get("pv", {})
            return float(pv_meta.get("attributes", {}).get("nominal_power", 0.0))
        except Exception:
            return 0.0
    return 0.0

def make_env(
    scenario_or_dataset: str,
    start: Optional[int] = None,
    end: Optional[int] = None,
    episodes: int = 1,
    central_agent: bool = False,
    **kwargs
):
    """
    Instantiate a CityLearnEnv for a given scenario and time window.
    Loads schema directly from the local data/raw directory.
    """
    from citylearn.citylearn import CityLearnEnv

    data_dir = resolve_dataset_path(scenario_or_dataset)
    schema_path = os.path.join(data_dir, "schema.json")

    if os.path.exists(schema_path):
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)
        schema["root_directory"] = data_dir
        if start is not None:
            schema["simulation_start_time_step"] = int(start)
        if end is not None:
            # CityLearn simulation_end_time_step is inclusive or last step
            schema["simulation_end_time_step"] = int(end) - 1 if int(end) > 0 else int(end)
        schema["episodes"] = episodes
        env = CityLearnEnv(schema=schema, central_agent=central_agent, **kwargs)
    else:
        # Fall back to CityLearn's dataset name resolver
        env = CityLearnEnv(
            schema=scenario_or_dataset,
            central_agent=central_agent,
            simulation_start_time_step=start,
            simulation_end_time_step=end - 1 if end is not None else None,
            episodes=episodes,
            **kwargs
        )
    return env

def district_kpis(env) -> Dict[str, float]:
    """
    Extract standard district KPIs from evaluated CityLearn environment.
    Normalized against baseline (1.0 = baseline, <1.0 = improvement, >1.0 = worse).
    """
    kpis = {}
    try:
        df = env.evaluate()
        if isinstance(df, pd.DataFrame):
            # District level KPI rows
            if "level" in df.columns:
                dist_df = df[df["level"] == "district"]
            else:
                dist_df = df

            for _, row in dist_df.iterrows():
                cf = str(row.get("cost_function", ""))
                val = float(row.get("value", np.nan))
                if pd.notna(val):
                    kpis[cf] = val
    except Exception as e:
        logger.warning(f"Error calling env.evaluate(): {e}")

    # Standardize primary KPIs expected in Phase 1 report
    cost = kpis.get("cost_total", kpis.get("district_cost_ratio_to_business_as_usual_total_ratio", 1.0))
    carbon = kpis.get("carbon_emissions_total", kpis.get("district_carbon_emissions_total_ratio", 1.0))
    daily_peak = kpis.get("daily_peak_average", kpis.get("district_daily_peak_average_ratio", 1.0))
    all_time_peak = kpis.get("all_time_peak_average", kpis.get("district_all_time_peak_average_ratio", 1.0))
    load_factor = kpis.get("one_minus_load_factor_average", kpis.get("district_one_minus_load_factor_average_ratio", 1.0))
    cold_disc = kpis.get("thermal_discomfort_cold_ratio", kpis.get("district_comfort_resilience_discomfort_cold_ratio", 0.0))
    hot_disc = kpis.get("thermal_discomfort_hot_ratio", kpis.get("district_comfort_resilience_discomfort_hot_ratio", 0.0))
    unserved = kpis.get("unserved_energy_average", kpis.get("district_unserved_energy_average", 0.0))

    summary = {
        "cost_total": round(cost, 4),
        "carbon_emissions_total": round(carbon, 4),
        "daily_peak_average": round(daily_peak, 4),
        "all_time_peak_average": round(all_time_peak, 4),
        "one_minus_load_factor_average": round(load_factor, 4),
        "discomfort_cold": round(cold_disc, 4),
        "discomfort_hot": round(hot_disc, 4),
        "unserved_energy": round(unserved, 4),
    }

    # Add any EV specific metrics if present
    for k, v in kpis.items():
        if "ev" in k or "electric_vehicle" in k:
            summary[k] = round(v, 4)

    return summary

def setup_wandb(
    project: str = "energy-rl-controller",
    entity: str = None,
    config: dict = None,
    job_type: str = "evaluation",
    tags: list = None,
    name: str = None,
):
    """Initialize Weights & Biases experiment tracking with standardized metrics."""
    if wandb is None:
        logger.warning("wandb not installed, skipping experiment setup.")
        return None
    from src.pipeline.telemetry import (
        configure_wandb_metrics,
        get_dataset_version,
        get_git_commit,
        get_prefect_run_context,
    )

    prefect_ctx = get_prefect_run_context()
    merged_cfg = {
        "dataset_version": get_dataset_version(),
        "git_commit": get_git_commit(),
        **(config or {}),
    }
    if prefect_ctx["prefect_flow_run_id"]:
        merged_cfg["prefect_flow_run_id"] = prefect_ctx["prefect_flow_run_id"]

    init_kwargs = {
        "project": project,
        "entity": entity or os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e"),
        "config": merged_cfg,
        "job_type": job_type,
        "tags": tags or [],
        "reinit": True,
    }
    if name:
        init_kwargs["name"] = name

    run = wandb.init(**init_kwargs)
    configure_wandb_metrics(wandb)
    return run


def setup_mlflow(*args, **kwargs):
    """Backward compatibility shim (experiment tracking standardized on W&B)."""
    return None

