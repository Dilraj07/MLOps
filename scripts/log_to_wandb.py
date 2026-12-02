"""Log all Phase 1 baseline results to Weights & Biases."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath("."))

import pandas as pd
from dotenv import load_dotenv

from src.pipeline.telemetry import init_wandb_run, log_wandb_artifact, log_wandb_evaluation_kpis

load_dotenv()

try:
    import wandb
except ImportError:
    raise ImportError("wandb is required: pip install wandb")

entity = os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e")
project = os.getenv("WANDB_PROJECT", "energy-rl-controller")

# Get git commit hash
try:
    git_hash = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"]
    ).decode().strip()
except Exception:
    git_hash = "unknown"

# Load baseline KPIs
kpis = pd.read_csv("reports/baseline_kpis.csv")
forecast = pd.read_csv("reports/forecast_metrics.csv")

print(f"Logging baseline runs to W&B (entity={entity}, project={project})...")

for _, row in kpis.iterrows():
    scenario = row["scenario"]
    agent = row["agent"]
    seed = int(row.get("seed", 0))
    run = init_wandb_run(
        wandb,
        entity=entity,
        project=project,
        name=f"eval-baseline-{agent}-{scenario}-seed{seed}",
        group=f"baseline-{scenario}",
        job_type="baseline-evaluation",
        tags=["phase1", "baseline", agent],
        config={
            "model_type": f"Baseline ({agent})",
            "agent_type": agent,
            "scenario": scenario,
            "seed": seed,
            "git_commit": git_hash,
        },
    )
    row_kpis = {
        col: float(row[col])
        for col in [
            "cost_total",
            "carbon_emissions_total",
            "daily_peak_average",
            "all_time_peak_average",
            "one_minus_load_factor_average",
            "discomfort_cold",
            "discomfort_hot",
            "unserved_energy",
        ]
        if col in row and pd.notna(row[col])
    }
    log_wandb_evaluation_kpis(
        wandb,
        row_kpis,
        evaluation_mode=f"baseline_{agent}",
        asset_id=scenario,
    )
    wandb.finish()

print(f"Logged {len(kpis)} baseline runs to W&B.")

for _, row in forecast.iterrows():
    scenario = row["scenario"]
    model_name = row["model"]
    run = init_wandb_run(
        wandb,
        entity=entity,
        project=project,
        name=f"eval-forecast-{model_name}-{scenario}",
        group=f"forecast-{scenario}",
        job_type="forecast-evaluation",
        tags=["phase1", "forecast", model_name],
        config={
            "model_type": f"Forecaster ({model_name})",
            "forecast_model": model_name,
            "scenario": scenario,
            "git_commit": git_hash,
        },
    )
    wandb.log({
        "Forecast/Mean Absolute Error (MAE)": float(row["MAE"]),
        "Forecast/Root Mean Squared Error (RMSE)": float(row["RMSE"]),
        "Forecast/Normalized MAE (nMAE)": float(row["nMAE"]),
    })
    wandb.finish()

print(f"Logged {len(forecast)} forecast runs to W&B.")

run = init_wandb_run(
    wandb,
    entity=entity,
    project=project,
    name="phase1-evaluation-summary",
    group="phase1-summary",
    job_type="evaluation-summary",
    tags=["phase1", "summary"],
    config={"git_commit": git_hash},
)
if hasattr(wandb, "Table"):
    wandb.log({"Evaluation/Baseline Comparison Table": wandb.Table(dataframe=kpis)})
    wandb.log({"Forecast/Model Comparison Table": wandb.Table(dataframe=forecast)})
log_wandb_artifact(
    wandb,
    name="eval-report-phase1-summary",
    artifact_type="evaluation-report",
    file_paths=["reports/baseline_kpis.csv", "reports/forecast_metrics.csv"],
    description="Consolidated Phase 1 baseline controller KPIs and 24h load forecast metrics.",
    metadata={"artifact_category": "Model Evaluation"},
)
wandb.finish()
print("\nAll results logged to W&B.")
