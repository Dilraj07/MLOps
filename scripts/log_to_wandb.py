"""Log all Phase 1 baseline results to Weights & Biases."""
import os
import subprocess

import pandas as pd
from dotenv import load_dotenv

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
    run = wandb.init(
        entity=entity,
        project=project,
        name=f"{agent}_{scenario}_seed{row.get('seed', 0)}",
        group=scenario,
        job_type="baseline-evaluation",
        tags=["phase1", "baseline", agent],
        config={
            "agent_type": agent,
            "scenario": scenario,
            "seed": int(row.get("seed", 0)),
            "git_commit": git_hash,
        },
        reinit=True,
    )
    metrics = {}
    for col in ["cost_total", "carbon_emissions_total", "daily_peak_average",
                 "all_time_peak_average", "one_minus_load_factor_average",
                 "discomfort_cold", "discomfort_hot", "unserved_energy"]:
        if col in row and pd.notna(row[col]):
            metrics[col] = float(row[col])
    wandb.log(metrics)

    artifact = wandb.Artifact(
        name=f"baseline-kpis-{scenario}",
        type="evaluation",
        metadata={"agent": agent, "scenario": scenario},
    )
    artifact.add_file("reports/baseline_kpis.csv")
    run.log_artifact(artifact)
    wandb.finish()

print(f"Logged {len(kpis)} baseline runs to W&B.")

for _, row in forecast.iterrows():
    scenario = row["scenario"]
    model_name = row["model"]
    run = wandb.init(
        entity=entity,
        project=project,
        name=f"forecast_{model_name}_{scenario}",
        group=f"{scenario}_forecast",
        job_type="forecast-evaluation",
        tags=["phase1", "forecast", model_name],
        config={
            "forecast_model": model_name,
            "scenario": scenario,
            "git_commit": git_hash,
        },
        reinit=True,
    )
    wandb.log({
        "MAE": float(row["MAE"]),
        "RMSE": float(row["RMSE"]),
        "nMAE": float(row["nMAE"]),
    })
    wandb.finish()

print(f"Logged {len(forecast)} forecast runs to W&B.")

run = wandb.init(
    entity=entity,
    project=project,
    name="phase1_evaluation_summary",
    job_type="summary",
    tags=["phase1", "summary"],
    config={"git_commit": git_hash},
    reinit=True,
)
artifact = wandb.Artifact(name="phase1-summary", type="evaluation-summary")
artifact.add_file("reports/baseline_kpis.csv")
artifact.add_file("reports/forecast_metrics.csv")
run.log_artifact(artifact)
wandb.finish()
print("\nAll results logged to W&B.")
