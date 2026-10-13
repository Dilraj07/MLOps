"""Log all Phase 1 baseline results to MLflow and regenerate evaluation report."""
import os
import pandas as pd
import mlflow

# Setup MLflow with SQLite backend
os.makedirs("mlflow", exist_ok=True)
mlflow.set_tracking_uri("sqlite:///mlflow/mlflow.db")

# Get git commit hash
try:
    import subprocess
    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
except Exception:
    git_hash = "unknown"

# Load baseline KPIs
kpis = pd.read_csv("reports/baseline_kpis.csv")
forecast = pd.read_csv("reports/forecast_metrics.csv")

print("Logging baseline runs to MLflow...")

# Log each baseline run
for _, row in kpis.iterrows():
    scenario = row["scenario"]
    agent = row["agent"]
    exp_name = f"phase1_{scenario}"
    mlflow.set_experiment(exp_name)
    
    with mlflow.start_run(run_name=f"{agent}_seed0"):
        mlflow.set_tag("agent", agent)
        mlflow.set_tag("scenario", scenario)
        mlflow.set_tag("phase", "1")
        mlflow.set_tag("git_commit", git_hash)
        mlflow.log_param("agent_type", agent)
        mlflow.log_param("scenario", scenario)
        mlflow.log_param("seed", 0)
        
        for col in ["cost_total", "carbon_emissions_total", "daily_peak_average", 
                     "all_time_peak_average", "one_minus_load_factor_average"]:
            if col in row and pd.notna(row[col]):
                mlflow.log_metric(col, float(row[col]))

print(f"Logged {len(kpis)} baseline runs to MLflow.")

# Log forecast runs
for _, row in forecast.iterrows():
    scenario = row["scenario"]
    model = row["model"]
    mlflow.set_experiment(f"phase1_{scenario}_forecast")
    
    with mlflow.start_run(run_name=f"forecast_{model}"):
        mlflow.set_tag("model", model)
        mlflow.set_tag("phase", "1")
        mlflow.set_tag("git_commit", git_hash)
        mlflow.log_param("forecast_model", model)
        mlflow.log_param("scenario", scenario)
        mlflow.log_metric("MAE", float(row["MAE"]))
        mlflow.log_metric("RMSE", float(row["RMSE"]))
        mlflow.log_metric("nMAE", float(row["nMAE"]))

print(f"Logged {len(forecast)} forecast runs to MLflow.")

# Log the CSV artifacts
mlflow.set_experiment("phase1_summary")
with mlflow.start_run(run_name="phase1_evaluation_summary"):
    mlflow.set_tag("git_commit", git_hash)
    mlflow.log_artifact("reports/baseline_kpis.csv")
    mlflow.log_artifact("reports/forecast_metrics.csv")

print(f"\nMLflow DB: mlflow/mlflow.db")
print(f"Run 'mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db' to view.")
