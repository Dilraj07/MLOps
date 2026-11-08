"""
Comprehensive W&B Artifacts Registry Synchronizer.
Directly maps to the 11 ML Artifact types required in standard MLOps curricula:
1. Dataset
2. Preprocessing Pipeline
3. Trained Model
4. Model Configuration
5. Evaluation Results
6. Training Logs
7. Feature Engineering Artifacts
8. Tokenizer / Asset Vectorizer
9. Model Metadata
10. Deployment Artifacts
11. Monitoring Artifacts
"""
import os
import subprocess

from dotenv import load_dotenv

load_dotenv()

# Force public wandb.ai endpoint unless overridden
if "WANDB_BASE_URL" not in os.environ:
    os.environ["WANDB_BASE_URL"] = "https://api.wandb.ai"

try:
    import wandb
except ImportError:
    raise ImportError("wandb is required. Run: pip install wandb")

entity = os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e")
project = os.getenv("WANDB_PROJECT", "energy-rl-controller")

print(f"Connecting to W&B (entity={entity}, project={project}, base_url={os.environ['WANDB_BASE_URL']})...")

try:
    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
except Exception:
    git_hash = "unknown"

run = wandb.init(
    entity=entity,
    project=project,
    name="complete_mlops_artifacts_bundle",
    job_type="artifact-registration",
    tags=["curriculum", "mlops-artifacts", "phase2"],
    config={
        "git_commit": git_hash,
        "artifact_types_count": 11,
        "curriculum_aligned": True,
    },
    reinit=True,
)

print("\n--- Registering 11 ML Artifacts to W&B ---")

# 1. Dataset
print("1/11: Registering Dataset Artifact...")
art_data = wandb.Artifact(
    name="citylearn-energy-dataset",
    type="dataset",
    description="Dataset metadata, DVC versioning contracts, and scenario definitions",
    metadata={"dvc_tracked": True, "climates": ["CZ1", "CZ2", "CZ3", "CZ4"]},
)
art_data.add_file("dvc.yaml")
art_data.add_file("dvc.lock")
art_data.add_file("DATASETS.md")
if os.path.exists("reports/eda/smoke_2023_quality.csv"):
    art_data.add_file("reports/eda/smoke_2023_quality.csv")
run.log_artifact(art_data)

# 2. Preprocessing Pipeline
print("2/11: Registering Preprocessing Pipeline Artifact...")
art_preproc = wandb.Artifact(
    name="preprocessing-pipeline",
    type="preprocessor",
    description="Feature engineering definitions, cyclical transforms, and scaling pipeline",
    metadata={"framework": "scikit-learn / pandas", "leakage_protection": True},
)
art_preproc.add_file("configs/features.yaml")
art_preproc.add_file("src/rle/features.py")
art_preproc.add_file("src/rle/build_features.py")
run.log_artifact(art_preproc)

# 3. Trained Model
print("3/11: Registering Trained Model Artifacts...")
art_model = wandb.Artifact(
    name="trained-models-bundle",
    type="model",
    description="Learned weights for RL controllers and 24h demand forecasters",
    metadata={"algorithms": ["SAC", "HistGBM", "Ridge"], "rl_framework": "Stable-Baselines3"},
)
if os.path.exists("models/sac_cz1.zip"):
    art_model.add_file("models/sac_cz1.zip")
if os.path.exists("models/generalist_sac.zip"):
    art_model.add_file("models/generalist_sac.zip")
if os.path.exists("models/hist_gbm_ev_2022.joblib"):
    art_model.add_file("models/hist_gbm_ev_2022.joblib")
if os.path.exists("models/hist_gbm_hvac_cz1.joblib"):
    art_model.add_file("models/hist_gbm_hvac_cz1.joblib")
if os.path.exists("models/load_forecaster.joblib"):
    art_model.add_file("models/load_forecaster.joblib")
run.log_artifact(art_model)

# 4. Model Configuration
print("4/11: Registering Model Configuration Artifact...")
art_config = wandb.Artifact(
    name="model-hyperparameters",
    type="model-configuration",
    description="Hyperparameters, training budgets, learning rates, and scenario mappings",
    metadata={"config_format": "YAML"},
)
art_config.add_file("params.yaml")
art_config.add_file("configs/scenarios.yaml")
run.log_artifact(art_config)

# 5. Evaluation Results
print("5/11: Registering Evaluation Results Artifact...")
art_eval = wandb.Artifact(
    name="evaluation-results",
    type="evaluation",
    description="Benchmark tables across zero-shot LOFO, few-shot adaptation, and baselines",
    metadata={"metrics": ["CostRatio", "PeakRatio", "DiscomfortHours", "TransferGap"]},
)
if os.path.exists("reports/baseline_kpis.csv"):
    art_eval.add_file("reports/baseline_kpis.csv")
if os.path.exists("reports/forecast_metrics.csv"):
    art_eval.add_file("reports/forecast_metrics.csv")
if os.path.exists("reports/experiments/E2_cross_family.csv"):
    art_eval.add_file("reports/experiments/E2_cross_family.csv")
if os.path.exists("reports/experiments/E3_few_shot.csv"):
    art_eval.add_file("reports/experiments/E3_few_shot.csv")
if os.path.exists("reports/experiments/E4_asset_optimization.csv"):
    art_eval.add_file("reports/experiments/E4_asset_optimization.csv")
if os.path.exists("reports/experiments/E5_compatibility.csv"):
    art_eval.add_file("reports/experiments/E5_compatibility.csv")
run.log_artifact(art_eval)

# 6. Training Logs
print("6/11: Registering Training Logs Artifact...")
art_logs = wandb.Artifact(
    name="training-execution-logs",
    type="training-logs",
    description="Mathematical derivations, test run records, and experiment execution logs",
    metadata={"verified_tests": 64},
)
art_logs.add_file("docs/IMPLEMENTATION_LOGS.md")
art_logs.add_file("reports/PHASE1_EVALUATION.md")
run.log_artifact(art_logs)

# 7. Feature Engineering Artifacts
print("7/11: Registering Feature Engineering Artifacts...")
art_feat = wandb.Artifact(
    name="feature-engineering-definitions",
    type="feature-engineering",
    description="SHAP attributions, feature importance rankings, and correlation matrices",
    metadata={"feature_count": 9},
)
if os.path.exists("reports/feature_importance.csv"):
    art_feat.add_file("reports/feature_importance.csv")
if os.path.exists("reports/eda/EDA_SUMMARY.md"):
    art_feat.add_file("reports/eda/EDA_SUMMARY.md")
art_feat.add_file("configs/features.yaml")
run.log_artifact(art_feat)

# 8. Tokenizer / Vectorizer (Asset Descriptor Conditioning)
print("8/11: Registering Asset Vectorizer / Tokenizer Artifact...")
art_tok = wandb.Artifact(
    name="asset-descriptor-vectorizer",
    type="tokenizer",
    description="Translates heterogeneous physical asset descriptors into 9D continuous conditioning embeddings",
    metadata={"vector_dim": 9, "fleet_size": 8},
)
art_tok.add_file("src/assets/schema.py")
desc_dir = "configs/descriptors"
for f in os.listdir(desc_dir):
    if f.endswith(".yaml"):
        art_tok.add_file(os.path.join(desc_dir, f))
run.log_artifact(art_tok)

# 9. Model Metadata
print("9/11: Registering Model Metadata Artifact...")
art_meta = wandb.Artifact(
    name="model-registry-metadata",
    type="model-metadata",
    description="Registry state, safety promotion audit trail, and rollback records",
    metadata={"promotion_gate": "Cost <= 1.05, Violations == 0"},
)
art_meta.add_file("models/registry_state.json")
run.log_artifact(art_meta)

# 10. Deployment Artifacts
print("10/11: Registering Deployment Artifacts...")
art_deploy = wandb.Artifact(
    name="deployment-stack",
    type="deployment-artifacts",
    description="Container configs, FastAPI inference service, and Sim-to-Real Shadow Gateway",
    metadata={"serving": "FastAPI + Docker", "sla_latency": "<50ms"},
)
art_deploy.add_file("Dockerfile")
art_deploy.add_file("docker-compose.yml")
art_deploy.add_file("src/serving/api.py")
art_deploy.add_file("src/serving/shadow_mode.py")
run.log_artifact(art_deploy)

# 11. Monitoring Artifacts
print("11/11: Registering Monitoring Artifacts...")
art_mon = wandb.Artifact(
    name="monitoring-stack",
    type="monitoring-artifacts",
    description="Prometheus scrape metrics, 7-panel Grafana dashboard, and Evidently drift benchmark",
    metadata={"drift_tests": ["PSI", "KS-Test"]},
)
art_mon.add_file("reports/drift_benchmark.csv")
art_mon.add_file("monitoring/prometheus.yml")
art_mon.add_file("monitoring/grafana/dashboards/energy_controller.json")
run.log_artifact(art_mon)

run.finish()
print("\n[SUCCESS] All 11 ML Artifacts successfully registered and uploaded to Weights & Biases!")
print(f"View your artifacts at: https://wandb.ai/{entity}/{project}/artifacts")


