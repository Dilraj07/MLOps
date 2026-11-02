# Generalist Self-Learning RL Controller for Heterogeneous Energy Assets
## Explainable RL Controller for Adaptive Energy Assets in Buildings

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![CI/CD Pipeline](https://github.com/Dilraj07/MLPOS/actions/workflows/ci.yml/badge.svg)](https://github.com/Dilraj07/MLPOS/actions)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](Dockerfile)
[![CityLearn 3.0.2](https://img.shields.io/badge/citylearn-3.0.2-green.svg)](https://github.com/citylearn-project/CityLearn)
[![Stable-Baselines3 2.0.0](https://img.shields.io/badge/stable--baselines3-2.0.0-orange.svg)](https://stable-baselines3.readthedocs.io/)
[![DVC Versioned](https://img.shields.io/badge/data-DVC--tracked-9cf.svg)](https://dvc.org/)
[![W&B Tracked](https://img.shields.io/badge/experiments-W%26B-FFCC33.svg)](https://wandb.ai/)

**Phase 2 Deliverable: Generalist RL Controller, Transfer Learning & MLOps Pipeline**  
*Production MLOps architecture featuring W&B experiment tracking, Prefect orchestration, FastAPI serving, Evidently drift monitoring, Docker + Prometheus + Grafana monitoring stack.*

---

## 1. Executive Summary & Findings

This project develops a **generalist, self-learning reinforcement learning controller** capable of managing heterogeneous flexible energy assets (HVAC, batteries, EV chargers, water heaters, deferrable loads) to minimize electricity costs, reduce grid carbon emissions, and shave peak demand without sacrificing occupant comfort.

**Research question:** Can a generalist RL controller learn reusable energy-management knowledge that transfers effectively to previously unseen energy asset families through zero-shot generalization and few-shot adaptation?

### Key Architectural Decisions
1. **Asset-Conditioned Policy:** A single SAC/PPO policy conditioned on a 9-dimensional asset descriptor vector, enabling transfer across asset types without retraining.
2. **5-Dimension Compatibility Checker:** Assesses state, action, dynamics, constraint, and temporal compatibility before attempting transfer.
3. **Transfer Failure Diagnosis:** Identifies root causes (action mismatch, dynamics divergence, constraint violations, etc.) and recommends corrective measures.
4. **Explainability:** SHAP-based attribution + template-based explanations with automated faithfulness verification.
5. **Full MLOps Pipeline:** Prefect orchestration → W&B tracking → FastAPI serving → Prometheus + Grafana monitoring → Evidently drift detection → automatic rollback.

---

## 2. Deliverables Checklist

### Phase 1 — Development & Reproducibility ✅
- [x] Git repository with modular structure
- [x] Dataset acquisition via CityLearn (6 scenarios, 3 climate zones)
- [x] DVC dataset versioning with reproducible pipeline stages
- [x] Exploratory data analysis and feature engineering
- [x] Baseline models (NoControl, BasicRBC, TimeOfUseRBC, SAC smoke)
- [x] W&B experiment tracking (migrated from MLflow)
- [x] Load forecasting (Persistence, Seasonal Naive, Ridge, HistGBM)
- [x] Drift monitoring with Evidently (+ legacy PSI/KS benchmarks)
- [x] Safety promotion gate with rollback

### Phase 2 — Generalist Controller & Transfer Learning ✅
- [x] Generalist SAC/PPO trainer with asset-conditioned observations
- [x] Custom environments (WaterHeater, DeferrableLoad, domain randomization)
- [x] Asset compatibility assessment (5-dimension scoring)
- [x] Transfer learning (zero-shot, few-shot, adapters)
- [x] Transfer failure diagnosis with corrective recommendations
- [x] Explainability (SHAP attribution, templates, faithfulness checks)
- [x] Prefect pipeline orchestration (asset onboarding flow)
- [x] FastAPI model serving with Prometheus metrics
- [x] Docker Compose with Prometheus + Grafana monitoring
- [x] Parquet trajectory logging for RL training data
- [x] 44 tests passing (CI/CD verified)

---

## 3. Technology Stack

| Layer | Tool | Purpose |
|-------|------|---------|
| **RL Framework** | Stable-Baselines3 + PyTorch | SAC (primary), PPO (comparison) |
| **Simulator** | CityLearn 3.0.2 + Gymnasium | Building energy environments |
| **Experiment Tracking** | Weights & Biases (W&B) | Metrics, artifacts, model registry |
| **Data Versioning** | DVC + Git | Dataset and pipeline versioning |
| **Data Storage** | Parquet | RL trajectories and evaluation results |
| **Pipeline Orchestration** | Prefect | Training, transfer, diagnosis flows |
| **CI/CD** | GitHub Actions | Automated tests, linting, deployment |
| **Model Serving** | FastAPI + Uvicorn | REST API for policy inference |
| **Containerization** | Docker + Docker Compose | Reproducible deployment |
| **Drift Monitoring** | Evidently | Data quality and distribution drift |
| **Infrastructure Monitoring** | Prometheus + Grafana | Latency, errors, energy metrics |
| **Explainability** | SHAP | Feature attribution for RL actions |

---

## 4. Repository Structure

```
MLOPs/
├── .github/workflows/ci.yml         # CI/CD pipeline (tests, lint, build)
├── Dockerfile                        # Container image definition
├── docker-compose.yml                # Full stack: API + Prometheus + Grafana
├── dvc.yaml, dvc.lock, params.yaml   # DVC pipeline & hyperparameters
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
│
├── configs/
│   ├── descriptors/                  # Asset descriptor YAMLs (battery, chiller, EV, etc.)
│   ├── features.yaml                 # Feature registry for XAI
│   └── scenarios.yaml                # 6 CityLearn scenario specifications
│
├── data/
│   ├── raw/                          # Raw CityLearn CSVs (DVC-tracked)
│   ├── processed/                    # Engineered feature tables
│   └── trajectories/                 # Parquet RL trajectory logs
│
├── monitoring/
│   ├── prometheus.yml                # Prometheus scrape config
│   └── grafana/                      # Dashboards and datasource provisioning
│
├── scripts/
│   ├── fetch_data.py                 # Dataset fetcher
│   ├── log_to_wandb.py               # W&B experiment logging
│   ├── run_multiseed_eval.py         # Multi-seed SAC evaluation
│   └── validate_phase1.py            # Automated deliverables audit
│
├── src/
│   ├── assets/                       # Asset descriptor schema & onboarding manager
│   │   ├── schema.py                 # AssetDescriptor (9-dim vector)
│   │   └── manager.py                # Asset registration & lookup
│   │
│   ├── compatibility/                # Transfer compatibility assessment
│   │   ├── checker.py                # 5-dimension CompatibilityChecker
│   │   ├── metrics.py                # Distance metrics (Wasserstein, cosine, etc.)
│   │   └── report.py                 # Human-readable compatibility reports
│   │
│   ├── envs/                         # Custom Gymnasium environments
│   │   ├── asset_conditioned_wrapper.py  # Prepends descriptor vector to obs
│   │   ├── custom_assets.py          # WaterHeaterEnv, DeferrableLoadEnv
│   │   ├── domain_randomization.py   # Noise injection for sim-to-real robustness
│   │   └── multi_asset_env.py        # Multi-asset environment coordinator
│   │
│   ├── explain/                      # Explainability module
│   │   ├── attributor.py             # SHAP + gradient-based attribution
│   │   ├── templates.py              # Plain-language explanation generator
│   │   └── faithfulness.py           # Automated faithfulness verification
│   │
│   ├── monitor/                      # Drift detection & data quality
│   │   ├── detectors.py              # Evidently DriftMonitor + legacy PSI/KS
│   │   ├── benchmark.py              # Drift benchmark evaluation
│   │   └── injectors.py              # Synthetic fault injection
│   │
│   ├── pipeline/                     # Prefect orchestration flows
│   │   └── flows.py                  # onboard_new_asset, train_generalist_flow
│   │
│   ├── registry/                     # Model promotion & safety gate
│   │   └── gate.py                   # W&B Model Registry + safety verification
│   │
│   ├── rle/                          # Core RL Energy Controller
│   │   ├── agents.py                 # NoControl, BasicRBC, TimeOfUseRBC
│   │   ├── features.py               # Feature engineering & non-leaking scaler
│   │   ├── build_features.py         # Feature pipeline builder
│   │   ├── forecast.py               # Load forecasting baselines
│   │   ├── run_baselines.py          # Baseline simulation runner
│   │   ├── common.py                 # Environment factory, W&B config
│   │   └── report.py                 # Evaluation report generator
│   │
│   ├── serving/                      # FastAPI model serving
│   │   └── api.py                    # /predict, /health, /compatibility, /transfer
│   │
│   ├── training/                     # RL training infrastructure
│   │   ├── generalist_sac.py         # Generalist multi-asset trainer
│   │   ├── specialist_sac.py         # Per-asset specialist trainer
│   │   └── callbacks.py              # W&B, safety, checkpoint callbacks
│   │
│   └── transfer/                     # Transfer learning module
│       ├── evaluator.py              # Zero-shot & few-shot evaluation
│       ├── diagnosis.py              # Transfer failure root-cause analysis
│       ├── adapter.py                # Action/observation/constraint adapters
│       ├── finetuner.py              # Few-shot fine-tuning
│       └── experiments.py            # E1-E6 experiment runners
│
└── tests/                            # 44 tests across 9 modules
    ├── test_assets.py                # Asset descriptor tests (5)
    ├── test_compatibility.py         # Compatibility checker tests (5)
    ├── test_env_smoke.py             # CityLearn environment tests (3)
    ├── test_envs.py                  # Custom environment tests (5)
    ├── test_explain.py               # Explainability tests (7)
    ├── test_features.py              # Feature engineering tests (5)
    ├── test_monitor.py               # Drift detection tests (5)
    ├── test_registry.py              # Safety gate tests (2)
    └── test_transfer.py              # Transfer learning tests (7)
```

---

## 5. Quickstart

### Local Development
```bash
# 1. Clone and install
git clone https://github.com/Dilraj07/MLPOS.git
cd MLPOS
pip install -r requirements.txt

# 2. Fetch datasets
python scripts/fetch_data.py

# 3. Build features
python -m src.rle.build_features

# 4. Run baselines
python -m src.rle.run_baselines

# 5. Run all tests
python -m pytest tests/ -v
```

### Docker Deployment (API + Monitoring)
```bash
docker-compose up --build
```
This starts:
- **FastAPI controller** at `http://localhost:8000` (endpoints: `/predict`, `/health`, `/compatibility/check`, `/transfer/evaluate`)
- **Prometheus** at `http://localhost:9090`
- **Grafana** at `http://localhost:3000` (default: admin/admin)

### Prefect Pipeline
```bash
# Train generalist controller
python -c "from src.pipeline.flows import train_generalist_flow; train_generalist_flow()"

# Onboard a new asset
python -c "from src.pipeline.flows import onboard_new_asset; onboard_new_asset('configs/descriptors/supercapacitor_buffer.yaml')"
```

---

## 6. Experiment Structure

| Experiment | Generalization Level | Description |
|------------|---------------------|-------------|
| E1 | L1 (Within-family) | Performance on unseen building configs of known asset types |
| E2 | L2 (Cross-family) | Leave-one-asset-family-out; zero-shot transfer |
| E3 | L3 (Few-shot) | Same held-out family, ≤500 interaction steps |
| E4 | L2 | Explanation faithfulness on held-out family |
| E5 | — | Benign vs harmful drift discrimination |
| E6 | — | OPE-only vs OPE+faithfulness gate false-promotion rate |

---

## 7. Indian Grid Context

- **Grid Carbon Intensity:** 0.716 kg CO₂/kWh (CEA, Ministry of Power)
- **Time-of-Day Tariff:** Solar off-peak ₹3.00/kWh → Evening peak ₹10.50/kWh (MSEDCL/Tata Power schedule)
- **Thermal Standard:** BEE ECBC / ISHRAE guidelines
- **Climate Zones:** ASHRAE/ISHRAE Zone 1-4 mapped to Mumbai, Delhi, Bangalore, Jaipur
