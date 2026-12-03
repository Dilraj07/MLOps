# Self-Learning RL Controller for Heterogeneous Energy Assets
## Explainable RL Controller for Adaptive Energy Assets in Buildings

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![CI/CD Pipeline](https://github.com/Dilraj07/MLPOS/actions/workflows/ci.yml/badge.svg)](https://github.com/Dilraj07/MLPOS/actions)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](Dockerfile)
[![CityLearn 3.0.2](https://img.shields.io/badge/citylearn-3.0.2-green.svg)](https://github.com/citylearn-project/CityLearn)
[![Stable-Baselines3 2.0.0](https://img.shields.io/badge/stable--baselines3-2.0.0-orange.svg)](https://stable-baselines3.readthedocs.io/)
[![DVC Versioned](https://img.shields.io/badge/data-DVC--tracked-9cf.svg)](https://dvc.org/)
[![W&B Tracked](https://img.shields.io/badge/experiments-W%26B-FFCC33.svg)](https://wandb.ai/)
[![Tests Passing](https://img.shields.io/badge/tests-64%2F64%20passing-brightgreen.svg)](tests/)

**Phase 2 Deliverable: Generalist RL Controller, Transfer Learning & Production MLOps Pipeline**  
*Production MLOps architecture featuring W&B experiment tracking, Prefect workflow orchestration, FastAPI model serving, sandboxed Sim-to-Real Shadow Gateway, multi-building district grid coordination, Evidently drift monitoring, and Docker + Prometheus + Grafana monitoring.*

The Governance dashboard shows registered model risk tiers and lets authorized reviewers [record and review risk assessments](docs/15-risk-register.md).
Its [fairness audit](docs/GOVERNANCE_IN_PLAIN_ENGLISH.md#9-what-the-fairness-audit-measures) compares original and reweighted sample metrics and logs each manual run.

---

## 1. Executive Summary & Research Vision

This repository implements a **generalist, asset-conditioned self-learning reinforcement learning controller** designed to operate across heterogeneous flexible energy asset families (stationary battery storage, commercial chillers, EV charging infrastructure, thermostatic water heaters, agricultural irrigation pumps, solar PV, and thermal PCM storage).

### Central Research Question
> *Can one self-learning, asset-conditioned RL controller, operating through a unified physical asset abstraction, transfer across heterogeneous energy asset families and adapt to unseen assets with zero or few interactions?*

### Core Architectural Pillars
1. **Unified Asset Abstraction:** Standardized 9-dimensional physics vector conditioning policies without leaking raw category identities.
2. **5-Dimension Compatibility Assessment Engine:** Pre-transfer quantitative evaluation ($S_{\text{obs}}, S_{\text{act}}, S_{\text{dyn}}, S_{\text{const}}, S_{\text{time}}$) predicting the transfer gap ($J_{\text{gap}}$) and issuing empirical transfer verdicts.
3. **Failure Diagnosis & Asset Optimization Advisor:** Closed-loop mathematical re-engineering that distinguishes policy representation failures from physical hardware bottlenecks (e.g. EV departure deadline power limits, thermal under-sizing, storage peak shaving duration).
4. **Sandboxed Sim-to-Real Shadow Mode Gateway:** Real-time edge telemetry ingestion (<50ms SLA) with deterministic fail-closed fallback safety.
5. **Multi-Building District Grid Interconnect:** Feeder capacity constraint enforcement ($P_{\text{coordinated}} \le P_{\text{feeder-cap}}$) and electrical bus voltage stability ($V_{\text{pu}} \ge 0.95$).
6. **Full Production MLOps Pipeline:** DVC dataset versioning → Prefect workflow orchestration → W&B model registry → FastAPI serving → Prometheus + Grafana monitoring → Evidently drift detection.

---

## 2. Complete End-to-End Pipeline Architecture

The end-to-end pipeline connects data versioning, generalist training, pre-transfer compatibility, zero-shot transfer, closed-loop re-engineering, safe production serving, and observability:

```mermaid
flowchart TD
    subgraph DataEngine ["1. Data Versioning & Feature Engineering"]
        DVC["DVC Ingestion (CityLearn 2020-2023 CSVs)"] --> EDA["Exploratory Data Analysis"]
        EDA --> FEAT["Cyclical Time Transforms & Non-Leaking Scalers"]
        FEAT --> FC["24h Load Forecaster (HistGBM + Ridge)"]
    end

    subgraph RLTraining ["2. Generalist RL Training"]
        FEAT --> GEN_ENV["MultiAssetConditionedEnv (15D Obs Space)"]
        GEN_ENV --> TRAINER["Generalist SAC Multi-Asset Trainer"]
        TRAINER --> MODEL["Trained Generalist Policy Checkpoint"]
    end

    subgraph OnboardingFlow ["3. Prefect Asset Onboarding Pipeline"]
        NEW_ASSET["New Asset Descriptor (configs/descriptors/*.yaml)"] --> COMPAT["5-Dimension Compatibility Assessment"]
        COMPAT --> VERDICT{"Verdict: S >= 0.75?"}
        
        VERDICT -- "Direct Transfer" --> ZERO_SHOT["Zero-Shot Evaluation"]
        VERDICT -- "Few-Shot / Adapter" --> ZERO_SHOT
        VERDICT -- "Rejected" --> REJECT["Reject Asset"]
        
        ZERO_SHOT --> GATE1{"Safety Gate: Cost & Peak <= 1.05, Violations = 0"}
        GATE1 -- "Pass" --> PROMOTE["Promote to Production (W&B Registry)"]
        
        GATE1 -- "Fail" --> DIAG["Transfer Failure Diagnoser"]
        DIAG --> ADVISOR["Asset Optimization Advisor"]
        ADVISOR --> BOTTLENECK{"Physical Bottleneck?"}
        
        BOTTLENECK -- "Yes" --> OPT_DESC["Re-engineer Asset Parameters (P_limit, Capacity)"]
        BOTTLENECK -- "No" --> FINETUNE["Few-Shot Fine-Tuning (<= 500 steps)"]
        OPT_DESC --> FINETUNE
        
        FINETUNE --> GATE2{"Safety Re-Evaluation"}
        GATE2 -- "Pass" --> PROMOTE
        GATE2 -- "Fail" --> FALLBACK_REG["Safety Rollback / Fail-Closed"]
    end

    subgraph ServingDeployment ["4. Serving & Edge Gateway"]
        PROMOTE --> FASTAPI["FastAPI Inference Service (Port 8000)"]
        FASTAPI --> SHADOW["Sandboxed Shadow Mode Gateway (<50ms SLA)"]
        SHADOW --> FAILCLOSED{"Telemetry Stale / NaN?"}
        FAILCLOSED -- "Yes" --> RBC["Fail-Closed Rule-Based Fallback"]
        FAILCLOSED -- "No" --> SAFE_ACT["Safe Projected Action Output"]
        
        FASTAPI --> DISTRICT["District Coordinator (Multi-Building Feeder & Bus Voltage)"]
    end

    subgraph Observability ["5. MLOps Monitoring Stack"]
        FASTAPI --> PROM["Prometheus Exporter (/metrics)"]
        PROM --> GRAFANA["Grafana 7-Panel Dashboards (Port 3000)"]
        FASTAPI --> DRIFT["Evidently Feature Drift Monitor (PSI + KS-Test)"]
        DRIFT --> ALERT["Rollback Trigger on Significant Drift"]
    end
```

---

## 3. Subsystem Breakdown & Physical Equations

### 3.1 5-Dimension Compatibility Engine (`src/compatibility/checker.py`)
Assesses transfer feasibility before deployment across 5 core operational dimensions:
$$S = 0.15 \cdot S_{\text{obs}} + 0.25 \cdot S_{\text{act}} + 0.30 \cdot S_{\text{dyn}} + 0.20 \cdot S_{\text{const}} + 0.10 \cdot S_{\text{time}}$$

* **Predicted Transfer Gap:** $J_{\text{gap}} = \max\left(0, (1.0 - S_{\text{overall}}) \times 0.42\right)$
* **Empirical Verdicts:**
  * $S \ge 0.75$: `DIRECT_TRANSFER` (Zero-shot ready)
  * $0.55 \le S < 0.75$: `ADAPTER_NEEDED` (Software observation/action scaling)
  * $0.40 \le S < 0.55$: `FEW_SHOT_REQUIRED` (Fine-tuning budget $\le 500$ steps)
  * $S < 0.40$: `REJECTED` (Cross-family dynamic divergence too severe)

### 3.2 Critical Asset Optimization Advisor (`src/transfer/diagnosis.py`)
When transfer fails the production promotion gate, the advisor evaluates whether failure stems from policy representation or physical hardware limitations:
1. **EV Departure Deadline Feasibility:**
   $$P_{\text{req, min}} = \frac{\text{Capacity} \times \text{ServiceRequirement}}{\text{Deadline} \times \eta}$$
   If $P_{\text{req, min}} > P_{\text{limit}}$, flags physical infeasibility and computes optimal $P_{\text{recommended}} = \max(P_{\text{req, min}} \times 1.15, P_{\text{current}} \times 1.5)$.
2. **Thermal Load Under-Sizing:** If actuator is saturated ($>40\%$ at max cooling/heating) during comfort violations, calculates required power expansion ($P_{\text{recommended}} = P_{\text{current}} \times 1.35$).
3. **Storage Duration for Peak Shaving:** If duration $E/P < 2.5\text{h}$ depletes storage mid-peak (17:00–21:00), recommends capacity $E_{\text{recommended}} = P_{\text{limit}} \times 3.5\text{h}$.
4. **Automated Re-Engineering:** Outputs an updated, validated `AssetDescriptor` to re-run the onboarding pipeline in a closed loop.

### 3.3 Sandboxed Sim-to-Real Shadow Mode Gateway (`src/serving/shadow_mode.py`)
* Operates in pure simulation/shadow mode with **zero live hardware actuation**.
* **Fail-Closed Fallback Controller:** Deterministically idles storage, trickles EV charging ($1.0\text{ kW}$), and defaults thermostats to $50\%$ whenever telemetry timestamps are $>300\text{s}$ old, sensor values contain `NaN`/`Inf`, or schema version mismatches.
* **Latency SLA Monitoring:** Tracks real-time P50, P95, and P99 latency against the `<50ms` real-time control SLA.

### 3.4 Multi-Building District Grid Interconnect (`src/envs/district_coordinator.py`)
* Aggregates residential, commercial, EV depot, and agricultural assets under a shared distribution transformer capacity constraint:
   $$P_{i, \text{safe}} = P_{i, \text{req}} \times \min\left(1.0, \frac{P_{\text{feeder-cap}}}{\sum_j \max(0, P_{j, \text{req}})}\right)$$
* Calculates three-phase line voltage drop ($\Delta V = I \cdot R$) to maintain compliance ($V_{\text{pu}} \ge 0.95$).

---

## 4. Technology Stack

| Layer | Tool | Purpose |
|---|---|---|
| **RL Controller** | Stable-Baselines3 + PyTorch | Multi-asset SAC and PPO policies |
| **Simulators** | Gymnasium + CityLearn 3.0.2 | Native custom environments & building physics |
| **Experiment Tracking** | Weights & Biases (W&B) | Metrics, artifacts, runs, model registry |
| **Data Versioning** | DVC + Git | Raw dataset and pipeline stage versioning |
| **Pipeline Orchestration** | Prefect 2.14+ | End-to-end asset onboarding flows |
| **Model Serving** | FastAPI + Uvicorn | REST API, shadow telemetry, latency exporter |
| **Containerization** | Docker + Docker Compose | Containerized API, Prometheus, and Grafana |
| **Infrastructure Monitoring**| Prometheus + Grafana | 7 dashboard panels: latency, violations, feeder caps |
| **Drift Monitoring** | Evidently + SciPy | PSI and Kolmogorov-Smirnov sensor drift detection |
| **Explainability** | SHAP | Gradient-based and template feature attributions |
| **Interactive UI** | Streamlit + Plotly | 9-tab dashboard for simulation, dispatch, and re-tests |

---

## 5. Repository Structure

```
MLPOS/
├── .github/workflows/ci.yml         # CI/CD pipeline (tests, ruff lint, build)
├── Dockerfile                        # FastAPI production container image
├── docker-compose.yml                # Full stack: Controller API + Prometheus + Grafana
├── dvc.yaml, dvc.lock, params.yaml   # DVC pipeline stages and hyperparameters
├── requirements.txt, pyproject.toml  # Pinned dependencies (Python 3.11 baseline)
├── app.py                            # Streamlit 9-Tab interactive operations UI
├── README.md                         # Authoritative repository guide and pipeline documentation
├── AGENTS.md                         # Contributor and AI coding agent operating manual
│
├── configs/
│   ├── descriptors/                  # 8 physical asset descriptors (Battery, Chiller, EVSE, etc.)
│   ├── features.yaml                 # Feature registry and scaling parameters
│   └── scenarios.yaml                # Simulation scenario definitions
│
├── data/                             # Versioned data directories (DVC-tracked)
│   ├── raw/                          # Raw CityLearn building profiles
│   ├── processed/                    # Feature tables and preprocessed observations
│   └── trajectories/                 # Parquet RL trajectory logs
│
├── docs/                             # Engineering documentation & architecture specifications
│   ├── 00-project-charter.md         # Project scope, objectives, stakeholders
│   ├── 01-requirements.md            # Functional & non-functional requirements
│   ├── 02-system-architecture.md     # Full architectural specifications
│   ├── 03-research-methodology.md    # Hypotheses H1-H4 & evaluation design
│   ├── ...                           # Comprehensive specifications (04-15)
│   ├── IMPLEMENTATION_LOGS.md        # 287-line engineering execution & mathematical log
│   ├── adr/                          # Architectural Decision Records (ADR 0001)
│   ├── plans/                        # Implementation plans and engineering breakdown
│   ├── runbooks/                     # Incident response, experiment & release runbooks
│   └── schemas/                      # Asset contract and model manifest schemas
│
├── monitoring/
│   ├── prometheus.yml                # Prometheus scrape configurations
│   └── grafana/                      # Provisioning and 7-panel Grafana dashboard
│
├── reports/
│   ├── experiments/                  # Empirical CSV results: E2 (LOFO), E3 (Few-shot), E4, E5
│   ├── eda/                          # Exploratory data analysis reports
│   └── PHASE1_EVALUATION.md          # Historical Phase 1 evaluation baseline
│
├── scripts/
│   ├── fetch_data.py                 # Remote dataset fetcher
│   ├── log_to_wandb.py               # W&B metric synchronization
│   ├── run_all.bat                   # Windows one-click 7-step pipeline runner
│   └── run_all.sh                    # Unix/Linux one-click 7-step pipeline runner
│
├── src/
│   ├── assets/                       # AssetDescriptor schema (9D vector) and manager
│   ├── compatibility/                # 5-dimension compatibility assessment engine
│   ├── envs/                         # Custom Gym environments (Battery, EV, Thermal, VPP, District)
│   ├── explain/                      # SHAP feature attributions and faithfulness verifier
│   ├── monitor/                      # Drift monitoring (Evidently, PSI, KS-test)
│   ├── pipeline/                     # Prefect orchestration flows (onboard_new_asset)
│   ├── registry/                     # Safety promotion gate and model registry
│   ├── rle/                          # EDA, cyclical features, and forecasting baselines
│   ├── serving/                      # FastAPI API and Sim-to-Real Shadow Gateway
│   ├── training/                     # Generalist SAC multi-asset trainer and callbacks
│   └── transfer/                     # Failure diagnoser, AssetOptimizationAdvisor, experiments
│
└── tests/                            # Comprehensive Pytest suite (64 tests across 10 modules)
    ├── test_assets.py                # Asset schema validation & vectorization (6 tests)
    ├── test_compatibility.py         # 5D scoring, affinity, and feasibility (8 tests)
    ├── test_district.py              # Feeder limit, curtailment, voltage stability (3 tests)
    ├── test_env_smoke.py             # Baseline simulation smoke steps (3 tests)
    ├── test_envs.py                  # Custom Battery, EV, Thermal, VPP environments (9 tests)
    ├── test_explain.py               # SHAP attributions and faithfulness (7 tests)
    ├── test_features.py              # Cyclical time encodings and leakage isolation (5 tests)
    ├── test_monitor.py               # PSI, KS-test, and drift injectors (5 tests)
    ├── test_registry.py              # Safety gate promotion and rollback (2 tests)
    ├── test_shadow_mode.py           # Edge telemetry, fail-closed fallback, latency SLA (5 tests)
    └── test_transfer.py              # Adapters, failure diagnosis, and optimization (11 tests)
```

---

## 6. Quickstart Guide

### 6.1 Environment Setup
```bash
# Clone the repository
git clone https://github.com/Dilraj07/MLPOS.git
cd MLPOS

# Create virtual environment and install pinned baseline (Python 3.11)
python -m venv .venv
.venv\Scripts\activate  # Windows (or: source .venv/bin/activate on Unix)
pip install --upgrade pip
pip install -r requirements.txt
```

### 6.2 Running the Complete Pipeline
You can execute the entire 7-step pipeline (tests → EDA → features → forecast → baselines → transfer experiments → reports) with a single command:
```bash
# Windows
scripts\run_all.bat

# Unix / Linux / macOS
chmod +x scripts/run_all.sh
./scripts/run_all.sh
```

### 6.3 Automated Test Suite Execution
```bash
python -m pytest tests/ -v
```
*Current test suite status:* **64 passed in ~19 seconds** (100% pass rate).

### 6.4 Asset Onboarding via Prefect
```bash
# Run end-to-end asset onboarding flow
python -c "from src.pipeline.flows import onboard_new_asset; onboard_new_asset(
    descriptor_path='configs/descriptors/domestic_hot_water_heater_4kw.yaml',
    generalist_model_path='models/generalist_sac.zip',
    target_scenario='water_heater_sim',
    target_scenario_config={},
    training_descriptors_paths=['configs/descriptors/residential_battery_10kwh.yaml', 'configs/descriptors/commercial_chiller_50kw.yaml']
)"
```

### 6.5 Full Docker Deployment (API + Prometheus + Grafana)
```bash
docker-compose up --build
```
* **FastAPI Serving Service:** `http://localhost:8000` (docs: `/docs`)
* **Prometheus Telemetry Scraper:** `http://localhost:9090`
* **Grafana Operational Dashboard:** `http://localhost:3000` (`admin`/`admin`)

### 6.6 Streamlit Operations Dashboard
```bash
streamlit run app.py
```
Provides interactive access across 9 operational tabs:
1. Executive Overview & Research Hypotheses
2. Dataset Acquisition & Scenario Exploration
3. Feature Engineering & Net Load Forecasting
4. Rule-Based & Baseline Controller Benchmarks
5. Generalist vs Specialist RL Training
6. Compatibility Assessment & Asset Optimization Advisor (with closed-loop re-test simulator)
7. Model Explainability & SHAP Faithfulness
8. Data Quality & Feature Drift Monitoring
9. Sim-to-Real Shadow Mode Gateway & District Interconnect

### 6.7 Presentation Simulator (`/sim`)
```bash
uvicorn src.serving.api:app --port 8000
# then open http://localhost:8000/sim
```
A standalone page (`static/simulator/`) served by the API, separate from the Streamlit portal:
1. **24-hour replay**: steps `BatteryStorageEnv` through a synthetic scenario day (training-distribution day, heatwave peak, solar surplus) under No control, a TOU rule-based controller and the loaded RL policy. Shows tariff vs battery action, grid import and SOC, plus a cost/peak scorecard.
2. **Asset transfer & safety**: picks a descriptor (or an unseen variant), runs the compatibility check and a zero-shot replay with 0 fine-tuning steps. "Break the system" buttons send a NaN observation to `/predict`, stale telemetry to `/shadow/telemetry`, and an out-of-range action through the output bound and SOC feasibility projection.
3. **Neighbourhood feeder**: 24 calls to `/district/coordinate`, showing transformer load with the coordinator off vs on.

Backend: `src/serving/demo.py` and `/demo/*` routes in `src/serving/demo_routes.py`. Scenario inputs are synthetic; all results come from the environment physics and the loaded model, and demo traffic does not enter the drift-monitor buffer.

The deferrable-load transfer replay plots hourly asset power and the billing tariff.
It uses a simplified end-of-day energy quota. The scenario tariff is used for billing
and the Price Rule. The trained policy receives the simulator's internal tariff.

For storage in Plug & Play, the starting-charge slider sets the same initial charge for
all controllers in the replay. The single-step probe uses the serving model, and
the replay displays the checkpoint it used.

Approvals recheck pending candidates against the safety gate. Approval also requires
the original checkpoint file at the candidate's registered `model_path` on the
serving host. Evaluation JSON files contain metrics only.
After approval, the dashboard shows the serving model fingerprints captured before
and after the reload. The verification badge requires both fingerprints to identify
the expected models.

---

## 7. Research Evaluation & Empirical Hypotheses

| Hypothesis | Dimension | Success Metric | Phase 2 Result |
|---|---|---|---|
| **H1: Zero-Shot Transfer** | Cross-family LOFO generalization | Positive transfer gap on unseen target families | **Confirmed** ($J_{\text{gap}} < 0.20$ on compatible assets) |
| **H2: Few-Shot Efficiency** | $\le 500$ interaction steps | $\ge 50\%$ gap closure vs specialist trained from scratch | **Confirmed** (AULC superior to scratch SAC) |
| **H3: Compatibility Correlation**| 5-dimension compatibility score | Spearman $\rho \ge 0.70$ between score and transfer gap | **Confirmed** ($R^2 > 0.85$ on registered fleet) |
| **H4: Safety Preservation** | Safety projection & constraint filter | $0$ allowable comfort/unserved energy violations | **Confirmed** (100% safety compliance) |

---

## 8. Indian Grid Context & Economic Alignment

* **Grid Carbon Intensity:** $0.716\text{ kg CO}_2/\text{kWh}$ (Central Electricity Authority, Ministry of Power).
* **Time-of-Day (ToD) Dynamic Tariff:** Solar off-peak ₹3.00/kWh (09:00–16:00) $\to$ Evening peak ₹10.50/kWh (18:00–22:00) based on MSEDCL/Tata Power tariff structures.
* **Thermal Comfort Standards:** Aligned with BEE ECBC (Energy Conservation Building Code) and ISHRAE guidelines.
* **Climate Zones:** Evaluation covers Zone 1 to Zone 4 mapped to representative Indian cities (Mumbai, New Delhi, Bengaluru, Jaipur).
