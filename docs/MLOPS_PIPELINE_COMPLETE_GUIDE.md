# End-to-End MLOps Pipeline — Detailed Architecture & Viva Guide

> **In one sentence:** Our MLOps pipeline automates the **entire lifecycle** of the generalist energy RL controller — from **DVC data versioning, validation, EDA & leakage-free features**, **5-seed SAC training & W&B tracking**, and **Prefect asset onboarding**, through **GitHub Actions CI/CD (lint, pytest, Docker smoke test, Trivy scan, W&B delivery)**, **FastAPI safe serving**, **Prometheus/Alertmanager/Grafana observability**, **Evidently/PSI drift detection**, and **human-in-the-loop Governance**.

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart LR
    DVC["1. DVC Pipeline\n(fetch, validate, EDA, features)"] --> Train["2. Generalist SAC Training\n(51-dim obs, 5 seeds, W&B)"]
    Train --> Prefect["3. Prefect & Compatibility\n(register, 5-dim check, transfer)"]
    Prefect --> Gate["4. PromotionGate & Governance\n(<=1.05x, 0 viol, AIF360, RBAC, SHA-256)"]
    Gate --> CICD["5. GitHub Actions CI/CD\n(ruff, pytest, Docker, Trivy, W&B CD)"]
    CICD --> Serve["6. FastAPI Serving :8000\n([-1,1] + SOC safety + RBC fallback)"]
    Serve --> Mon["7. Observability & Drift\n(Prometheus :9090, Grafana :3000, PSI/KS)"]
    Mon --> Loop["8. Closed-Loop Retrain\n(Alertmanager :9093 -> staged candidate)"]
    Loop --> Gate
```

---

## 2. Detailed Stage-by-Stage Walkthrough

### Stage 1 — Data Versioning, Validation, EDA & Features (`DVC`)
- **Orchestrator:** [dvc.yaml](file:///c:/Users/katha/Downloads/MLOps/dvc.yaml) (`9` DAG stages, run via `dvc repro`).
- **How data flows cleanly:**
  1. **Ingestion (`prepare`):** `scripts/fetch_data.py` caches the CityLearn 2023, 2020, and 2022 datasets into `data/raw/`. Raw CSVs are **never** committed to Git; code reads them via `src/rle/common.py:resolve_dataset_path()`.
  2. **Schema Validation (`validate_data`):** `src/data/validator.py` verifies required columns, `NaN` counts, and physical bounds, outputting `reports/data_validation.json`.
  3. **Exploratory Data Analysis (`eda`):** `src/rle/eda.py` audits `Building_*.csv` files (`count`, `missing`, `min`, `max`, `mean`, `std`), correlations, and diurnal load/solar curves (`reports/eda/EDA_SUMMARY.md`).
  4. **Leakage-Free Feature Engineering (`features`):** `src/rle/features.py` + `configs/features.yaml` generate cyclical `hour_sin/cos` & `month_sin/cos`, physical `net_load`, strictly past-only lag/rolling features (`net_load_lag_1`, `net_load_lag_24`, `net_load_rolling_peak_24h`), and train-only `StrictStandardScaler` (verified in [tests/test_features.py](file:///c:/Users/katha/Downloads/MLOps/tests/test_features.py)).

### Stage 2 — Multi-Asset RL Training & Experiment Tracking (`SAC` + `W&B`)
- **Files:** [src/training/generalist_sac.py](file:///c:/Users/katha/Downloads/MLOps/src/training/generalist_sac.py), [src/envs/custom_assets.py](file:///c:/Users/katha/Downloads/MLOps/src/envs/custom_assets.py), [src/assets/schema.py](file:///c:/Users/katha/Downloads/MLOps/src/assets/schema.py)
- **How training works:**
  1. **Unified 51-Dim Observation:** Combines **9** normalized `AssetDescriptor.to_vector()` specs (`capacity`, `power_limit`, `efficiency`, `action_min`, `action_max`, `service_requirement`, `deadline`, `response_time`, `reversible`) with **42** padded environment state features so **one** neural network controls heterogeneous assets.
  2. **Multi-Seed Statistical Rigor:** Evaluated across **5 seeds** (`[11, 22, 33, 44, 55]`), reporting `mean ± std` against 5 required baselines (`NoControlAgent = 1.000`, `BasicRBC`, `TimeOfUseRBC`, `Specialist SAC`, `Scratch SAC`) using **Leave-One-Family-Out (LOFO)** zero-leakage splits.
  3. **W&B Integration:** Streams training curves, hyperparameters, evaluation tables, and `.zip` model artifacts to team `dilraj07-r-v-c-e`, project `energy-rl-controller`.

### Stage 3 — Workflow Orchestration & Compatibility (`Prefect`)
- **Files:** [src/pipeline/flows.py](file:///c:/Users/katha/Downloads/MLOps/src/pipeline/flows.py), [src/compatibility/checker.py](file:///c:/Users/katha/Downloads/MLOps/src/compatibility/checker.py)
- **How asset onboarding works (`onboard_new_asset` flow):**
  1. **`register_asset`:** Loads and validates the target asset's YAML descriptor (`AssetDescriptor.load_yaml()`).
  2. **`CompatibilityChecker`:** Scores the unseen asset across **5 dimensions** (observation space, action space, asset dynamics, constraints, response timescale) and outputs a verdict (`direct_transfer`, `adapter_based_transfer`, `few_shot_adaptation`, or `rejected`) + predicted transfer gap.
  3. **Transfer & Diagnosis:** Runs zero-shot / few-shot (`<= 500` steps) evaluation and diagnoses any transfer gap (`src/transfer/diagnosis.py`) without altering core agent/env code.

### Stage 4 — Safety Gates & Governance (`PromotionGate`, `RBAC`, `AIF360`, `Audit`)
- **Files:** [src/registry/gate.py](file:///c:/Users/katha/Downloads/MLOps/src/registry/gate.py), [src/governance/](file:///c:/Users/katha/Downloads/MLOps/src/governance/)
- **How models are approved:**
  1. **Automated `PromotionGate`:** Blocks any candidate that violates `cost_ratio <= 1.05`, `peak_ratio <= 1.05`, `discomfort == 0.0`, or `unserved_energy == 0.0`.
  2. **IBM AIF360 Fairness Audit (`src/governance/fairness.py`):** Measures `Disparate Impact` & `Statistical Parity Difference` across residential vs. commercial/EV assets and computes `Reweighing` weights (`DI → 1.000`, `SPD → 0.000`).
  3. **RBAC & Tamper-Evident Audit:** Separates `Viewer`, `Auditor`, and `Approver` permissions via verified JWTs, and writes every event into a **SHA-256 hash-chained SQLite database** (`logs/governance.db`).

### Stage 5 — CI/CD Automation (`GitHub Actions`)
- **File:** [.github/workflows/ci.yml](file:///c:/Users/katha/Downloads/MLOps/.github/workflows/ci.yml)
- **3 Sequential Jobs:**
  1. **`test-and-validate`:** Python 3.11 + pinned `numpy==1.26.4` + `citylearn==3.0.2 --no-deps` → `ruff check src/ tests/` → cached CityLearn data + `build_features` → full `pytest` suite → schema & FastAPI/Prefect contract checks.
  2. **`container-build-and-smoke`:** Pre-seeds models → builds Docker image (`Dockerfile`) → runs container → polls `GET /ready`, `/health`, `/metadata` → runs **Trivy** (`CRITICAL, HIGH`) vulnerability scan.
  3. **`deliver` (on `main`):** Reads approved `model_id` from `models/registry_state.json`, downloads `:production` weights from **W&B** (plus rollback siblings), and publishes the verified production Docker image.

### Stage 6 — Safe Production Serving & Sandboxing (`FastAPI`)
- **Files:** [src/serving/api.py](file:///c:/Users/katha/Downloads/MLOps/src/serving/api.py), [src/serving/shadow_mode.py](file:///c:/Users/katha/Downloads/MLOps/src/serving/shadow_mode.py)
- **Runtime Guarantees:**
  1. **Simulation-Only Boundary:** Zero live electrical hardware actuation.
  2. **2-Layer Safety Projection:** Every `/predict` action is clamped to `[-1.0, +1.0]` and projected through the physical SOC feasibility clip (`10%–95%` SOC).
  3. **Fail-Closed Fallback:** If incoming telemetry has `NaN` values, stale timestamps (`> 300s`), or unmodeled schemas, `RuleBasedFallbackController` engages immediately and logs an alert.
  4. **Bounded Prometheus Cardinality:** `/metrics` uses strictly bounded labels (`asset_family`, `violation_type`, `verdict`) — never dynamic IDs or timestamps.

### Stage 7 — Containerized Monitoring Stack (`Docker Compose`)
- **File:** [docker-compose.yml](file:///c:/Users/katha/Downloads/MLOps/docker-compose.yml)
- **5 Integrated Services:**
  1. **`controller-api` (`:8000`):** FastAPI serving + `/metrics` exporter + UI (`/app/*`).
  2. **`prometheus` (`:9090`):** Scrapes `controller-api:8000/metrics` (`15d` retention) and evaluates `monitoring/alert.rules.yml`.
  3. **`alertmanager` (`:9093`):** Routes firing alerts (`P99 latency`, `drift`) to `controller-api` webhooks.
  4. **`grafana` (`:3000`):** Pre-provisioned `energy_controller.json` dashboard visualizing latency, actions, safety projections, and drift.
  5. **`traffic-simulator`:** Runs `scripts/simulate_edge_traffic.py` once `controller-api` passes its `/ready` healthcheck.

### Stage 8 — Drift Detection & Closed-Loop Retraining
- **Files:** [src/monitor/detectors.py](file:///c:/Users/katha/Downloads/MLOps/src/monitor/detectors.py), [src/monitor/continuous_monitor.py](file:///c:/Users/katha/Downloads/MLOps/src/monitor/continuous_monitor.py), [src/monitor/drift_lab.py](file:///c:/Users/katha/Downloads/MLOps/src/monitor/drift_lab.py)
- **How the closed loop works:**
  1. **Detection:** Evaluates **Evidently DataDrift** (`>= 50%`), **Bonferroni KS + PSI** (`>= 2/6` features, `PSI >= 0.20`), **Window-vs-Ref AUC** (`0.60 / 0.70`), **Data Quality** (`>= 5%` out-of-range), and **Policy Cost Impact** (`> +0.05`).
  2. **Smart Triage:** Weather shift with healthy cost (`<= +0.05`) → `WATCH`; broken sensors → `FIX PIPELINE`; degraded cost (`> +0.05`) → `RE-EVALUATE` / background retrain.
  3. **Safe Retrain (`execute_autonomous_retrain`):** Acquires `_retrain_lock`, trains a candidate `retrained_sac_<ts>`, runs `PromotionGate`, and **stages it as `RETRAIN_PENDING_APPROVAL`** — **never** auto-promoting without human **Approver** sign-off (with instant `/rollback` available).

---

## 3. Spoken Presentation Script & Viva Q&A

### 60-Second End-to-End Walkthrough
> *"Our project is a complete, closed-loop MLOps system for energy asset control:*
> *First, **DVC** (`dvc.yaml`) versions CityLearn data and orchestrates 9 stages from validation and **EDA** to leakage-free **Feature Engineering**.*
> *Second, we train a **51-dim generalist SAC** policy across 5 seeds tracked in **W&B**, and use **Prefect** to onboard unseen devices via 5-dimension compatibility checks.*
> *Third, **GitHub Actions CI/CD** runs `ruff`, `pytest`, Docker `/ready` smoke tests, and a **Trivy** security scan before pulling `:production` weights from W&B.*
> *Fourth, in production (`docker-compose.yml`), **FastAPI** serves predictions behind a deterministic **SOC safety projection** and fail-closed fallback, while **Prometheus**, **Alertmanager**, **Grafana**, and **Evidently/PSI** monitor drift.*
> *Finally, any drift-triggered retrain is checked by **`PromotionGate`** (`<= 1.05×`, `0` violations) and **IBM AIF360** fairness, then staged for human **Approver** sign-off in a **SHA-256 hash-chained** Governance log."*

### Key Teacher Q&A
- **Q: *"How do all these tools talk to each other?"*** → *"DVC feeds validated features to training; W&B stores model artifacts; Prefect orchestrates onboarding; GitHub Actions tests, scans, and delivers Docker images; FastAPI exports `/metrics` to Prometheus/Grafana; Alertmanager webhooks trigger background retraining; and Governance gates promotion."*
- **Q: *"What happens if a model fails in production or after drift?"*** → *"Live safety projection + fail-closed RBC protect assets in real time; closed-loop retraining stages a new candidate only after passing `PromotionGate`; and an Approver can rollback to the previous production model with one click."*
- **Q: *"Why isn't `Traffic Simulator` or `24h Replay` allowed to auto-promote a model?"*** → *"Per `AGENTS.md`, drift alerts or simulation runs never auto-promote — every candidate must pass all 4 safety gates and receive RBAC-verified human approval."*
