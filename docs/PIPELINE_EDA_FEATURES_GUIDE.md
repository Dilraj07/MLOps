# DVC Pipeline, CI/CD, EDA & Feature Engineering — Detailed Guide

> **Purpose:** Detailed, step-by-step viva & technical walkthrough of **how the entire MLOps pipeline works** — from raw CityLearn datasets (`DVC`), data quality & exploration (`EDA`), leakage-free `Feature Engineering`, and automated testing, Docker smoke-testing, security scanning, and W&B model delivery (`CI/CD`).

---

## 1. DVC Pipeline ([dvc.yaml](file:///c:/Users/katha/Downloads/MLOps/dvc.yaml)) — Step-by-Step

### Why We Use DVC
Git tracks code well, **not** multi-megabyte CityLearn building CSVs (`data/raw/`) or binary RL checkpoints (`.zip`). **DVC** tracks data dependencies and connects **9 reproducible stages** into a Directed Acyclic Graph (DAG):
- When you run `dvc repro`, DVC checks the file hashes of `deps` (code + config + input data).
- If only `configs/features.yaml` changed, DVC skips `prepare` / `validate_data` / `eda` and re-runs **only** `features` and downstream stages.

### Detailed Walkthrough of All 9 Stages

1. **`prepare`** (`python scripts/fetch_data.py`)
   - Downloads/caches the 3 CityLearn datasets into `data/raw/` (`citylearn_challenge_2023_phase_1`, `2020_climate_zone_1`, `2022_phase_all_plus_evs`).
   - Marked `persist: true` so DVC keeps the cached raw datasets across runs.
2. **`validate_data`** (`python -m src.data.validator --input data/raw --output reports/data_validation.json`)
   - Checks schema integrity, required columns, `NaN`/missing counts, and physical value ranges before any downstream training or feature build runs.
3. **`eda`** (`python -m src.rle.eda`)
   - Audits all `Building_*.csv` files, computes load/solar correlations, daily/weekly profiles, and EV connection patterns, and writes `reports/eda/EDA_SUMMARY.md` + `reports/eda/smoke_2023_quality.csv`.
4. **`features`** (`python -m src.rle.build_features`)
   - Reads raw data + `configs/features.yaml`, runs `src/rle/features.py` (cyclical encoding, net load, causal lags, `StrictStandardScaler`), and outputs `data/processed/features_summary.csv`.
5. **`forecast`** (`python -m src.rle.forecast`)
   - Trains/evaluates the load forecaster (`ForecastDrivenController`) on `2020_climate_zone_1` using hyperparameters from `params.yaml` and logs accuracy to `reports/forecast_metrics.csv`.
6. **`baselines`** (`python -m src.rle.run_baselines`)
   - Runs all reference controllers (`NoControlAgent`, `BasicRBC`, `TimeOfUseRBC`, `Specialist SAC`) on `2023_phase_1` and saves normalized KPI ratios to `reports/baseline_kpis.csv`.
7. **`report`** (`python -m src.rle.report`)
   - Combines `baseline_kpis.csv` and `forecast_metrics.csv` into `reports/PHASE1_EVALUATION.md`.
8. **`train_generalist`** (`python -m src.training.train_generalist_runner`)
   - Trains the multi-task generalist SAC policy (`51-dim` observation: `9` asset descriptor + `42` state) across asset descriptors in `configs/descriptors/` and `src/envs/custom_assets.py`, saving `models/generalist_sac.zip` and `models/load_forecaster.joblib`.
9. **`compatibility_check`** (`python -m src.transfer.experiments`)
   - Runs the 5-dimension `CompatibilityChecker` (`src/compatibility/checker.py`) across all asset descriptors and outputs `reports/experiments/E5_compatibility.csv`.

---

## 2. CI/CD Pipeline ([.github/workflows/ci.yml](file:///c:/Users/katha/Downloads/MLOps/.github/workflows/ci.yml)) — Step-by-Step

### When It Runs
- **CI** runs on every **`push`** (`main`, `feature/**`, `phase2`, `updates-phase2`), **`pull_request`** to `main`, and manual **`workflow_dispatch`**.
- **CD (`deliver`)** runs **only** on pushes to `main` (or manual dispatch) **after** both CI jobs pass.

### Job 1 — `test-and-validate` (`Code Quality & Test Suite`)
1. **Environment & Pinned Dependencies:** Spins up `ubuntu-latest` with **Python 3.11**, installs CPU PyTorch, and pins `numpy==1.26.4`, `scikit-learn<=1.2.2`, `gymnasium==0.28.1`, `stable-baselines3==2.0.0`, and `citylearn==3.0.2 --no-deps` (prevents C-extension ABI crashes).
2. **Linting (`ruff check src/ tests/`):** Fails the build immediately if any syntax, import, or style error exists.
3. **Data Cache & Feature Build:** Restores `data/raw` from GitHub Actions cache (`citylearn-datasets-v3.0.2`), runs `scripts/fetch_data.py` and `python -m src.rle.build_features`.
4. **Full Automated Test Suite (`pytest tests/ -v --tb=short`):** Runs all unit & integration tests (assets, compatibility, features, drift, closed-loop retrain, governance, RBAC/JWT auth, FastAPI endpoints).
5. **Schema & Contract Verification:** Runs `src.data.validator`, `src.rle.forecast`, `src.rle.report`, and imports `CompatibilityChecker`, `TransferFailureDiagnoser`, `ExplanationGenerator`, `Prefect` flows, and `FastAPI app` to guarantee zero broken module contracts.

### Job 2 — `container-build-and-smoke` (`Docker Build & Readiness Smoke Test`)
*Runs only if Job 1 succeeds (`needs: test-and-validate`).*
1. **Model Seeding:** Trains a baseline generalist checkpoint (`python -m src.training.train_generalist_runner`) so the test container has real weights to load.
2. **Docker Build:** Uses Docker Buildx to build `energy-controller-api:${{ github.sha }}` from `Dockerfile`.
3. **Live Container Smoke Test:** Starts the container (`docker run -d -p 8000:8000`), polls `http://localhost:8000/ready` up to 30 times until healthy, and verifies `GET /health` and `GET /metadata` return `200 OK`.
4. **Security Vulnerability Scan (`Trivy`):** Scans the built container image for `CRITICAL` and `HIGH` OS/library vulnerabilities.

### Job 3 — `deliver` (`Build, Verify & Publish Production Image`)
*Runs only on `main` after both CI jobs pass (`needs: [test-and-validate, container-build-and-smoke]`).*
1. **Reads Approved Production Model:** Inspects `models/registry_state.json` to get the exact `model_id` and `model_path` approved by `PromotionGate` + human Approver.
2. **Downloads `:production` Weights from W&B:** Authenticates with `WANDB_API_KEY`, fetches `dilraj07-r-v-c-e/energy-rl-controller/<model_id>:production` (verifying the `production` alias and digest), plus sibling/rollback checkpoints so `/registry/activate` and `/registry/rollback-previous` work inside the container.
3. **Publishes Production Image:** Packages the verified code + production weights into the final container image.

---

## 3. Exploratory Data Analysis — EDA ([src/rle/eda.py](file:///c:/Users/katha/Downloads/MLOps/src/rle/eda.py), [notebooks/01_eda.ipynb](file:///c:/Users/katha/Downloads/MLOps/notebooks/01_eda.ipynb))

### How EDA Works
1. **Dataset Quality Audit (`audit_dataset_quality`):** Reads every `Building_*.csv` in the CityLearn dataset and computes per-column `count`, `missing`, `missing_pct`, `mean`, `std`, `min`, and `max`, saving them to `reports/eda/<scenario>_quality.csv`.
2. **Load & Solar Correlation Analysis:** Computes correlations between `outdoor_temp_c`, `solar_generation`, `cooling_demand`, and `non_shiftable_load`.
3. **Temporal & EV Profile Aggregations:** Aggregates hourly/daily/weekly demand curves and EV arrival/departure patterns, generating EDA plots and `reports/eda/EDA_SUMMARY.md`.

### How EDA Directly Shaped Our Architecture
- **24-hour & seasonal periodicity** → led to **cyclical `(sin, cos)` time features**.
- **Peak evening demand (`17:00–21:00`) coinciding with high TOU tariffs** → showed why a naive price rule causes rebound spikes when charging off-peak, motivating our **joint cost + peak RL reward** and **1.05× Peak Gate**.
- **Heterogeneous asset scales** (5 kW battery vs 50 kW chiller vs 7 kW EV) → motivated normalizing asset specs into the **9-dim `AssetDescriptor`**.

---

## 4. Feature Engineering ([src/rle/features.py](file:///c:/Users/katha/Downloads/MLOps/src/rle/features.py), [configs/features.yaml](file:///c:/Users/katha/Downloads/MLOps/configs/features.yaml))

### Step-by-Step Feature Pipeline
1. **Cyclical Time Encoding (`add_temporal_features`):**
   - Transforms `hour` (`0–23`) and `month` (`1–12`) into `hour_sin`, `hour_cos`, `month_sin`, `month_cos` ($\sin^2 + \cos^2 = 1$).
   - **Why:** Prevents the midnight wrap-around jump (`23:00` and `00:00` are 1 hour apart, not 23 units apart).
2. **Physical Net Load (`compute_net_load`):**
   - `net_load = non_shiftable_load + cooling_demand + dhw_demand - solar_generation`.
   - **Why:** Represents actual grid power demand; negative values identify rooftop PV surplus available for free battery charging.
3. **Causal Lag & Rolling Peak Features (`add_lag_features`):**
   - Computes `net_load_lag_1` (previous hour), `net_load_lag_24` (same hour yesterday), and `net_load_rolling_peak_24h` (max load over the past 24 hours).
   - **Strict Anti-Leakage Guarantee:** Uses only past rows (`<= t`). Proven by `test_lag_features_no_future_leakage` in [tests/test_features.py#L44-L56](file:///c:/Users/katha/Downloads/MLOps/tests/test_features.py#L44-L56).
4. **Leakage-Free Standardization (`StrictStandardScaler`):**
   - Fits mean/std **only** on the training split and transforms validation/test splits (`test_scaler_no_test_leakage` in [tests/test_features.py#L58](file:///c:/Users/katha/Downloads/MLOps/tests/test_features.py#L58)).
5. **51-Dim Unified RL Observation (`AssetDescriptor.to_vector()` + State):**
   - **9-dim Asset Descriptor:** `[capacity, power_limit, efficiency, action_min, action_max, service_requirement, deadline, response_time_enc, reversible]`.
   - **42-dim Padded State Vector:** `[soc, price, net_load, hour_sin, hour_cos, availability, ...]` padded to 42 dims so **one** `51-dim` generalist policy works across all asset families.

---

## 5. Spoken Presentation Script & Teacher Q&A

### 60-Second Spoken Walkthrough
> *"Our project follows a strict end-to-end MLOps pipeline:*
> *First, **DVC** (`dvc.yaml`) orchestrates 9 reproducible stages — fetching CityLearn datasets, validating schemas, running **EDA** (`audit_dataset_quality` + diurnal/correlation analysis), and building **Features** (`sin/cos` cyclical time, physical net load, causal 24h lags, and leakage-free `StrictStandardScaler` verified in `tests/test_features.py`).*
> *Those features feed our **51-dimensional generalist SAC model** (`9` asset descriptor numbers + `42` state numbers), which is evaluated against baselines and checked for 5-dimension compatibility.*
> *Finally, every code push triggers **GitHub Actions CI/CD** (`.github/workflows/ci.yml`): Job 1 runs `ruff` linting and `pytest`; Job 2 builds the Docker container, polls `/ready` live, and runs a **Trivy** security scan; and Job 3 (`deliver`) pulls the **approved `:production` weights from W&B** (`registry_state.json`) to publish the production image."*

### Quick Teacher Q&A
- **Q: *"How do you know your features don't leak future data?"*** → *"Our lag and rolling-peak features only read backward, and `StrictStandardScaler` fits strictly on the train split — both are tested in `tests/test_features.py` by mutating future rows and asserting past features stay identical."*
- **Q: *"How does CD know which model to put in the Docker image?"*** → *"Job 3 reads `models/registry_state.json` (which only updates after `PromotionGate` and an Approver approve a model) and downloads that exact `:production` artifact from W&B."*
- **Q: *"Why pin `numpy==1.26.4` and install `citylearn==3.0.2 --no-deps`?"*** → *"To avoid NumPy 2.x / scikit-learn C-extension binary incompatibilities across CityLearn, Gymnasium, and Stable-Baselines3."*
