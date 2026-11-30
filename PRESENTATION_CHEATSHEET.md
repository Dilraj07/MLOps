# 🎯 Final Project Presentation & Viva Defense Cheat Sheet

> **Project:** AI-Based Energy Conservation Awareness System — RL Controller for Adaptive Energy Assets  
> **Repository:** `Dilraj07/MLPOS` | **Branch:** `main` | **Runtime:** Python 3.11  
> **How to use this guide:** Follow the **6 sequential phases** below. Each phase gives you **What to Open**, **What to Say (Script)**, **Where to Point in Code**, and **Cross-Questions & Knockout Answers**.

---

## 📌 Flow Overview at a Glance

| Phase | Topic | Key Deliverables |
|---|---|---|
| **0** | **Introduction & Problem Statement** | 60-second pitch, Core problem, Research objective, 3 goals |
| **1** | **W&B Model Registry** | UI Dashboard, Model Lineage, `src/registry/gate.py`, Artifact versioning |
| **2** | **Registry File (`registry_state.json`)** | Production Model, Zero-Violation Safety Gate, Rollback History |
| **3** | **Tests & Quality Checks** | 99/99 Pytest suite, 5 critical tests, `ruff` lint check, Data validation report |
| **4** | **FastAPI Serving & Testing** | `/health`, `/predict` (51 features), 422 protection explanation, Safety Shield |
| **5** | **Docker Architecture** | Container concept, `Dockerfile`, `docker-compose.yml` (5 services) |
| **6** | **Tool Selection & Alternatives** | Why SAC, FastAPI, W&B, Prometheus/Grafana, Ruff, Docker vs rivals |

---

## 0️⃣ Phase 0: Introduction & Problem Statement (PS)

### A. The 60-Second Opening Pitch (What to Say Verbatim)
> *"Good morning / afternoon. Our project is titled **'AI-Based Energy Conservation Awareness System — Self-Learning RL Controller for Adaptive Energy Assets'**.*
>
> *Today, commercial and residential buildings consume over **30% of global electricity**. With volatile, dynamic electricity tariffs and fluctuating renewable solar generation, traditional static rule-based controllers fail to adapt. Moreover, existing Reinforcement Learning solutions are **narrow and siloed**: if you train an RL model for a stationary battery, it cannot control an electric vehicle charger or a thermal chiller without collecting weeks of new data and retraining from scratch.*
>
> *Our project addresses this fundamental research question:*
> **'Can a single, asset-conditioned RL controller transfer across heterogeneous energy asset families and adapt to unseen devices with zero or few interactions?'**
>
> *We solve this through three pillars:*
> 1. *A **Universal 9-Dimensional Physical Asset Descriptor** that enables true **zero-shot transfer** across different energy devices.*
> 2. *A **Strict Safety Projection Layer** that mathematically guarantees zero occupant discomfort and zero battery over-discharge.*
> 3. *An **End-to-End Production MLOps Pipeline** — from data validation to model governance, automated safety gates, sub-millisecond FastAPI serving, and continuous drift monitoring.*
>
> *Now, I will walk you through our end-to-end architecture, starting with our Model Governance in Weights & Biases."*

### B. Core Problem vs Our Solution at a Glance

| Problem in Existing Systems | Our MLOps & RL Solution |
|---|---|
| **Siloed Models:** Each hardware device (battery, EV, HVAC) requires training a separate model from scratch. | **Universal Physics Descriptor:** 9-dimensional physics vector allows **one generalist model** to transfer **zero-shot** to unseen devices. |
| **No Safety Guarantees:** Standard RL explores by trial-and-error, causing blackouts or thermal violations. | **Deterministic Safety Shield:** Physics projection layer clamps actions to safe boundaries $[-1.0, 1.0]$ with zero tolerance. |
| **Fragile Deployments:** Academic notebooks that crash on dirty data, unversioned models, and silent drift. | **Production MLOps Pipeline:** DVC data tracking, W&B Model Registry, 99 automated tests, Dockerized microservices, and Prometheus/Grafana observability. |

---

## 1️⃣ Phase 1: Weights & Biases (W&B) & Model Registry

### A. What to Open & Show
* **URL:** [wandb.ai](https://wandb.ai) &rarr; Entity: `dilraj07-r-v-c-e` &rarr; Project: `energy-rl-controller` &rarr; Click **"Model Registry"** (left sidebar).
* **Code to Show:** [src/registry/gate.py](file:///c:/Users/katha/Desktop/MLOPs/src/registry/gate.py#L17-L80) & [src/training/callbacks.py](file:///c:/Users/katha/Desktop/MLOPs/src/training/callbacks.py)

### B. What to Say (30-Second Script)
> *"We use Weights & Biases as our centralized MLOps control plane. Instead of just saving `.zip` files on disk, W&B gives us complete **model lineage, artifact versioning, and governance**. Every training run logs hyperparameters, reward curves, and checkpoint artifacts with SHA-256 digests. Only models that pass our automated safety gate earn the `Production` stage tag in the registry."*

### C. Where to Point in Code
* [src/registry/gate.py Line 17-45](file:///c:/Users/katha/Desktop/MLOPs/src/registry/gate.py#L17-L45): `PromotionGate` class initializing W&B project `energy-rl-controller` and threshold constraints.
* [src/registry/gate.py Line 80-110](file:///c:/Users/katha/Desktop/MLOPs/src/registry/gate.py#L80-L110): `promote_candidate()` method logging artifacts to W&B and linking to the registered collection.

### D. Top Examiner Cross-Questions & Crisp Answers
* **Q1: Why do you need a Model Registry when you already have Git?**
  * *Answer:* *"Git tracks source code (text diffs). Git is not built for multi-gigabyte binary model weights, hyperparameter runs, or deployment staging (`Staging`, `Production`, `Archived`). The W&B Model Registry tracks model lineage, connects each model back to the exact Git commit, dataset hash, and evaluation metrics, and prevents untested weights from ever being served."*
* **Q2: What happens if W&B goes offline or there is no internet?**
  * *Answer:* *"Our `PromotionGate` in [src/registry/gate.py](file:///c:/Users/katha/Desktop/MLOPs/src/registry/gate.py) is architected with a local JSON fallback (`models/registry_state.json`). It logs locally without breaking CI/CD or edge inference."*

---

## 2️⃣ Phase 2: Local Registry File (`models/registry_state.json`)

### A. What to Open & Show
* **File to Open:** [models/registry_state.json](file:///c:/Users/katha/Desktop/MLOPs/models/registry_state.json#L1-L40)
* **Code to Show:** [src/registry/gate.py Line 52-78](file:///c:/Users/katha/Desktop/MLOPs/src/registry/gate.py#L52-L78) (`evaluate_candidate`)

### B. What to Say (30-Second Script)
> *"This file is our local source-of-truth registry. Under the `production` key, you can see our currently promoted model (`retrained_sac_1795061370`). Notice the audit metrics: cost ratio is 0.40 (well below the 1.05 limit), and thermal discomfort & unserved energy are strictly 0.0. Under `history`, every prior production version is retained with a `previous_production` pointer, allowing instantaneous one-click rollback if drift is detected."*

### C. Key Fields to Highlight in the JSON
1. `"model_id": "retrained_sac_1795061370"` — The active production policy.
2. `"gate_decision": "PASS"` with `"violations_count": 0` — Passed strict promotion audit.
3. `"kpis"`:
   - `cost_total: 0.40` (threshold: $\le 1.05$)
   - `discomfort_cold: 0.0` & `discomfort_hot: 0.0` (zero tolerance)
   - `unserved_energy: 0.0` (zero battery shortfall)
4. `"previous_production": "retrained_sac_1795060422"` — The cryptographic rollback pointer.

### D. Top Examiner Cross-Questions & Crisp Answers
* **Q1: What are your promotion gate rules? How do you prevent a bad model from reaching production?**
  * *Answer:* *"Every candidate model must pass 4 strict gates in [src/registry/gate.py](file:///c:/Users/katha/Desktop/MLOPs/src/registry/gate.py#L26-L30): Electricity Cost Ratio $\le 1.05$, Daily Peak Ratio $\le 1.05$, Discomfort Penalty $\equiv 0.0$, and Unserved Energy $\equiv 0.0$. If a model violates even one constraint, its verdict is `FAIL`, and the promotion is blocked."*
* **Q2: How does automated rollback work in production?**
  * *Answer:* *"If live monitoring detects severe drift or constraint violations, the API exposes `POST /rollback` (or triggers via Alertmanager). It swaps the active pointer to `previous_production` and immediately hot-reloads the previous model into memory with zero downtime."*

---

## 3️⃣ Phase 3: Tests, Code Quality & Data Quality

### A. What to Run & Show

#### 1. Run the Full Test Suite:
```bash
python -m pytest tests/ -v --tb=short
```
* **Result:** **99 passed** (100% pass rate across 10 test modules).

#### 2. Run Code Quality Linting:
```bash
ruff check src/ tests/
```
* **Result:** `All checks passed!` (Zero errors, PEP8 adherence, type annotations verified).

#### 3. Run Data Quality Validation:
```bash
python src/data/validator.py --input data/raw/citylearn_challenge_2023_phase_1 --output reports/data_validation.json
```
* **Open File:** [reports/data_validation.json](file:///c:/Users/katha/Desktop/MLOPs/reports/data_validation.json)
* **Result:** `"valid": true`, 6 buildings validated, 720 time steps, 0 nulls, 0 bound violations.

### B. The 5 Most Important Tests to Explain

| Test Function & File | What It Proves |
|---|---|
| **1. `test_predict_dimension_mismatch_returns_422`**<br>[tests/test_api.py](file:///c:/Users/katha/Desktop/MLOPs/tests/test_api.py#L110) | Confirms the API intercepts wrong input shapes (e.g. 2 features instead of 51) and returns 422 before PyTorch can crash. |
| **2. `test_predict_nan_input_triggers_fail_closed_fallback`**<br>[tests/test_api.py](file:///c:/Users/katha/Desktop/MLOPs/tests/test_api.py#L125) | Confirms that corrupted sensor readings (`NaN`/`Inf`) immediately trigger the zero-action fail-closed fallback controller. |
| **3. `test_promotion_gate_rejects_violation`**<br>[tests/test_registry.py](file:///c:/Users/katha/Desktop/MLOPs/tests/test_registry.py) | Confirms a model with even a 0.01 comfort violation is rejected from production. |
| **4. `test_compatibility_assessment`**<br>[tests/test_compatibility.py](file:///c:/Users/katha/Desktop/MLOPs/tests/test_compatibility.py) | Verifies the 5-dimension compatibility score (action space, dynamics, efficiency, ramp rate, capacity) before transferring to a new asset. |
| **5. `test_action_clipping_bounds`**<br>[tests/test_assets.py](file:///c:/Users/katha/Desktop/MLOPs/tests/test_assets.py) | Verifies physical constraint projection: any RL action outside $[-1.0, 1.0]$ or exceeding thermal/battery feasibility is clamped. |

### C. Top Examiner Cross-Questions & Crisp Answers
* **Q1: Why do you need both Data Validation (`validator.py`) and Model Testing (`pytest`)?**
  * *Answer:* *"Data validation guarantees 'Garbage In' never happens by verifying schema, physical ranges (temperatures, solar irradiance $\ge 0$), and null counts. Model testing guarantees our RL logic, safety shields, and serving APIs behave deterministically under normal and adversarial inputs."*
* **Q2: What is `ruff` and why use it instead of `flake8` or `black`?**
  * *Answer:* *"Ruff is an ultra-fast Rust-based linter that combines Flake8, Black, isort, and bandit in one tool, running 10–100x faster in CI/CD pipelines with zero config conflicts."*

---

## 4️⃣ Phase 4: FastAPI Serving, Health Check & Predict Execution

### A. What to Open & Show
* **Swagger UI:** `https://drugs-meat-opponent-falls.trycloudflare.com/docs` (or `http://127.0.0.1:8000/docs`)
* **Swagger UI:** `https://purchased-msg-town-worship.trycloudflare.com/docs` (or `http://127.0.0.1:8000/docs`)
* **Streamlit UI:** `https://inter-arbitration-exclude-solar.trycloudflare.com` (or `http://127.0.0.1:8501`)
* **Grafana Dashboard:** `https://schedules-during-switches-vids.trycloudflare.com/d/energy-rl-controller/energy-rl-controller-e28094-operational-monitoring?orgId=1&refresh=5s` (or `http://127.0.0.1:3000`)
* **Code to Show:** [src/serving/api.py Line 714-800](file:///c:/Users/katha/Desktop/MLOPs/src/serving/api.py#L714-L800)

### B. Live Action 1: Show `GET /health`
* Expand `GET /health` &rarr; click **Try it out** &rarr; **Execute**.
* **Response (200 OK):** `{"status": "healthy", "model_loaded": true, "model_algorithm": "SAC"}`

### C. Live Action 2: Show `POST /predict` (The Execution)
* Expand `POST /predict` &rarr; click **Try it out**.
* Paste this **exact 51-dimension payload** into the Request body:
```json
{
  "asset_descriptor": [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
  "observation": [
    0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
    0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
    0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
    0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
    0.5, 0.5
  ],
  "asset_family": "battery_storage"
}
```
* Click **Execute**.
* **Response (200 OK):**
```json
{
  "action": [-0.1957],
  "raw_action": [-0.1957],
  "is_safe": true,
  "was_projected": false,
  "explanation": "Action within normal physical operating parameters.",
  "latency_ms": 2.0
}
```

### D. What to Say (Explaining the Response to Your Evaluator)
> *"The endpoint returned HTTP 200 in 2.0 milliseconds. The RL agent evaluated 42 building telemetry signals alongside the 9 asset physical descriptors and recommended an action of `-0.1957` — which means discharging the battery to save cost during high grid load. The safety filter confirmed `is_safe: true` and `was_projected: false`, proving the model inherently proposed an action within physical bounds."*

### E. Top Examiner Cross-Questions & Crisp Answers
* **Q1: Why did the default Swagger dummy input give a 422 error?**
  * *Answer:* *"Swagger defaults to `[0]` (1 observation + 1 descriptor = 2 values). But our production SAC model has a neural input layer expecting 51 features (9 asset descriptors + 42 building telemetry features). FastAPI's input validator caught the dimension mismatch at the perimeter and returned 422 Unprocessable Entity, preventing a PyTorch matrix dimension crash."*
* **Q2: What is the difference between `action` and `raw_action`?**
  * *Answer:* *"`raw_action` is the raw output from the neural network. `action` is the physical command after passing through our Safety Projection Layer (Rule 4.2 in `AGENTS.md`). If the raw action would violate battery state-of-charge or inverter power limits, it is dynamically clamped, `was_projected` is set to `true`, and an alert is logged."*

---

## 5️⃣ Phase 5: Docker & Container Architecture

### A. What is Docker & How It Works (30-Second Concept)
> *"Docker packages our code, pinned Python 3.11 runtime, C-extensions, and system libraries into an immutable container image. This guarantees **100% reproducibility** — the code runs identically on my laptop, on the evaluator's machine, or in the cloud, completely eliminating the 'it works on my machine' problem."*

### B. How Docker Works in Our Project
Our project uses **Docker Compose** to orchestrate **5 microservices** working together over an isolated internal virtual network:
```mermaid
flowchart LR
    A["traffic-simulator\n(Edge Telemetry)"] -->|POST /predict| B["controller-api:8000\n(FastAPI + SAC Model)"]
    C["prometheus:9090\n(TSDB Metrics Scraper)"] -->|Scrapes /metrics| B
    C -->|Alerts on Drift| D["alertmanager:9093\n(Incident Router)"]
    D -->|Webhook Trigger| B
    E["grafana:3000\n(Monitoring Dashboards)"] -->|Queries TSDB| C
```

### C. Show and Explain the Docker Files

#### 1. [Dockerfile](file:///c:/Users/katha/Desktop/MLOPs/Dockerfile) Walkthrough:
* **Line 1 (`FROM python:3.11-slim`):** Lightweight Debian base image (minimal attack surface, under 150MB).
* **Line 16-25 (`Pinned Dependencies`):** Installs CPU-only PyTorch first (saves 5GB+ CUDA bloat), then installs `citylearn==3.0.2` with `--no-deps` to preserve pinned `numpy==1.26.4`.
* **Line 34-37 (`USER appuser`):** Security best practice: runs as an unprivileged non-root user.
* **Line 41-42 (`HEALTHCHECK`):** Docker probes `http://localhost:8000/ready` every 30s.

#### 2. [docker-compose.yml](file:///c:/Users/katha/Desktop/MLOPs/docker-compose.yml) Walkthrough:
* **`controller-api`:** Serves the RL inference model on port 8000.
* **`prometheus`:** Scrapes `/metrics` every 15s to monitor inference latency, fallback rate, and drift.
* **`alertmanager`:** Dispatches webhooks back to FastAPI to trigger autonomous retraining when drift is detected.
* **`grafana`:** Visualizes real-time power dispatch, cost savings, and inference latency on port 3000.
* **`traffic-simulator`:** Streams synthetic edge building telemetry into the API.

### D. Top Examiner Cross-Questions & Crisp Answers
* **Q1: Why use multi-container Docker Compose instead of putting everything into one container?**
  * *Answer:* *"Microservice separation of concerns. The inference API, metrics database (Prometheus), and visualization UI (Grafana) have different scaling, CPU, and lifecycle requirements. If Grafana crashes, the RL controller API continues executing safe grid decisions without interruption."*
* **Q2: Why did you pin `numpy==1.26.4` and install CPU-only PyTorch in the Dockerfile?**
  * *Answer:* *"CityLearn's compiled C-extensions require NumPy 1.x and break under NumPy 2.x. CPU-only PyTorch shrinks our container image from over 6GB to under 800MB while keeping inference latency under 5 milliseconds on CPU."*

---

## 6️⃣ Phase 6: "Why Only These Tools?" & Alternatives Comparison

| Selected Tool | Why We Chose It for This Project | Industry Alternatives | Why Alternatives Were Not Chosen |
|---|---|---|---|
| **Soft Actor-Critic (SAC)** | Continuous action space, sample-efficient off-policy learning, entropy regularization prevents premature convergence. | **PPO / DQN / RBC** | DQN only handles discrete switches; PPO is on-policy and requires 10x more interaction steps; Rule-Based Controllers (RBC) cannot adapt to changing energy tariffs. |
| **FastAPI + Uvicorn** | Asynchronous, native Pydantic schema validation, automatic Swagger docs, sub-millisecond Python overhead. | **Flask / Django / TorchServe** | Flask and Django are synchronous and have higher latency; TorchServe is heavyweight Java-based bloat for a single RL policy. |
| **Weights & Biases (W&B)** | Lightweight Python SDK, seamless artifact versioning, built-in model registry, and zero-maintenance cloud dashboards. | **MLflow / Neptune / TensorBoard** | TensorBoard lacks a model registry; MLflow requires hosting your own tracking server and database; Neptune has a steeper setup curve. |
| **Prometheus + Grafana** | Open standard for cloud-native metrics, sub-second TSDB time-series resolution, zero-cost self-hosted stack. | **Datadog / New Relic / CloudWatch** | Commercial APMs are expensive proprietary SaaS tools; Prometheus pulls metrics via open standard `/metrics` endpoints. |
| **Ruff** | Written in Rust; runs in under 0.2 seconds; replaces Flake8, Black, and isort with zero configuration conflicts. | **Flake8 / Black / Pylint** | Flake8 + Black are slow (seconds vs milliseconds) and frequently clash over formatting rules. |
| **Docker Compose** | Lightweight, reproducible container orchestration that runs locally and on any cloud server without cluster overhead. | **Kubernetes (K8s) / Bare Metal** | Kubernetes introduces immense operational complexity for a 5-container architecture; Bare Metal suffers from library and OS version conflicts. |

---

## 💡 Quick Presentation Tips to Ace the Evaluation
1. **Be confident about errors:** When showing the 422 error, don't say *"it didn't work"*. Say: *"Notice how our API input validation shield catches incomplete sensor data at the gate and prevents neural network crashes."*
2. **Anchor on Safety:** Constantly mention: *"Our controller enforces a strict safety filter: comfort violations and unserved energy are penalized with zero tolerance."*
3. **Show, Don't Just Tell:** Keep Swagger (`/docs`) and `models/registry_state.json` open on separate tabs ready to click!
