# AGENTS.md — Contributor & AI Coding Agent Instructions

> **Repository Master Guide for Human Contributors and AI Agents**  
> **Project:** AI-Based Energy Conservation Awareness System — RL Controller for Adaptive Energy Assets  
> **Phase:** Phase 2 — Productionization, Deployment, and Transfer Learning

These instructions apply to the entire repository. Every human developer and AI coding agent working on this codebase must adhere to these guidelines at all times.

---

## 1. Mission and Technical Boundaries

The objective of this project is to build an explainable, self-learning Reinforcement Learning (RL) controller capable of transferring learned energy-management knowledge across heterogeneous flexible energy asset families (stationary batteries, EV chargers, thermal HVAC/water heaters, and deferrable loads) to minimize electricity costs, reduce peak demand, and cut carbon emissions without violating occupant comfort or physical equipment limits.

### Safety Invariants
* **Simulation and Sandbox Only:** All control actions are intended strictly for simulation (CityLearn, custom Gymnasium environments) and sandboxed API inference.
* **NEVER implement live electrical-device actuation** without a separately reviewed and certified hardware protection safety case.
* **NEVER bypass the safety projection layer or fail-closed fallback controller.**
* **NEVER commit secrets:** Keep all API keys (`WANDB_API_KEY`, etc.) inside `.env`, which is strictly ignored by Git.

---

## 2. Platform Architecture & Stack Baseline

| Concern | Technology | Configuration & Conventions |
|---|---|---|
| **Version Control & CI/CD** | Git, GitHub, GitHub Actions | Pinned to `phase2` branch; 44 automated pytest checks must pass on every PR. |
| **Experiment Tracking & Registry** | Weights & Biases (W&B) | Unified team entity: `dilraj07-r-v-c-e`, project: `energy-rl-controller`. |
| **Data Versioning** | DVC + Parquet | Datasets tracked in `data/raw/` via `dvc.yaml`/`dvc.lock`; trajectories in Parquet. |
| **Orchestration** | Prefect Cloud / Local | Automated asset onboarding flows in `src/pipeline/flows.py`. |
| **Model Serving** | FastAPI & Docker | Microservice at `src/serving/api.py`, running on port `8000`. |
| **Telemetry & Observability** | Prometheus | Scrapes FastAPI `/metrics` every 10s on port `9090`. |
| **Dashboards & Alerts** | Grafana | Pre-provisioned dashboards in `monitoring/grafana/` on port `3000`. |
| **Data & Feature Drift** | Evidently | Statistical KS-test and PSI drift detection in `src/monitor/benchmark.py`. |
| **Operations Portal** | Streamlit (`app.py`) | 8-tab unified control center on port `8501`. |

---

## 3. Non-Negotiable Engineering Rules

### 3.1 Contracts & Asset Descriptors
* **Unified 9D Descriptor:** Controllable assets must define their physics through `AssetDescriptor` (`src/assets/schema.py`) specifying capacity, power limits, efficiency, bounds, service requirements, deadlines, response times, and reversibility.
* **No Hardcoded Device Logic:** Policies must remain asset-conditioned; never hardcode device-specific rules into the core RL policy network.
* **Explicit Physical Units:** Always maintain documented physical units (`kW`, `kWh`, `°C`, `currency/kWh`). Never silently convert units.

### 3.2 Scientific & RL Integrity
* **Strict Split Isolation:** Never train or tune hyperparameters on held-out evaluation scenarios or unseen test asset families.
* **Zero Fabrication:** Never fabricate baseline figures, test scores, or environment transitions.
* **Independent Seed Reporting:** Report mean, standard deviation, and failure episodes across independent random seeds.
* **Separate Metric Logging:** Hard constraint violations, unserved energy, and comfort shortfall must always be logged separately from scalar reward.

### 3.3 Safety & Fault-Tolerance
* **Action Projection:** Proposed continuous actions must pass through the safety projection filter to clamp charging/discharging within battery state-of-charge bounds and inverter ramp limits.
* **Fail-Closed Fallback:** Missing observation fields, `NaN`/`Inf` sensor values, or solver timeouts must automatically trigger a deterministic safe fallback policy (e.g., zero-power or Rule-Based Controller).

### 3.4 Prometheus Metric Hygiene
* **Bounded Label Cardinality:** Never use unbounded identifiers (such as raw timestamps, user IDs, or episode IDs) as Prometheus metric labels. Use bounded labels only (`asset_family`, `violation_type`, `verdict`).

---

## 4. Subsystem Layout & Code Map

```
MLPOS/
├── app.py                         # 8-tab Streamlit operations dashboard (:8501)
├── docker-compose.yml             # Container orchestration (API, Prometheus, Grafana)
├── Dockerfile                     # Production image definition for FastAPI service
├── dvc.yaml, dvc.lock             # DVC pipeline stages and data hashes
├── params.yaml                    # Global hyperparameters for RL and baselines
├── pyproject.toml                 # Dependencies and ruff/pytest configurations
├── requirements.txt               # Pinned Python package dependencies
│
├── configs/
│   ├── descriptors/               # Standard & unseen asset descriptor YAML files
│   ├── features.yaml              # Feature registry and lag specifications
│   └── scenarios.yaml             # CityLearn scenario definitions
│
├── monitoring/
│   ├── prometheus.yml             # Prometheus scrape configuration (:9090)
│   └── grafana/                   # Grafana datasources, provisioning, and dashboards
│
├── scripts/
│   ├── fetch_data.py              # Direct reproducible dataset fetcher
│   ├── log_to_wandb.py            # W&B migration and baseline logging script
│   └── run_all.bat / .sh          # Full automated pipeline execution script
│
├── src/
│   ├── assets/                    # Canonical schemas and descriptor extractors
│   ├── compatibility/             # 5-dimension compatibility checker & report generator
│   ├── envs/                      # Custom Gymnasium envs & domain randomization
│   ├── explain/                   # SHAP attribution, templates, and faithfulness checks
│   ├── monitor/                   # Evidently drift detection and KS/PSI benchmarks
│   ├── pipeline/                  # Prefect workflow orchestration (onboard_new_asset)
│   ├── registry/                  # Promotion gate with safety checks and rollback
│   ├── rle/                       # CityLearn agents, feature engineering, baselines
│   ├── serving/                   # FastAPI microservice with /predict and /metrics
│   ├── training/                  # Generalist SAC, Specialist SAC, and callbacks
│   └── transfer/                  # Few-shot fine-tuning, adapters, and failure diagnosis
│
├── tests/                         # Complete test suite (10 modules, 44 tests)
│   ├── test_assets.py             # Asset descriptor and manager tests
│   ├── test_compatibility.py      # 5-dimension compatibility engine tests
│   ├── test_env_smoke.py          # CityLearn baseline agents smoke tests
│   ├── test_envs.py               # Custom asset environments & domain randomization tests
│   ├── test_explain.py            # Attribution and faithfulness verification tests
│   ├── test_features.py           # Feature engineering and scaler leakage tests
│   ├── test_monitor.py            # Drift detector and injector tests
│   ├── test_registry.py           # Safety promotion gate and rollback tests
│   └── test_transfer.py           # Zero-shot evaluator and fine-tuner tests
│
└── updates/
    └── flexible-energy-rl-docs/   # Full 27-file master architecture documentation pack
```

---

## 5. Required Test Verification

A code change is **not complete** until the full test suite passes.

### Local Test Execution Command:
```bash
python -m pytest tests/ -v
```
**Verification Requirement:** All **44 tests must pass** with zero errors or collection failures before proposing a commit or pull request.

---

## 6. AI Agent Protocol (Rules for Autonomous Agents)

Before making changes:
1. Read this `AGENTS.md` and inspect related module files and existing tests.
2. Confirm the branch is `phase2` (or `updates-phase2`).
3. Formulate a short, explicit plan before modifying code.

During changes:
1. Make the smallest coherent change necessary.
2. Preserve existing public APIs and schemas unless backward-compatible migrations are provided.
3. Keep code typed with Python type hints and explicit docstrings.
4. Add corresponding unit or integration tests for any new functionality.

Before concluding:
1. Run `pytest tests/` and verify all 44 tests pass.
2. Check `git status` to ensure no accidental build artifacts, caches, or `.env` secrets are staged.
3. State exact test results, files changed, and operational implications in your final report.
