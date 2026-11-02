# AGENTS.md — Contributor & AI Coding Agent Operating System

> **Master Engineering, Research, and Agent Instruction Manual**  
> **Repository:** `Dilraj07/MLPOS`  
> **Project:** AI-Based Energy Conservation Awareness System — RL Controller for Adaptive Energy Assets  
> **Phase:** Phase 2 — Productionization, Deployment, and Transfer Learning  
> **Document Status:** Authoritative Repository Baseline (applies to all human contributors and AI agents)

---

## 1. Mission and Project Boundaries

### 1.1 Central Research Question
> *Can one self-learning, asset-conditioned RL controller, operating through a unified asset abstraction, transfer across heterogeneous energy asset families (stationary storage, EV charging, thermal HVAC/water heaters, deferrable loads) and adapt to unseen assets with zero or few interactions?*

### 1.2 Operational Boundaries & Invariants
* **Simulation and Sandbox Only:** The operational envelope of this repository is strictly restricted to simulated building environments (CityLearn, custom Gymnasium environments) and sandboxed API inference.
* **Prohibition on Live Hardware Actuation:** **NEVER implement direct electrical-device or grid actuation.** Live hardware control requires an independent physical engineering safety case, protective relays, and regulatory approvals outside the scope of this repository.
* **Strict Safety Filter:** Every policy action returned by an RL policy must pass through the constraint validator and safety projection layer. Never bypass the safety filter, fail-closed fallback controller, or release gates to improve reward or benchmark metrics.
* **Zero Secret Commitment:** Never commit API tokens, passwords, private keys, or `.env` files. Keep all local credentials inside `.env` (enforced via `.gitignore`).

---

## 2. Dependency and Integration Management

### 2.1 Pinned Dependency Baseline
This project runs on **Python 3.11** with strict pinning to guarantee zero runtime collisions across C-extensions (PyTorch, NumPy, Gymnasium, CityLearn):

| Package | Pinned Version | Critical Requirement |
|---|---|---|
| `python` | `3.11.x` | Base runtime (tested on 3.11.9) |
| `numpy` | `==1.26.4` | Strict requirement for CityLearn C-extensions; do not upgrade to 2.x |
| `scikit-learn` | `<=1.2.2` | Compatibility with legacy CityLearn pickle/joblib scalers |
| `gymnasium` | `==0.28.1` | CityLearn 3.0.2 environment contract |
| `stable-baselines3`| `==2.0.0` | PyTorch SAC and PPO implementations |
| `citylearn` | `==3.0.2` | Installed with `--no-deps` to preserve pinned NumPy/sklearn |
| `wandb` | `>=0.16.0` | Experiment tracking, artifact lineage, and model registry |
| `prefect` | `>=2.14.0` | Workflow orchestration for asset onboarding pipelines |
| `fastapi` | `>=0.100.0` | Model inference service and Prometheus exporter |
| `evidently` | `>=0.4.0` | Feature distribution and sensor drift monitoring |

### 2.2 Dependency Update Protocol
* **No Unjustified Packages:** Never introduce a new package dependency without explicit justification and architectural review.
* **Lockfile Parity:** When a package is added or modified, update both `requirements.txt` and `pyproject.toml`. Always verify that local `.venv`, Docker container builds (`Dockerfile`), and GitHub Actions CI (`.github/workflows/ci.yml`) share identical dependency constraints.
* **Environment Setup:** Local setup must strictly follow:
  ```bash
  python -m venv .venv
  .venv\Scripts\activate  # Windows (or source .venv/bin/activate on Unix)
  pip install --upgrade pip
  pip install "numpy==1.26.4" "scikit-learn<=1.2.2" "gymnasium==0.28.1" "stable-baselines3==2.0.0" "simplejson" "pyyaml" "matplotlib" "seaborn" "lz4" "pytest" "scipy" "ruff>=0.1.0"
  pip install --no-deps "citylearn==3.0.2"
  pip install -r requirements.txt
  ```

### 2.3 Subsystem Integration Boundaries & Interfaces
* **DVC $\to$ Code:** DVC manages `data/raw/` and processed tabular datasets. The codebase reads immutable datasets via `src/rle/common.py:resolve_dataset_path()`. Never commit raw CSVs directly to Git.
* **Code $\to$ W&B:** Experiment metrics, learning curves, and model checkpoints stream to the team entity `dilraj07-r-v-c-e` in project `energy-rl-controller`. Always set `WANDB_ENTITY` and `WANDB_PROJECT` in `.env`.
* **Prefect $\to$ Pipelines:** Prefect flows in `src/pipeline/flows.py` orchestrate onboarding without modifying core agent or environment code.
* **FastAPI $\to$ Docker $\to$ Prometheus:** FastAPI exposes `/metrics` on port `8000`. Prometheus scrapes port `8000` inside Docker Compose (`docker-compose.yml`), and Grafana reads Prometheus on port `9090`. Never break this network bridge.

---

## 3. Research Evaluation and Benchmarking Standards

### 3.1 The 4 Research Hypotheses
* **H1 (Zero-Shot Transfer):** A generalist multi-task policy conditioned on asset descriptors achieves positive zero-shot performance on unseen target asset families.
* **H2 (Few-Shot Sample Efficiency):** Few-shot fine-tuning ($\le 500$ steps) reaches target performance with fewer interactions than training from scratch.
* **H3 (Predictive Compatibility):** Pre-transfer 5-dimension compatibility scores correlate with empirical transfer success.
* **H4 (Safety Preservation):** The action projection layer eliminates constraint violations without degrading energy cost optimization.

### 3.2 Evaluation Protocol: Leave-One-Family-Out (LOFO)
* **Family Partitioning:** When evaluating cross-asset transfer across $N$ asset families (Battery, EVSE, Water Heater, Deferrable Load), train on $N-1$ families and hold out the $N$-th family entirely.
* **Zero Leakage:** No observation, dynamics sample, or hyperparameter tuning from the held-out family may exist in the training set or model selection loop.
* **Adaptation Budgets:** Measure few-shot learning curves at fixed interaction budgets: **0% (zero-shot), 1%, 5%, and 10%** of the specialist interaction budget (typically $\le 500$ environment steps).

### 3.3 Quantitative Transfer Metrics
* **Transfer Gap ($J_{\text{gap}}$):** For a cost minimization objective $J$, the transfer gap relative to a target specialist is strictly defined as:
  $$\text{TransferGap} = J_{\text{shared\_zero\_shot}} - J_{\text{target\_specialist}}$$
  *(A lower gap indicates superior transfer; negative values indicate the generalist outperforms the specialist).*
* **Area Under Learning Curve (AULC):** Quantifies adaptation sample efficiency against training from random scratch initialization at identical step budgets.

### 3.4 Multi-Seed Statistical Rigor
* **Minimum Seeds:** Evaluate across at least **5 independent random seeds** (`[11, 22, 33, 44, 55]`).
* **Reporting Distributions:** Never report only the best seed. Always report `mean \pm \text{std}` or 95% confidence intervals across seeds and scenario buildings.
* **Independent Metrics:** Report separate, unweighted tables for:
  1. *Economic Cost Ratio* (vs. NoControl baseline $= 1.000$)
  2. *Daily Peak Demand Ratio*
  3. *Carbon Emissions Ratio*
  4. *Occupant Discomfort* (cold/hot degree-hours)
  5. *Unserved Energy* (EV kWh shortfall at departure)
  6. *Inference Latency* (P50, P95, P99 in milliseconds)

### 3.5 Required Reference Baselines
Every evaluation must report against:
1. `NoControlAgent` (Normalized reference ratio $\equiv 1.000$)
2. `BasicRBC` (Rule-Based Controller)
3. `TimeOfUseRBC` (Heuristic price-aware controller)
4. `Specialist SAC` (Target-trained policy representing the empirical upper bound)
5. `Scratch SAC` (Random initialization adapted with identical step budget)

---

## 4. Safety, Governance, and Promotion Gates

### 4.1 Production Promotion Thresholds
To be promoted to `Production` stage in `src/registry/gate.py` and the W&B Model Registry, a candidate model must pass all gates:
* $\text{Electricity Cost Ratio} \le 1.05$
* $\text{Daily Peak Ratio} \le 1.05$
* $\text{Discomfort Penalty} = 0.0$ (Zero allowable comfort violations)
* $\text{Unserved Energy} = 0.0$ (Zero allowable EV charging deficit)

### 4.2 Runtime Safety Projection & Fallback
* **Action Feasibility:** The controller's output $[-1.0, 1.0]$ is translated to physical kilowatts and clamped by the state-dependent feasibility projection:
  $$P_{\text{safe}} = \text{clip}\left(P_{\text{req}}, \frac{\text{SOC} - \text{SOC}_{\max}}{\Delta t \cdot \eta_{\text{chg}}}, \frac{\text{SOC} - \text{SOC}_{\min}}{\Delta t / \eta_{\text{dis}}}\right)$$
* **Fail-Closed Fallback:** If sensor feeds deliver `NaN`, stale timestamps ($> 300\text{s}$ old), or unmodeled schema versions, the serving API must instantly trigger the fallback RBC and log an alert.

---

## 5. Coding and Software Engineering Standards

### 5.1 Python Standards
* **Type Annotations:** All production code in `src/` must be fully type-hinted (`typing.List`, `Dict`, `Optional`, `Tuple`, `Union`).
* **Docstring Integrity:** Every module, class, and public function must have an informative docstring detailing arguments, return types, physical units, and exceptions.
* **Modularity:** Avoid monolithic files. Keep modules scoped: `assets`, `envs`, `training`, `compatibility`, `transfer`, `explain`, `serving`, `pipeline`, `monitor`, `registry`.
* **Linting & Formatting:** Code must pass `ruff check src/ tests/` with zero errors.

### 5.2 Logging & Prometheus Cardinality Rules
* **Structured Logs:** Use Python's `logging` module with structured event names and key-value context.
* **Bounded Label Cardinality:** Prometheus metrics (`src/serving/api.py`) must use strictly bounded labels (`asset_family`, `violation_type`, `verdict`). Never put dynamic values (timestamps, session IDs, user IDs) into metric labels.

---

## 6. Testing Requirements

A task is **incomplete** without automated test verification.

### 6.1 Test Suite Structure (44 Tests across 10 Modules)
```
tests/
├── test_assets.py          # Descriptor validation, serialization, schema extraction (5 tests)
├── test_compatibility.py   # 5-dimension assessment, scoring weights, verdicts (5 tests)
├── test_env_smoke.py       # CityLearn baseline agents smoke stepping (3 tests)
├── test_envs.py            # WaterHeater, DeferrableLoad, domain randomization (5 tests)
├── test_explain.py         # SHAP attribution, template generation, faithfulness (7 tests)
├── test_features.py        # Cyclical transforms, scaling, leakage isolation (5 tests)
├── test_monitor.py         # KS-test & PSI drift injection, detection sensitivity (5 tests)
├── test_registry.py        # Safety promotion gate, audit logging, rollback (2 tests)
└── test_transfer.py        # Zero-shot evaluation, few-shot fine-tuning, diagnosis (7 tests)
```

### 6.2 Test Command
```bash
python -m pytest tests/ -v --tb=short
```
**Acceptance Criterion:** 100% of the 44 tests must pass. Never disable tests or weaken assertions to make PRs pass.

---

## 7. AI Coding Agent Operating Protocol

When executing coding, refactoring, or maintenance tasks, all AI agents must follow this sequential protocol:

### Phase 1: Pre-Implementation Analysis
1. Inspect the workspace tree, Git branch (`phase2` or `updates-phase2`), and existing tests.
2. Read the specific subsystem files and contract dependencies before editing.
3. Formulate a short, explicit implementation plan outlining:
   - Target files to create/modify
   - Public interface implications
   - Planned test additions
   - Potential failure modes and safety considerations

### Phase 2: In-Implementation Rules
1. **Smallest Coherent Change:** Implement the minimal focused change that satisfies the objective.
2. **Contract Preservation:** Never alter public interfaces, function signatures, or schema fields without maintaining backward compatibility.
3. **Co-locating Tests:** Implement or update test cases simultaneously with code changes.
4. **Documentation Sync:** Update docstrings, schema examples, and `README.md`/`AGENTS.md` in the same commit.

### Phase 3: Post-Implementation Verification
1. Run `ruff check src/ tests/` and resolve any lint/formatting warnings.
2. Run `python -m pytest tests/ -v` and verify all tests pass.
3. Check `git status` to verify that no temporary caches (`.ruff_cache`, `__pycache__`), virtual environments, or `.env` secrets are staged.
4. Summarize changed files, exact test commands run, verified outputs, and residual limitations in the final report.

---

## 8. Explicit Human Approval Gates

AI agents must pause and request explicit human approval before:
1. Modifying physical model dynamics or energy conservation balance equations.
2. Modifying reward function weights or objective formulations.
3. Changing the Leave-One-Family-Out (LOFO) scenario or asset partition.
4. Weakening safety gate thresholds (`cost_ratio`, `peak_ratio`, `discomfort_penalty`).
5. Altering the fail-closed fallback controller behavior.
6. Adding or promoting a model to the `Production` registry stage.
7. Any action connecting to external hardware or live grid networks.

---

## 9. Prohibited Shortcuts & Anti-Patterns

* **DO NOT** replace simulation runs with hardcoded mock numbers while describing them as empirical results.
* **DO NOT** tune hyperparameters or reward weights on the held-out test family.
* **DO NOT** use generic min-max clipping as proof that coupled thermal/battery constraints are satisfied.
* **DO NOT** commit large raw datasets, model weights, or image plots into Git (use DVC and W&B).
* **DO NOT** fabricate test passes—all test executions must be run via the CLI and verified from real process output.
* **DO NOT** automatically promote a model simply because a drift alert fired.
* **DO NOT** bypass the safety projection layer or fallback controller for any reason.
