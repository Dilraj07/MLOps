# Phase 1 Plan: Development & Reproducibility
**Project:** Explainable RL Controller for Flexible Energy Assets in Buildings
**Plan date:** 13 Oct 2026 · **Status:** Verified by running the toolchain (see Section 2)

Phase 1 deliverables: dataset acquisition/approval · data exploration · feature engineering · baseline models · Git repository · DVC dataset versioning · MLflow experiment tracking · initial model evaluation.

---

## 1. Verdict

All eight deliverables are feasible. Three project changes are needed, one of them important.

| # | Finding | Change to project |
|---|---|---|
| C1 | **No single CityLearn dataset contains HVAC + battery + EV together.** HVAC/DHW datasets (2020, 2023) have no EV; the EV dataset (`2022_phase_all_plus_evs`) has battery, PV, EV chargers and deferrable appliances but no HVAC. | Run two scenarios (below) instead of one building set. The common asset interface is what unifies them, which is the project's claim anyway. |
| C2 | **Sinergym needs a separate EnergyPlus install (Docker recommended).** I did not test it, and it adds risk to a reproducibility phase. | Make **CityLearn the only Phase 1 environment**. Sinergym moves to an optional later phase. Update Objective 2 wording from "CityLearn/Sinergym" to "CityLearn (Sinergym optional)". |
| C3 | **Real/lab data does not exist yet.** | "Dataset approval" becomes: record licences and provenance for public simulation datasets. No ethics/data-access approval is needed. Real logged data stays a later phase. |

**Scenarios (replaces "three assets on one building set"):**
- **S1 – HVAC scenario** (`citylearn_challenge_2023_phase_1`, 3 buildings, plus `2020_climate_zone_1-4` for multi-climate tests): cooling device (HVAC), DHW storage, battery. This gives the three core assets.
- **S2 – EV scenario** (`citylearn_challenge_2022_phase_all_plus_evs`, 17 buildings): battery + EV charger (+ deferrable appliance). The EV charger is the "add an asset without rewriting the pipeline" demo.
- Stretch (not Phase 1): build one merged schema with HVAC + battery + EV.

---

## 2. What was verified (and what was not)

| Item | Result |
|---|---|
| Install on Python 3.13 | **Fails** (scikit-learn builds from source). Use **Python 3.11**. |
| Pinned stack | CityLearn 3.0.2 requires `gymnasium<=0.28.1`, `numpy<2`, `scikit-learn<=1.2.2`. Working combo: **citylearn 3.0.2, stable-baselines3 2.0.0, gymnasium 0.28.1, numpy 1.26.4, scikit-learn 1.2.2, mlflow 3.3.2, dvc 3.67.1, sqlalchemy 2.0.x**. |
| MLflow + SQLite | Fails with SQLAlchemy 2.1.x; **works with `sqlalchemy>=2.0.40,<2.1`**. |
| Datasets | **Not bundled in the pip package**; `DataSet()` downloads from the GitHub API on first use. Use the repo clone instead (commit `834575c`, MIT-licensed code). |
| Dataset sizes | 2023_phase_1: 560 KB · 2020_cz1: 4.6 MB · plus_evs: 13 MB. Whole repo `data/datasets` = 973 MB. Small enough to version comfortably. |
| Baselines | `BasicRBC` runs on the 2023 HVAC dataset. `BaselineAgent` (no control) runs on the EV dataset. `BasicRBC` **fails on the EV dataset** (unknown appliance action), so a custom rule-based agent is needed. |
| KPIs | `env.evaluate()` returns normalised KPIs (no-control = 1.0): cost, carbon, peak, load factor, comfort, unserved energy. |
| MLflow | Runs logged to SQLite backend with params + KPI metrics. |
| DVC | `dvc init/add/push/status` verified with a local remote; `.dvc` pointer committed to Git. |
| SAC training | SAC (SB3) via CityLearn's wrapper ran: **1,500 steps in ~38 s on 2 CPU cores** (3 buildings). About 0.025 s/step, so 100k steps is roughly 40 min. |
| **Not verified** | Sinergym; separate licence of the underlying data (derived from NREL EULP per release notes, so confirm its terms before publishing); DagsHub free-storage limit (sources disagree: 10 GB vs 100 GB); newer MLflow (3.14) with the old pins. |

---

## 3. Deliverable-by-deliverable plan

### 3.1 Git repository (Day 1)
```
rl-energy-controller/
├── pyproject.toml / requirements.lock      # pinned (Section 2)
├── .python-version (3.11)
├── configs/                               # YAML: scenario, reward weights, seeds
├── data/{raw,processed}/                  # DVC-tracked, not in Git
├── src/{assets,env,features,baselines,eval,utils}/
├── notebooks/01_eda.ipynb
├── dvc.yaml, params.yaml
├── mlflow/                                # sqlite db + artifacts (gitignored)
├── tests/
└── README.md                              # one-command reproduce
```
- Branching: `main` protected, feature branches, conventional commits. Tag `phase1-v1.0` at completion.
- Add `.gitignore` for `data/`, `mlflow.db`, `mlruns/`, `.venv`.
- **Done when:** a fresh clone + `make setup` reproduces the environment.

### 3.2 Dataset acquisition / approval (Days 1-2)
1. Shallow-clone `citylearn-project/CityLearn` at the pinned commit; copy only the needed dataset folders to `data/raw/` (S1: 2023_phase_1, 2020_cz1-4; S2: 2022_phase_all_plus_evs).
2. Write `DATASETS.md`: source URL, commit hash, licence (MIT for code; **verify data terms**), citation, what each file contains.
3. Record sizes and md5 via DVC.
- **Done when:** `DATASETS.md` is complete and `dvc status` is clean.

### 3.3 DVC dataset versioning (Day 2)
- `dvc init`, `dvc add data/raw/<scenario>` per scenario; commit `.dvc` files.
- Remote: **start with a local/Google Drive remote** (verified: local), optionally DagsHub later. Keep credentials in `.dvc/config.local`.
- Define `dvc.yaml` stages: `prepare` → `features` → `baseline_eval`, so `dvc repro` rebuilds everything.
- **Done when:** deleting `data/` then `dvc pull` restores it, and `dvc repro` is reproducible.

### 3.4 Data exploration (Days 3-4, notebook `01_eda.ipynb`)
Per scenario, document:
- Shape, time span, timestep (hourly), missing values, units.
- Building loads (cooling, DHW, non-shiftable), PV generation, tariff structure, carbon intensity, weather.
- Daily/weekly profiles, peak hours, solar vs. load alignment (the opportunity for shifting).
- EV scenario: connection/arrival/departure patterns, required SOC at departure.
- Cross-building and cross-climate variation (2020 CZ1-4), which supports risk R2.
- Data quality checks as automated tests.
- **Done when:** EDA report with 8-10 figures and a "what this means for control" summary.

### 3.5 Feature engineering (Days 4-5)
RL observation features (config-driven, same interface for every asset):
- Time: cyclical hour/day-of-week/month encodings.
- Weather and PV: current + short lookahead (CityLearn `_predicted_` observations).
- Price and carbon: current + lookahead; price-percentile flag.
- Asset state: SOC, indoor temperature vs. setpoint, EV time-to-departure and required SOC.
- Derived: net load, load lag features, rolling peak.
- Normalisation via `NormalizedObservationWrapper`; fit/scale on the training split only.
- Output a feature registry (`features.yaml`) so explanations (Phase 2) can reference named signals.
- **Done when:** feature config loads into the env and unit tests confirm no leakage across train/test periods.

### 3.6 Baseline models (Days 5-7)
| Baseline | Purpose |
|---|---|
| No control (`BaselineAgent`) | Reference point (KPIs = 1.0) |
| `BasicRBC` (S1) / custom rule-based agent (S2) | Rule-based comparator named in the objectives |
| Price/solar-aware rule controller (charge when cheap/solar, discharge at peak) | Stronger, fairer baseline |
| Load forecasting (persistence, ridge/GBM) on building load | Standard predictive baseline and input to later explanations |
| Untrained-then-trained **SAC smoke baseline** (small, 1 seed) | Confirms the RL loop works end to end |
- Fixed seeds; train/test split by time (and by climate for S1).
- **Done when:** every baseline runs from a config with one command and logs to MLflow.

### 3.7 MLflow experiment tracking (Day 3 onward, used throughout)
- Backend: SQLite (`sqlite:///mlflow/mlflow.db`), local artifact folder. UI: `mlflow ui`.
- One experiment per scenario. Log: git commit hash, DVC data hash, config YAML, seed, library versions, KPIs, learning curves, plots.
- Tag runs `baseline` / `rl`; naming `<scenario>/<agent>/<seed>`.
- **Done when:** any run can be traced to exact code + data + config.

### 3.8 Initial model evaluation (Days 8-9)
- KPI table per scenario: cost, carbon, daily/all-time peak, load factor, comfort violations (discomfort), unserved energy.
- Compare baselines; report mean ± std over ≥3 seeds for stochastic agents.
- Include the SAC smoke result honestly, even if it does not beat the rules yet.
- Short results note + MLflow comparison screenshot. Records the target numbers Phase 2 must beat.
- **Done when:** a one-page evaluation summary with the baseline KPI table is committed.

---

## 4. Timeline (about 2 weeks)

| Days | Work |
|---|---|
| 1-2 | Repo, pinned environment, datasets, `DATASETS.md`, DVC + remote |
| 3-4 | MLflow wiring, EDA |
| 4-5 | Feature engineering + tests |
| 5-7 | Baselines (rules, forecasting, SAC smoke) |
| 8-9 | Evaluation, results note |
| 10 | Reproducibility check on a clean machine/clone, tag `phase1-v1.0` |

## 5. Phase 1 risks and mitigations
| Risk | Mitigation |
|---|---|
| Dependency conflicts (gymnasium/numpy/sklearn/SQLAlchemy) | Pinned lockfile, Python 3.11, CI-style `make setup` test |
| Dataset download depends on GitHub | Copy datasets into DVC; never rely on runtime download |
| `BasicRBC` lacks EV/appliance actions | Custom rule agent (planned) |
| Limited compute (verified 2 cores / 7 GB here) | Short 720-step episodes first; 3-building scenario for RL; run S2 baselines only in Phase 1 |
| Data licence unclear | Verify before sharing/publishing data publicly |

## 6. Acceptance checklist
- [ ] Fresh clone → `make setup` → `dvc pull` → `dvc repro` works
- [ ] `DATASETS.md` with source, commit, licence
- [ ] EDA notebook + figures
- [ ] `features.yaml` + leakage tests
- [ ] ≥4 baselines run from configs
- [ ] MLflow runs traceable to code + data + config
- [ ] Baseline KPI table + evaluation note
- [ ] Tag `phase1-v1.0`
