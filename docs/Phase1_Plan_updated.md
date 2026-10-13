# Phase 1 Plan: Development & Reproducibility
**Project:** Explainable RL Controller for Flexible Energy Assets in Buildings
**Plan date:** 13 Oct 2026 · **Revised:** 13 Oct 2026 (research layer added) · **Status:** Toolchain in Section 2 verified by running it; items in Section 2b are **not yet verified**

Phase 1 deliverables (original eight): dataset acquisition/approval · data exploration · feature engineering · baseline models · Git repository · DVC dataset versioning · MLflow experiment tracking · initial model evaluation.

Added in this revision (research-enabling scaffolding, Sections 3.9-3.11): asset descriptor + common interface · drift/fault injection harness with monitoring baselines · model registry and promotion-gate skeleton.

Project title, Objectives 1-5 and risks R1-R4 (with scores) are unchanged.

---

## 0. Research framing (new)

**Research question.** Can an asset-conditioned RL controller be onboarded to a previously unseen asset family through a monitored, explainable MLOps pipeline, and can that pipeline detect, before KPI harm, when the transfer or its explanations fail?

**Hypotheses (tested in Phases 2-3).**
- H1: An asset-conditioned policy transfers to a held-out asset family better than a flat-observation SAC/PPO, though not to specialist level.
- H2: Explanation faithfulness drops on unseen assets even when reward holds (silent explanation drift).
- H3: Input-drift alarms false-alarm on seasonal shifts; attribution and faithfulness signals catch concept shifts that input drift misses.
- H4: An OPE + faithfulness promotion gate has a lower false-promotion rate than OPE alone.

**How it maps to the objectives.** Obj 1 = asset-conditioned policy; Obj 2 = strong baselines (rule-based, later MPC); Obj 3 = interface-grounded explanations with interventional faithfulness tests; Obj 4 = explanation-aware monitoring and the promotion gate; Obj 5 = held-out-asset onboarding.

**What Phase 1 must enable:** a descriptor-based asset interface, labeled drift/fault injections, monitoring baselines, and a registry/gate skeleton, on top of the reproducible base.

**Novelty caveat.** Targeted search only, not a systematic review. Attribution-drift monitoring exists for visual RL; CityLearn v3 already ships add/remove-asset operations. The contribution is the energy-asset setting, held-out-family measurements, the benign-vs-harmful drift distinction and the closed-loop gate. Run a systematic literature search before claiming priority.

---

## 1. Verdict

All eight original deliverables are feasible. Five project changes are needed, one of them important.

| # | Finding | Change to project |
|---|---|---|
| C1 | **No single CityLearn dataset contains HVAC + battery + EV together.** HVAC/DHW datasets (2020, 2023) have no EV; the EV dataset (`2022_phase_all_plus_evs`) has battery, PV, EV chargers and deferrable appliances but no HVAC. | Run two scenarios (below) instead of one building set. The common asset interface is what unifies them, which is the project's claim anyway. |
| C2 | **Sinergym needs a separate EnergyPlus install (Docker recommended).** Not tested; adds risk to a reproducibility phase. | Make **CityLearn the only Phase 1 environment**. Sinergym moves to an optional later phase. Record this as a **scope decision in this plan only**; the wording of Objective 2 stays unchanged. |
| C3 | **Real/lab data does not exist yet.** | "Dataset approval" becomes: record licences and provenance for public simulation datasets. No ethics/data-access approval needed. Real logged data stays a later phase. |
| C4 | **Asset families across both scenarios.** S1 + S2 together cover electrical storage (battery), thermal storage (DHW), cooling HVAC, EV charger and deferrable appliance. That is enough families for leave-one-family-out in Phase 2, if each is actually controllable in its dataset schema. | Verify controllability per asset in Section 3.9. Because there is no merged schema, held-out-family tests span two environments, so the policy must consume asset descriptors instead of a fixed observation vector. This is a design requirement. |
| C5 | **The pinned stack (`numpy<2`, `gymnasium<=0.28.1`, `scikit-learn<=1.2.2`) may conflict with research libraries** (attribution tools, OPE libraries). | Verify in an isolated environment (Section 2b) before committing to specific libraries. Keep the main env unchanged. |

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

### 2b. Added in this revision: not yet verified
Check each of these on Days 1-2 and record the result here before building on it.

| Item | Why it matters | How to check |
|---|---|---|
| Which assets/actions are controllable per dataset (`schema.json`) | C4: leave-one-family-out needs real controllable families | Parse both schemas; list actions per building |
| Whether CityLearn 3.0.2 exposes an entity-based/structured observation format and add/remove-asset operations (described for CityLearn v3 in the literature) | Could simplify the descriptor interface, or may be absent in the pinned version | Inspect the installed package and repo commit `834575c` |
| Whether battery fade, tariff and sensor perturbations can be injected via config or need a wrapper | Drift/fault harness design (3.10) | Read the env parameters; prototype one injection |
| Attribution (e.g. SHAP) and OPE libraries under the pinned `numpy<2` / `gymnasium<=0.28.1` | C5 | Install into a separate venv; run a toy example |
| MLflow Model Registry stage/alias transitions with the SQLite backend on 3.3.2 | Registry/gate skeleton (3.11) | Register and promote a dummy model |

---

## 3. Deliverable-by-deliverable plan

### 3.1 Git repository (Day 1)
```
rl-energy-controller/
├── pyproject.toml / requirements.lock      # pinned (Section 2)
├── .python-version (3.11)
├── configs/                               # YAML: scenario, reward weights, seeds, drift injections
├── data/{raw,processed}/                  # DVC-tracked, not in Git
├── src/{assets,env,features,baselines,eval,monitor,registry,utils}/
├── notebooks/01_eda.ipynb
├── dvc.yaml, params.yaml
├── mlflow/                                # sqlite db + artifacts (gitignored)
├── tests/
├── docs/                                  # DATASETS.md, evaluation note, design notes
└── README.md                              # one-command reproduce
```
- Branching: `main` protected, feature branches, conventional commits. Tag `phase1-v1.0` at completion.
- Add `.gitignore` for `data/`, `mlflow.db`, `mlruns/`, `.venv`.
- **Done when:** a fresh clone + `make setup` reproduces the environment.

### 3.2 Dataset acquisition / approval (Days 1-2)
1. Shallow-clone `citylearn-project/CityLearn` at the pinned commit; copy only the needed dataset folders to `data/raw/` (S1: 2023_phase_1, 2020_cz1-4; S2: 2022_phase_all_plus_evs).
2. Write `DATASETS.md`: source URL, commit hash, licence (MIT for code; **verify data terms**), citation, what each file contains.
3. Record sizes and md5 via DVC.
4. Complete the Section 2b checks that touch the datasets (controllable assets per schema).
- **Done when:** `DATASETS.md` is complete and `dvc status` is clean.

### 3.3 DVC dataset versioning (Day 2)
- `dvc init`, `dvc add data/raw/<scenario>` per scenario; commit `.dvc` files.
- Remote: **start with a local/Google Drive remote** (verified: local), optionally DagsHub later. Keep credentials in `.dvc/config.local`.
- Define `dvc.yaml` stages: `prepare` → `features` → `baseline_eval` → `drift_inject` → `monitor_eval`, so `dvc repro` rebuilds everything.
- **Done when:** deleting `data/` then `dvc pull` restores it, and `dvc repro` is reproducible.

### 3.4 Data exploration (Days 3-4, notebook `01_eda.ipynb`)
Per scenario, document:
- Shape, time span, timestep (hourly), missing values, units.
- Building loads (cooling, DHW, non-shiftable), PV generation, tariff structure, carbon intensity, weather.
- Daily/weekly profiles, peak hours, solar vs. load alignment (the opportunity for shifting).
- EV scenario: connection/arrival/departure patterns, required SOC at departure.
- Cross-building and cross-climate variation (2020 CZ1-4), which supports risk R2.
- **Seasonal variation (new):** quantify month-to-month shift in load, PV, price and weather distributions. This is the reference for what counts as *benign* drift in Phase 3.
- **Injection calibration (new):** summarise tariff levels/windows and EV arrival/SOC distributions so later fault injections use realistic magnitudes.
- Data quality checks as automated tests.
- **Done when:** EDA report with 8-10 figures and a "what this means for control and for drift" summary.

### 3.5 Feature engineering (Days 4-5)
RL observation features (config-driven, same interface for every asset):
- Time: cyclical hour/day-of-week/month encodings.
- Weather and PV: current + short lookahead (CityLearn `_predicted_` observations).
- Price and carbon: current + lookahead; price-percentile flag.
- Asset state: SOC, indoor temperature vs. setpoint, EV time-to-departure and required SOC.
- Derived: net load, load lag features, rolling peak.
- Normalisation via `NormalizedObservationWrapper`; fit/scale on the training split only.
- Output a feature registry (`features.yaml`) so explanations (Phase 2) can reference named signals. **New:** each feature carries a human-readable name, unit and asset family, so attribution outputs and explanation templates can use it directly.
- **New:** keep static asset descriptor fields (capacity, power limit, efficiency, deadline) separate from time-varying state (see 3.9).
- **Done when:** feature config loads into the env and unit tests confirm no leakage across train/test periods.

### 3.6 Baseline models (Days 5-7)
| Baseline | Purpose |
|---|---|
| No control (`BaselineAgent`) | Reference point (KPIs = 1.0) |
| `BasicRBC` (S1) / custom rule-based agent (S2) | Rule-based comparator named in the objectives |
| Price/solar-aware rule controller (charge when cheap/solar, discharge at peak) | Stronger, fairer baseline |
| Load forecasting (persistence, ridge/GBM) on building load | Standard predictive baseline, input to later explanations, and **the labeled model that the monitor tracks in Phase 1** |
| Untrained-then-trained **SAC smoke baseline** (small, 1 seed) | Confirms the RL loop works end to end |
- Fixed seeds; train/test split by time (and by climate for S1).
- Log forecast error per month so seasonal degradation is visible.
- MPC is deferred to Phase 2 (needed as the optimisation baseline for transfer experiments).
- **Done when:** every baseline runs from a config with one command and logs to MLflow.

### 3.7 MLflow experiment tracking (Day 3 onward, used throughout)
- Backend: SQLite (`sqlite:///mlflow/mlflow.db`), local artifact folder. UI: `mlflow ui`.
- One experiment per scenario. Log: git commit hash, DVC data hash, config YAML, seed, library versions, KPIs, learning curves, plots.
- Tag runs `baseline` / `rl`; naming `<scenario>/<agent>/<seed>`.
- **New:** also log monitor outputs (drift scores, alarms, injected-event labels) as metrics/artifacts, so detection runs are reproducible like training runs.
- **Done when:** any run can be traced to exact code + data + config.

### 3.8 Initial model evaluation (Days 12-13)
- KPI table per scenario: cost, carbon, daily/all-time peak, load factor, comfort violations (discomfort), unserved energy.
- Compare baselines; report mean ± std over ≥3 seeds for stochastic agents.
- **New:** also report KPIs per season/month, to give the benign-variation baseline that Phase 3 monitoring is judged against.
- Include the SAC smoke result honestly, even if it does not beat the rules yet.
- Short results note + MLflow comparison screenshot. Records the target numbers Phase 2 must beat.
- **Done when:** a one-page evaluation summary with the baseline KPI table is committed.

### 3.9 Asset descriptor and common interface (Days 6-8, new)
Purpose: make "add an asset without rewriting the pipeline" (Obj 1 and 5) concrete, and give the Phase 2 policy something to condition on.
- Define a descriptor schema (YAML): `asset_id`, `family` (storage / thermostatic / deferrable / generation), capacity, power limits, efficiency, service requirement or deadline, action type (continuous or discrete), flexibility notes.
- Generate descriptors for every controllable asset in S1 and S2 from each dataset's `schema.json`.
- Build a thin wrapper that exposes, per asset: state values, its descriptor, and an action adapter back to the CityLearn action. Do not modify CityLearn.
- Unit tests: descriptors validate; wrapper round-trips actions; a dummy new asset defined only by a descriptor file flows through `features` and `baseline_eval` with **no pipeline code change**.
- Record which assets turned out to be controllable (feeds Section 2b / C4).
- **Done when:** all descriptors load and the dummy-asset test passes.

### 3.10 Drift/fault injection harness and monitoring baselines (Days 8-10, new)
Purpose: create labeled shifts so Phase 3 can measure detection, and prove the monitoring plumbing now.
- Injectors, each with severity levels and a ground-truth label saved to config:
  - tariff regime change
  - sensor bias / stuck sensor
  - EV arrival-pattern change
  - battery capacity or efficiency fade (if exposed; see 2b, otherwise via wrapper)
  - season shift (benign; made by time split, not injected)
  - new-asset event (uses the 3.9 dummy asset)
- Baseline monitors: PSI/KS on input features, action-distribution shift, and forecast-error drift (labeled, using the 3.6 forecaster).
- Metrics: detection delay, false alarms per simulated month. Seasonal change must be reported separately from injected change.
- **Out of scope for Phase 1:** attribution-drift monitor, faithfulness canary, OPE-based monitoring (Phase 2-3).
- **Done when:** each injector produces a labeled dataset and the input-drift baseline reports detection delay and false-alarm rate on the forecaster, logged to MLflow.

### 3.11 Registry and promotion-gate skeleton (Days 10-11, new)
Purpose: the MLOps spine for Objective 4.
- Use the MLflow Model Registry (verify per Section 2b): register forecaster versions and the SAC smoke policy, with staging/production stages or aliases.
- Gate stub: checks constraint violations and a KPI/forecast-error threshold, returns pass/fail with a logged reason.
- Rollback: one command restores the previous production version.
- OPE and faithfulness thresholds are Phase 2-3; leave named hooks for them.
- **Done when:** two forecaster versions are registered, one is promoted through the gate, and rollback is demonstrated.

---

## 4. Timeline (about 3 weeks, 14 working days)

| Days | Work |
|---|---|
| 1-2 | Repo, pinned environment, datasets, `DATASETS.md`, DVC + remote, Section 2b checks |
| 3-4 | MLflow wiring, EDA (including seasonal and injection-calibration analysis) |
| 4-5 | Feature engineering + tests |
| 5-7 | Baselines (rules, forecasting, SAC smoke) |
| 6-8 | Asset descriptors + common interface (3.9) |
| 8-10 | Drift/fault injection + monitoring baselines (3.10) |
| 10-11 | Registry + gate skeleton (3.11) |
| 12-13 | Evaluation, results note |
| 14 | Reproducibility check on a clean machine/clone, tag `phase1-v1.0` |

If the schedule must stay at 2 weeks, drop 3.11 first, then reduce 3.10 to forecaster-only monitoring with two injectors (tariff change, sensor fault).

## 5. Phase 1 risks and mitigations
Project-level risks R1-R4 and their scores are unchanged. These are Phase 1 delivery risks only.

| Risk | Mitigation |
|---|---|
| Dependency conflicts (gymnasium/numpy/sklearn/SQLAlchemy) | Pinned lockfile, Python 3.11, CI-style `make setup` test |
| Research libraries (attribution, OPE) conflict with the pins | Isolated venv check on Days 1-2; keep research tooling out of the main env until verified |
| Dataset download depends on GitHub | Copy datasets into DVC; never rely on runtime download |
| `BasicRBC` lacks EV/appliance actions | Custom rule agent (planned) |
| Limited compute (verified 2 cores / 7 GB here) | Short 720-step episodes first; 3-building scenario for RL; run S2 baselines only in Phase 1 |
| Data licence unclear | Verify before sharing/publishing data publicly |
| Scope creep from the research layer | 3.9-3.11 are scaffolding only; the attribution monitor, faithfulness tests and transfer experiments stay in Phase 2-3 |
| Fewer controllable asset families than expected | Check on Days 1-2 (2b); if short, reduce the held-out-family folds and say so in the paper |
| Scoop risk (CityLearn v3 already ships add/remove-asset operations) | Treat the interface as engineering; keep the claim on transfer, faithfulness and monitoring measurements; run a systematic literature search |

## 6. Acceptance checklist
- [ ] Fresh clone → `make setup` → `dvc pull` → `dvc repro` works
- [ ] `DATASETS.md` with source, commit, licence
- [ ] Section 2b items checked and results recorded
- [ ] EDA notebook + figures (incl. seasonal and injection-calibration analysis)
- [ ] `features.yaml` (named, with units and asset family) + leakage tests
- [ ] ≥4 baselines run from configs
- [ ] Asset descriptors for all controllable assets; dummy asset passes with no pipeline code change
- [ ] Drift/fault injectors produce labeled data; input-drift baseline reports detection delay and false-alarm rate
- [ ] Registry: two versions registered, one promoted via the gate, rollback demonstrated
- [ ] MLflow runs traceable to code + data + config
- [ ] Baseline KPI table (incl. per-season) + evaluation note
- [ ] Tag `phase1-v1.0`

## 7. Looking ahead (Phases 2-3, not Phase 1 scope)
- **Phase 2:** asset-conditioned SAC/PPO, MPC baseline, within-family and leave-one-family-out transfer, few-shot adaptation, OPE.
- **Phase 3:** interface-grounded explanations with interventional faithfulness tests, attribution-drift and faithfulness-canary monitoring, OPE + faithfulness gate, staged rollout and rollback, writeup.
- **Compute (extrapolated, not measured):** at ~0.025 s/step, a 100k-step run is about 40 min on 2 cores. 5 seeds × 4 held-out folds ≈ 20 runs ≈ 14 h per method before baselines. Plan to parallelise on Kaggle or similar.
- **Rigor:** at least 5 seeds with confidence intervals; train SAC to convergence (10k steps is too short to monitor or compare meaningfully).
- **Venues (unverified deadlines):** ACM BuildSys or e-Energy; AI-engineering venues or Climate Change AI workshops as fallbacks.

## 8. Revision log
- Added Section 0 (research framing) and Section 2b (unverified items).
- C2 reworded: Sinergym deferral is a plan-level scope decision; Objective 2 text unchanged.
- Added C4 (asset families across scenarios) and C5 (library compatibility).
- Extended 3.1, 3.3-3.8 with monitoring, seasonal and feature-registry requirements.
- Added 3.9-3.11, extended timeline to 14 working days, added risks and checklist items, added Section 7.
