# Phase 1 Plan: Development & Reproducibility
**Project:** AI-Based Energy Conservation Awareness System (Explainable RL Controller for Adaptive Energy Assets in Buildings)
**Plan date:** 13 Oct 2026 · **Revised:** 13 Oct 2026 (research layer added; evaluation structure strengthened) · **Status:** Toolchain in Section 2 verified by running it; items in Section 2b are **not yet verified**

Phase 1 deliverables (original eight): dataset acquisition/approval · data exploration · feature engineering · baseline models · Git repository · DVC dataset versioning · MLflow experiment tracking · initial model evaluation.

Added in this revision (research-enabling scaffolding, Sections 3.9-3.11): asset descriptor + common interface · drift/fault injection harness with monitoring baselines · model registry and promotion-gate skeleton.

Project title, Objectives 1-5 and risks R1-R4 (with scores) are unchanged.

---

## 0. Research framing (new)

**Research question.** Can an asset-conditioned RL controller be onboarded to a previously unseen asset family through a monitored, explainable MLOps pipeline, and can that pipeline detect, before KPI harm, when the transfer or its explanations fail?

### 0.1 Closest existing work and novelty positioning

Before proposing the architecture, we identify the closest existing methods and locate the gap.

| Paper / Method | What it does | How ours differs |
|---|---|---|
| **Vázquez-Canteli et al. (2020) — CityLearn MARLISA** | Multi-agent RL for demand response across buildings; shared reward, per-building actors | Fixed observation schema per building; no cross-asset-family transfer; no explainability |
| **Pigott et al. (2022) — GridLearn** | Transfer RL across different grid topologies | Transfers across grid configurations, not across asset families (battery→EV→HVAC); no explanation monitoring |
| **Zhang et al. (2023) — Multi-agent battery+HVAC RL** | Joint HVAC and battery control via multi-agent SAC | Trains jointly on known asset types; does not evaluate zero-shot on held-out families; no asset-conditioned observations |
| **Deltetto et al. (2021) — Virtual battery abstraction** | Unifies flexible assets as virtual batteries for aggregation | Abstraction-based, not learning-based; loses asset-specific physics; no RL transfer evaluation |
| **Greydanus et al. (2019) — SHAP for RL** | Attribution explanations for RL policies (Atari) | Visual domain; does not detect explanation drift over time or across asset families |
| **Verified CityLearn v3 features** | Add/remove assets via schema; observation wrappers | Software interface, not learned transfer; no measurement of zero-shot policy generalization |

**The gap this project targets:** No existing work measures whether a single RL policy, conditioned on asset descriptors, can (a) zero-shot transfer to a held-out energy asset family, (b) maintain faithful explanations during transfer, and (c) be safely promoted through an automated gate that checks both OPE performance and explanation faithfulness. Each individual element exists in isolation; the combination in the energy-asset domain does not.

### 0.2 Hypotheses (tested in Phases 2-3)

- **H1 (Transfer):** An asset-conditioned policy transfers to a held-out asset family better than a flat-observation SAC/PPO, though not reaching specialist-level performance.
- **H1b (Few-shot):** With ≤500 interaction steps on the held-out family, the generalist closes ≥50% of the gap to the specialist.
- **H2 (Silent drift):** Explanation faithfulness drops on unseen assets even when reward holds (silent explanation drift).
- **H3 (Drift discrimination):** Input-drift alarms false-alarm on seasonal shifts; attribution and faithfulness signals catch concept shifts that input drift misses.
- **H4 (Gate):** An OPE + faithfulness promotion gate has a lower false-promotion rate than OPE alone.

### 0.3 Three levels of generalization (evaluation structure)

The evaluation must cleanly distinguish three capabilities:

| Level | What is tested | Example | Phase |
|---|---|---|---|
| **L1: Within-family** | Unfamiliar configurations of a known asset family | Battery with different capacity/efficiency; same HVAC in a different climate zone | Phase 1 (via CZ1-4) |
| **L2: Cross-family zero-shot** | Hold out an entire asset family from training; evaluate without any fine-tuning | Train on HVAC + battery → test on EV charger (descriptor-only) | Phase 2 |
| **L3: Few-shot adaptation** | Allow a controlled interaction budget (100–500 steps) on the held-out family after zero-shot | Same as L2 + limited fine-tuning; measure how fast the gap to specialist closes | Phase 2 |

A further experiment (**L4: Compositional**, Phase 3 stretch) tests generalization to an asset combining previously encountered behaviors in an unfamiliar configuration (e.g., the supercapacitor buffer).

### 0.4 Mapping to project objectives

| Objective | What delivers it | Evaluation level |
|---|---|---|
| Obj 1: Plug-and-play RL agent through common interface | Asset-conditioned SAC/PPO + descriptor schema | L1, L2, L3 |
| Obj 2: Cut cost/carbon/peak vs. rule-based baseline | Strong baselines: NoControl, RBC, TimeOfUseRBC, specialist SAC, MPC (Phase 2) | All levels |
| Obj 3: Faithful plain-language explanations | Attribution explanations + interventional faithfulness tests | L2 (test if explanations degrade on transfer) |
| Obj 4: MLOps pipeline with registry, OPE, rollout, rollback | Promotion gate = OPE + faithfulness check | L2, L3 |
| Obj 5: Add new asset without rewriting pipeline | Descriptor-only onboarding + zero-shot evaluation | L2 |

**What Phase 1 must enable:** a descriptor-based asset interface, labeled drift/fault injections, monitoring baselines, specialist vs. generalist evaluation framework, and a registry/gate skeleton, on top of the reproducible base.

**Novelty caveat.** Targeted search only, not a systematic review. Attribution-drift monitoring exists for visual RL; CityLearn v3 already ships add/remove-asset operations. The contribution is the energy-asset setting, held-out-family measurements (L2/L3), the benign-vs-harmful drift distinction, and the closed-loop gate. Run a systematic literature search before claiming priority.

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
| Baseline | Purpose | Phase |
|---|---|---|
| No control (`BaselineAgent`) | Reference point (KPIs = 1.0) | 1 |
| `BasicRBC` (S1) / custom rule-based agent (S2) | Rule-based comparator named in the objectives (Obj 2) | 1 |
| Price/solar-aware rule controller (`TimeOfUseRBC`) | Stronger, fairer rule-based baseline | 1 |
| Load forecasting (persistence, ridge/GBM) on building load | Standard predictive baseline, input to later explanations, and **the labeled model that the monitor tracks in Phase 1** | 1 |
| Untrained-then-trained **SAC smoke baseline** (small, 1 seed) | Confirms the RL loop works end to end | 1 |
| **Per-asset specialist SAC** (1 SAC trained per asset family) | Upper bound for what the generalist must approach (H1 comparison) | 2 |
| **Generalist asset-conditioned SAC** (single policy, descriptor-conditioned) | The main research artifact — tested at L1/L2/L3 | 2 |
| **Linear MPC baseline** (battery/thermal storage only) | Optimization-based comparator; proves RL adds value beyond optimal control on known models | 2 (optional) |
- Fixed seeds; train/test split by time (and by climate for S1).
- Log forecast error per month so seasonal degradation is visible.
- **Specialist vs. generalist comparison (Phase 2):** for each held-out family, compare: specialist SAC (trained on that family only) vs. generalist SAC (trained on all other families, zero-shot on held-out) vs. generalist + few-shot (≤500 steps fine-tuning). Report the *transfer gap* = (specialist − generalist) / specialist.
- **MPC baseline (Phase 2, optional):** a simple linear MPC for battery scheduling using known price signals. Provides the optimization-baseline comparison from Obj 2. Not required in Phase 1 because it needs a different solver stack.
- **Done when:** every Phase 1 baseline runs from a config with one command and logs to MLflow. Phase 2 baselines are specified and stubbed in the evaluation plan.

### 3.7 MLflow experiment tracking (Day 3 onward, used throughout)
- Backend: SQLite (`sqlite:///mlflow/mlflow.db`), local artifact folder. UI: `mlflow ui`.
- One experiment per scenario. Log: git commit hash, DVC data hash, config YAML, seed, library versions, KPIs, learning curves, plots.
- Tag runs `baseline` / `rl`; naming `<scenario>/<agent>/<seed>`.
- **New:** also log monitor outputs (drift scores, alarms, injected-event labels) as metrics/artifacts, so detection runs are reproducible like training runs.
- **Done when:** any run can be traced to exact code + data + config.

### 3.8 Initial model evaluation (Days 12-13)

**Phase 1 evaluation (baselines only):**
- KPI table per scenario: cost, carbon, daily/all-time peak, load factor, comfort violations (discomfort), unserved energy.
- Compare baselines; report mean ± std over ≥3 seeds for stochastic agents.
- **New:** also report KPIs per season/month, to give the benign-variation baseline that Phase 3 monitoring is judged against.
- Include the SAC smoke result honestly, even if it does not beat the rules yet.
- Short results note + MLflow comparison screenshot. Records the target numbers Phase 2 must beat.

**Phase 2 evaluation framework (designed in Phase 1, executed in Phase 2):**

The evaluation must answer: *Does the generalist controller generalize, and where does it fail?*

| Experiment | What it measures | Agents compared | Metrics |
|---|---|---|---|
| **E1: Within-family (L1)** | Performance on unseen building configs of known asset types | Generalist vs. specialist vs. RBC | Cost, carbon, peak, comfort |
| **E2: Cross-family zero-shot (L2)** | Leave-one-asset-family-out; no fine-tuning | Generalist (zero-shot) vs. specialist vs. RBC | Same + *transfer gap* ratio |
| **E3: Few-shot adaptation (L3)** | Same held-out family, ≤500 interaction steps allowed | Generalist (few-shot) vs. specialist vs. zero-shot | Same + *interaction budget* vs. performance curve |
| **E4: Explanation faithfulness (H2)** | Do explanations remain faithful on the held-out family? | Attribution on seen vs. unseen families | Faithfulness score, attribution drift |
| **E5: Drift discrimination (H3)** | Benign (seasonal) vs. harmful (concept) drift detection | Input-drift monitor vs. attribution-drift monitor | Detection delay, false alarm rate |
| **E6: Promotion gate (H4)** | Does the gate prevent unsafe promotions? | OPE-only gate vs. OPE + faithfulness gate | False-promotion rate, false-rejection rate |

**Key comparison (the main result table for the paper):**

| Agent | Trained on | Tested on | Fine-tuning | Expected result |
|---|---|---|---|---|
| Specialist SAC (per family) | Family X only | Family X | Full | Upper bound |
| Generalist SAC (asset-conditioned) | All except X | Family X | None (zero-shot) | H1: better than flat-obs, worse than specialist |
| Generalist SAC + few-shot | All except X | Family X | ≤500 steps | H1b: closes ≥50% of specialist gap |
| Flat-observation SAC | All except X | Family X | None | Lower bound for transfer |
| TimeOfUseRBC | N/A (rules) | Family X | N/A | Rule-based reference |
| MPC (if available) | Known model | Family X | N/A | Optimization upper bound |

Repeat for each held-out family (electrical_storage, cooling_storage, EV charger). Report ≥5 seeds with 95% confidence intervals.

- **Done when (Phase 1):** a one-page evaluation summary with the baseline KPI table is committed, and the Phase 2 evaluation framework table above is documented and agreed.

### 3.9 Asset descriptor and common interface (Days 6-8, new)
Purpose: make "add an asset without rewriting the pipeline" (Obj 1 and 5) concrete, and give the Phase 2 policy something to condition on.
- Define a descriptor schema (YAML): `asset_id`, `family` (storage / thermostatic / deferrable / generation), capacity, power limits, efficiency, service requirement or deadline, action type (continuous or discrete), response time constant, flexibility notes.
- **Descriptor fields (expanded from external review):** each descriptor must carry enough information for the policy to reason about the asset's physics without knowing its family name:
  - `capacity` (kWh or equivalent)
  - `power_limit` (kW max charge/discharge rate)
  - `efficiency` (round-trip or COP)
  - `action_min`, `action_max` (action space bounds)
  - `service_requirement` (e.g., EV departure SOC target, comfort band)
  - `deadline` (e.g., EV departure hour; None for storage)
  - `response_time` (fast=battery, slow=thermal; helps the policy distinguish dynamic regimes)
  - `reversible` (boolean: can the asset both charge and discharge?)
- Generate descriptors for every controllable asset in S1 and S2 from each dataset's `schema.json`.
- Build a thin wrapper that exposes, per asset: state values, its descriptor vector, and an action adapter back to the CityLearn action. Do not modify CityLearn.
- **Critical design decision:** the descriptor is concatenated with the observation vector as a conditioning input to the policy. This is what enables zero-shot transfer (L2) — the policy has never seen the EV charger family during training, but it receives a descriptor that says "capacity=60kWh, deadline=7am, reversible=false" and must decide actions based on learned patterns from other assets.
- Unit tests: descriptors validate; wrapper round-trips actions; a dummy new asset defined only by a descriptor file flows through `features` and `baseline_eval` with **no pipeline code change**.
- Record which assets turned out to be controllable (feeds Section 2b / C4).
- **Done when:** all descriptors load, the dummy-asset test passes, and the descriptor-to-vector conversion is unit-tested.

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
| `BasicRBC` lacks EV/appliance actions | Custom rule agent (planned and implemented as `TimeOfUseRBC`) |
| Limited compute (verified 2 cores / 7 GB here) | Short 720-step episodes first; 3-building scenario for RL; run S2 baselines only in Phase 1 |
| Data licence unclear | Verify before sharing/publishing data publicly |
| Scope creep from the research layer | 3.9-3.11 are scaffolding only; the attribution monitor, faithfulness tests and transfer experiments stay in Phase 2-3. MPC baseline is optional in Phase 2. |
| Fewer controllable asset families than expected | Check on Days 1-2 (2b); if short, reduce the held-out-family folds and say so in the paper. Three families (electrical storage, thermal storage, EV charger) is the minimum for leave-one-out. |
| Scoop risk (CityLearn v3 already ships add/remove-asset operations) | Treat the interface as engineering; keep the claim on transfer measurements (L2/L3), faithfulness monitoring, and the closed-loop gate. The novelty comparison table (Section 0.1) positions the gap clearly. |
| Specialist SAC may be too hard to beat | Expected — H1 predicts the generalist will not reach specialist level. The interesting result is H1b: how much few-shot adaptation closes the gap. |
| MPC implementation complexity | Phase 2, optional. Use a simple linear program (cvxpy) for battery-only scheduling. If too complex, drop MPC and keep specialist SAC as the upper bound. |

## 6. Acceptance checklist

### Phase 1 acceptance
- [ ] Fresh clone → `make setup` → `dvc pull` → `dvc repro` works
- [ ] `DATASETS.md` with source, commit, licence
- [ ] Section 2b items checked and results recorded
- [ ] EDA notebook + figures (incl. seasonal and injection-calibration analysis)
- [ ] `features.yaml` (named, with units and asset family) + leakage tests
- [ ] ≥4 baselines run from configs (NoControl, BasicRBC, TimeOfUseRBC, SAC smoke, load forecasters)
- [ ] Asset descriptors for all controllable assets; dummy asset passes with no pipeline code change
- [ ] Descriptor-to-vector conversion unit-tested (feeds Phase 2 asset-conditioned policy)
- [ ] Drift/fault injectors produce labeled data; input-drift baseline reports detection delay and false-alarm rate
- [ ] Registry: two versions registered, one promoted via the gate, rollback demonstrated
- [ ] MLflow runs traceable to code + data + config
- [ ] Baseline KPI table (incl. per-season) + evaluation note
- [ ] Phase 2 evaluation framework documented (E1–E6 experiments, specialist vs. generalist table)
- [ ] Novelty comparison table (Section 0.1) reviewed and updated
- [ ] Tag `phase1-v1.0`

### Phase 2 acceptance (planned, not yet due)
- [ ] Per-asset specialist SAC trained for ≥3 families (≥5 seeds each)
- [ ] Generalist asset-conditioned SAC trained on N−1 families
- [ ] L2 zero-shot evaluation: transfer gap reported for each held-out family
- [ ] L3 few-shot evaluation: performance vs. interaction budget curve
- [ ] MPC baseline (optional): linear MPC for battery scheduling
- [ ] Specialist vs. generalist comparison table with confidence intervals

## 7. Looking ahead (Phases 2-3, not Phase 1 scope)

### Phase 2: Transfer and strong baselines
- **Per-asset specialist SAC:** Train one SAC per asset family (electrical storage, cooling storage, EV charger). This is the upper bound that the generalist must approach.
- **Generalist asset-conditioned SAC/PPO:** Single policy consuming descriptor vector + observation. Train on N−1 families, hold out 1 family.
- **MPC baseline (optional):** Simple linear MPC for battery scheduling using known price signals (cvxpy). Provides the optimization-based comparator for Obj 2.
- **Leave-one-family-out experiments (E2):** For each of 3+ families, train on the rest, zero-shot test on the held-out. Report transfer gap.
- **Few-shot adaptation (E3):** After zero-shot, allow ≤500 interaction steps of fine-tuning. Plot performance vs. interaction budget.
- **Within-family generalization (E1):** Test across climate zones (CZ1-4) with known asset types.
- **OPE:** Off-policy evaluation to score candidate models without redeploying.

### Phase 3: Explainability, monitoring, and the closed-loop gate
- **Interface-grounded explanations (Obj 3):** Attribution explanations (SHAP / attention) mapped to named features from `features.yaml`. Generate plain-language summaries for facility managers.
- **Interventional faithfulness tests:** Perturb inputs and verify that attributions correctly predict output changes. Measure faithfulness score.
- **Attribution-drift monitoring (H2, H3):** Track explanation faithfulness over time and across asset families. Distinguish seasonal (benign) drift from concept (harmful) drift.
- **Faithfulness-canary:** A lightweight probe that triggers before KPI degradation becomes visible.
- **OPE + faithfulness promotion gate (H4, Obj 4):** Candidate model must pass both OPE performance and faithfulness checks before promotion. Compare false-promotion rate vs. OPE-only gate.
- **Staged rollout and rollback:** Shadow-mode testing, gradual traffic shifting, one-command rollback.
- **Writeup:** Paper targeting ACM BuildSys or e-Energy; Climate Change AI workshops as fallback.

### Compute budget (extrapolated, not measured)
- At ~0.025 s/step, a 100k-step run ≈ 40 min on 2 cores.
- Phase 2: 3 specialist SACs + 3 generalist folds × 5 seeds = 30 runs ≈ 20 h. Plan to parallelise on Kaggle.
- **Rigor:** at least 5 seeds with 95% confidence intervals; train SAC to convergence (50k+ steps).

### Venues (unverified deadlines)
- **Primary:** ACM BuildSys or e-Energy
- **Fallback:** AI-engineering venues, Climate Change AI workshops

## 8. Revision log
- **Rev 3 (13 Oct 2026, evaluation strengthened):**
  - Added Section 0.1: closest-papers novelty comparison table.
  - Added Section 0.3: three-level generalization framework (L1 within-family, L2 cross-family zero-shot, L3 few-shot).
  - Added H1b hypothesis (few-shot adaptation).
  - Section 0.4: explicit objective-to-evaluation mapping.
  - Section 3.6: added specialist SAC, generalist SAC, and MPC baseline rows; added transfer gap metric.
  - Section 3.8: added Phase 2 evaluation framework with experiment table (E1–E6) and main comparison table.
  - Section 3.9: expanded descriptor fields (response_time, reversible, deadline); added design rationale for descriptor-conditioned policy.
  - Section 5: added risks for specialist comparison and MPC complexity.
  - Section 6: split checklist into Phase 1 and Phase 2 acceptance; added Phase 2 items.
  - Section 7: expanded Phase 2-3 roadmap with specialist comparison, few-shot, MPC, and compute budget.
  - Title updated to match observation sheet.
- **Rev 2 (13 Oct 2026, research layer added):**
  - Added Section 0 (research framing) and Section 2b (unverified items).
  - C2 reworded: Sinergym deferral is a plan-level scope decision; Objective 2 text unchanged.
  - Added C4 (asset families across scenarios) and C5 (library compatibility).
  - Extended 3.1, 3.3-3.8 with monitoring, seasonal and feature-registry requirements.
  - Added 3.9-3.11, extended timeline to 14 working days, added risks and checklist items, added Section 7.
