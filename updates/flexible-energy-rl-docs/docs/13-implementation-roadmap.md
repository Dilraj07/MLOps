# 13 — Implementation Roadmap and Stage Gates

## 1. Planning philosophy

This is a dependency-driven engineering program, not a hackathon schedule. Do not impose a fixed number of days or weeks without first estimating scope, compute, access, review availability and team capacity.

Work proceeds through gates. A phase can take longer if its exit criteria are not met. Parallel work is encouraged only after interfaces are agreed and frozen.

## 2. Phases

### Phase 0 — Discovery and requirements baseline
**Purpose:** confirm research scope, candidate datasets, simulator capabilities, system constraints and ownership.

Deliverables:
- approved project charter;
- requirements baseline;
- dataset/source audit;
- selected simulator/version;
- initial risk register;
- architecture decisions.

Exit gate:
- scope and research question approved;
- candidate asset families and evaluation design agreed;
- licensing/access risks understood;
- no unresolved ambiguity in the core control problem.

### Phase 1 — Data and environment foundation
**Purpose:** establish trustworthy data and one reproducible controllable environment.

Deliverables:
- source manifest;
- data validation;
- pinned CityLearn scenario;
- first custom environment if required;
- baseline controller;
- environment contract tests.

Exit gate:
- environment reset/step works;
- state/action/constraint units are documented;
- baseline is feasible;
- train/validation/test scenario strategy is frozen.

### Phase 2 — Canonical asset interface
**Purpose:** establish the shared contract and representative adapters.

Deliverables:
- canonical schema;
- adapter interface;
- three initial asset-family environments/adapters;
- Gymnasium/SB3 checker results;
- contract tests.

Exit gate:
- all initial families pass the same contract suite;
- no ambiguous field/action semantics;
- schema version frozen for first shared-policy experiment.

### Phase 3 — Specialist RL baselines
**Purpose:** verify that RL can learn each individual environment.

Deliverables:
- specialist SAC policies;
- rule baselines;
- evaluation harness;
- W&B run/artifact lineage;
- per-family scorecards.

Exit gate:
- reproducible specialist training;
- valid evaluation and service metrics;
- baseline quality reviewed;
- reward terms and hyperparameter selection documented.

### Phase 4 — Shared multi-task policy
**Purpose:** train a policy across asset families.

Deliverables:
- family-balanced sampling;
- shared SAC;
- domain randomization;
- validation evaluation;
- model bundle and manifest.

Exit gate:
- training stable enough for experiments;
- per-family metrics visible;
- checkpoint can be loaded by a separate process;
- no test leakage.

### Phase 5 — Compatibility and transfer research
**Purpose:** determine when shared policy transfers.

Deliverables:
- interface analyzer;
- behavioral analyzer;
- constraint validator;
- empirical transfer evaluator;
- decision engine;
- leave-one-family-out and few-shot experiments.

Exit gate:
- zero-shot and adaptation evidence exists;
- baselines and interaction budgets are comparable;
- decision outcomes include evidence and reason codes;
- failure boundaries documented.

### Phase 6 — MLOps workflow integration
**Purpose:** make the research lifecycle reproducible and orchestrated.

Deliverables:
- DVC remote and pipeline;
- W&B artifact conventions;
- Prefect flow;
- GitHub Actions CI;
- lineage completeness checks.

Exit gate:
- clean environment can reproduce a small pipeline;
- transient and deterministic failures handled differently;
- all outputs trace to source/config/data.

### Phase 7 — Serving and safety integration
**Purpose:** serve the approved model to a simulator/sandbox.

Deliverables:
- FastAPI endpoints;
- model loader;
- request validation;
- safety projection;
- fallback;
- Docker Compose.

Exit gate:
- API integration tests pass;
- unsupported inputs fail closed;
- artifact/schema compatibility enforced;
- rollback works.

### Phase 8 — Monitoring and operational readiness
**Purpose:** make runtime behavior observable and support controlled iteration.

Deliverables:
- Prometheus metrics;
- Grafana dashboards and alerts;
- Evidently reference/current drift reports;
- incident and release runbooks.

Exit gate:
- metrics scrape;
- dashboards populated;
- alerts tested;
- drift event creates review/evaluation workflow, not automatic promotion.

### Phase 9 — Final research validation and handover
**Purpose:** freeze the evaluation and deliver reproducible evidence.

Deliverables:
- final experiments and ablations;
- statistical analysis;
- model cards;
- technical report;
- demo;
- reproducibility instructions;
- known limitations and future work.

Exit gate:
- claims match evidence;
- test set remained held out;
- code/data/model versions are recoverable;
- operational limitations are explicit.

## 3. Critical path

```text
Requirements and source audit
  -> simulator and asset contract
  -> feasible baselines
  -> specialist RL
  -> shared RL
  -> transfer evaluation
  -> compatibility decision
  -> model bundle
  -> API + safety
  -> monitoring
  -> final validation
```

Data, CI skeleton, W&B setup and documentation can proceed in parallel, but the shared policy and serving integration depend on stable contracts.

## 4. Change control

If a gate fails:
1. record the failure and evidence;
2. identify root cause and owner;
3. decide whether to fix, reduce scope or revise assumptions;
4. update requirements/ADR if design changes;
5. rerun the gate.

Do not waive safety, data provenance or held-out evaluation requirements to preserve a calendar date.
