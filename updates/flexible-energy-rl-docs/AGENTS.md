# AGENTS.md — Contributor and AI Coding Agent Instructions

These instructions apply to the entire repository unless a more specific `AGENTS.md` is added in a subdirectory.

## 1. Mission and project boundaries

Build a reproducible RL research and MLOps platform for cross-asset transfer across flexible energy assets. The initial target is simulation and sandbox inference.

**Never implement direct live electrical-device actuation as part of this project without a separately approved engineering safety case.** Do not bypass the safety layer, fallback controller, schema validation or release gates.

The central research question and technical boundaries are defined in `docs/00-project-charter.md` and `docs/03-research-methodology.md`. Read them before making architectural changes.

## 2. Mandatory reading by task

| Task | Read first |
|---|---|
| Data ingestion or transformations | `docs/04-data-strategy.md`, `docs/12-testing-and-validation.md` |
| Environment or asset adapter | `docs/05-asset-interface.md`, `docs/04-data-strategy.md` |
| RL training or reward changes | `docs/03-research-methodology.md`, `docs/06-rl-model-development.md` |
| Transfer or compatibility | `docs/07-compatibility-engine.md`, `docs/05-asset-interface.md` |
| API or inference | `docs/09-serving-and-deployment.md`, `docs/05-asset-interface.md` |
| Monitoring | `docs/10-monitoring-and-iteration.md` |
| CI, DVC or orchestration | `docs/08-mlops-platform.md` |
| Security or release | `docs/11-security-and-governance.md`, `runbooks/RELEASE_AND_ROLLBACK.md` |

## 3. Non-negotiable engineering rules

### 3.1 Contracts and compatibility

- Do not independently invent observation vectors, feature order, normalization or action semantics.
- Use the versioned canonical asset contract.
- Include units and sampling intervals in schemas.
- Never silently reinterpret one physical quantity as another.
- Missing required fields, NaN/Inf values, unsupported schema versions, stale observations and unknown action semantics must produce explicit errors and safe fallback behavior.
- Any schema change requires a version increment, migration notes and tests.

### 3.2 RL and scientific integrity

- Keep training, validation and held-out test scenarios separate.
- Do not tune hyperparameters, reward weights, thresholds or model selection against held-out test results.
- Log each reward component separately.
- Report service quality and hard constraint violations separately from reward.
- Compare policies at equal environment interaction budgets where appropriate.
- Record seeds, config, source revision, data/scenario version and package lock.
- Do not claim generalization from one asset instance, one seed or one scenario.
- Do not fabricate baselines, data sources, metrics or results.

### 3.3 Safety

- Every action returned by a policy must be validated and passed through the safety layer.
- The safety layer must have a tested fallback path.
- A fallback must not be described as guaranteeing safety unless its assumptions and limits are verified.
- Distinguish infeasible service requirements from controller-caused violations.
- Do not weaken constraints merely to improve reward or benchmark scores.
- Do not remove safety checks to make tests pass.

### 3.4 Data and secrets

- Never commit API tokens, credentials, private keys, `.env` files or personally identifying data.
- Do not put large raw datasets in Git; use DVC or approved storage.
- Record license, terms, source, retrieval date, version, timezone and transformations.
- Do not assume a public dataset grants permission for every commercial or operational use.
- Keep raw source data immutable; create versioned derived data.

### 3.5 MLOps and production behavior

- DVC tracks data and reproducible stages; Prefect orchestrates workflows; GitHub Actions runs CI. Do not blur their responsibilities.
- W&B run/artifact lineage must be preserved.
- Never auto-promote a model because a drift alert fired.
- Never use Prometheus labels with unbounded identifiers such as episode IDs, session IDs or raw timestamps.
- A deployment must identify the model version and supported schema.
- Keep a known-good release and documented rollback procedure.

## 4. Coding standards

- Python code must be typed where practical and use clear, domain-specific names.
- Use small modules with explicit interfaces; avoid monolithic training or API files.
- Use structured configuration files; do not bury experiment parameters in source code.
- Avoid hidden global mutable state.
- Handle errors explicitly; do not swallow exceptions.
- Use structured logs with stable event names and useful context.
- Add docstrings for public classes/functions and comments for non-obvious physical or mathematical assumptions.
- Format/lint with the tools configured by the project; run the full relevant test suite before proposing a change.
- Pin dependencies and update the lockfile intentionally.

## 5. Required tests for changes

A code change is not complete until it includes relevant tests.

- Data changes: schema, unit, missingness, timestamp and leakage tests.
- Asset/environment changes: reset/step contract, bounds, deterministic seed, action mapping and service-feasibility tests.
- RL changes: smoke training, checkpoint load, deterministic evaluation and reward-component tests.
- Compatibility changes: positive, negative, partial and malformed cases.
- Safety changes: infeasible constraint, invalid action, solver failure and fallback tests.
- API changes: request validation, unsupported schema, stale input, model unavailable and safety fallback tests.
- MLOps changes: pipeline smoke test, artifact lineage and failure/retry behavior.
- Monitoring changes: metric exposition, bounded label cardinality and alert-rule validation.

## 6. Pull request requirements

Every PR must state:

1. Problem and intended behavior.
2. Scope and affected interfaces.
3. Tests executed and their results.
4. Config/schema changes and migration implications.
5. Data/model lineage implications.
6. Safety and failure-mode implications.
7. Documentation updated.
8. Known limitations or follow-up work.

At least one reviewer outside the primary subsystem should review cross-component changes. Contract, reward, safety, data split and model promotion changes require explicit review from the relevant owners.

## 7. AI coding agent workflow

Before editing:
1. Inspect repository structure and relevant docs.
2. Identify the owning subsystem and contract dependencies.
3. Write a short implementation plan.
4. Inspect existing code and tests; do not duplicate existing abstractions.
5. Ask for clarification if requirements conflict or a safety/physical assumption is missing.

While editing:
1. Make the smallest coherent change.
2. Preserve existing public interfaces unless a versioned migration is approved.
3. Add tests with the implementation.
4. Update docs/config/schema examples.
5. Do not fabricate successful test results or tool outputs.

Before finishing:
1. Run relevant tests and report exact commands/results.
2. Identify untested behavior and residual risks.
3. Summarize changed files and interface changes.
4. Do not state that deployment, registry promotion or external actions succeeded unless actually executed and verified.

## 8. Prohibited shortcuts

- Do not replace simulation with arbitrary synthetic numbers while describing them as measured data.
- Do not call a dataset a simulator.
- Do not infer physical device constraints from feature names alone.
- Do not use a generic clipping function as proof that all coupled constraints are safe.
- Do not report aggregate metrics without per-family results.
- Do not silently drop failed episodes or constraint violations.
- Do not automatically retrain/promote on drift.
- Do not enable live actuation.
