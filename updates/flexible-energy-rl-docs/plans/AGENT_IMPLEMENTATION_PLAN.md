# Agent Implementation Plan

## 1. Purpose

This plan instructs AI coding agents (and human developers using agent-assisted coding) how to implement the project in controlled increments. Agents must follow the root `AGENTS.md` and the relevant technical specifications.

The agent is an implementation assistant, not the system architect of record. It must not silently change research methodology, physical assumptions, data splits, safety requirements or public interfaces.

## 2. Roles an agent may perform

- Repository analyst: inspect code/docs and report gaps.
- Implementer: implement a bounded issue in one subsystem.
- Test engineer: add unit/integration/negative tests.
- Reviewer: inspect changes for correctness, interface consistency and risks.
- Documentation maintainer: update technical docs and runbooks.
- Experiment assistant: prepare configs and analysis scripts; must not fabricate or selectively report results.

A single agent may perform more than one role, but changes should remain reviewable and scoped.

## 3. Agent operating protocol

### Before implementation
1. Read root `AGENTS.md`.
2. Read the owning subsystem document and its upstream/downstream contracts.
3. Inspect repository tree, current implementation and tests.
4. Identify whether the issue changes a public interface, schema, reward, split or safety behavior.
5. Propose a concise plan with files to change, tests and risks.
6. Ask for clarification if required physical semantics, thresholds or acceptance criteria are absent.

### During implementation
1. Implement the smallest coherent change.
2. Preserve stable contracts.
3. Add tests at the same time as code.
4. Use typed functions and explicit configs.
5. Avoid introducing dependencies without justification.
6. Keep logs structured and avoid sensitive data.
7. Update docs and schema examples.
8. Do not claim tests passed unless commands were run and results observed.

### Before completion
1. Run targeted tests.
2. Run broader tests if the change crosses module boundaries.
3. Inspect diff for accidental files/secrets.
4. Report changed files, tests, results, limitations and remaining work.
5. State explicitly if a task was not executed or external integration was not verified.

## 4. Implementation workstreams

### Workstream A — Data and simulation
Sequence:
1. Source manifest and data acquisition.
2. Data validation and quality report.
3. CityLearn scenario inspection and pinning.
4. Canonical schema and environment factory.
5. First family adapter.
6. Additional family adapters/custom environments.
7. Frozen scenario split and baseline.

Agent constraints:
- Do not infer missing device dynamics from observational data.
- Do not silently convert units.
- Do not include test scenarios in training.
- Keep raw data immutable.

Acceptance:
- reproducible data preparation;
- schema/quality tests;
- environment smoke and contract tests;
- baseline feasibility report.

### Workstream B — RL and experiments
Sequence:
1. Baseline controllers.
2. Specialist SAC.
3. evaluation harness.
4. W&B run/artifact integration.
5. Shared multi-task SAC.
6. Domain randomization.
7. Leave-one-family-out evaluation.
8. Few-shot adaptation and scratch comparison.
9. PPO and ablations as capacity allows.

Agent constraints:
- Do not tune on held-out family.
- Do not change reward weights without recording an experiment.
- Log reward components and service/safety separately.
- Use matched interaction budgets.

Acceptance:
- reproducible config-driven training;
- loadable model bundle;
- per-family evaluation;
- complete lineage;
- no hidden test leakage.

### Workstream C — Compatibility and safety
Sequence:
1. Define report schemas and statuses.
2. Implement interface analyzer.
3. Implement behavioral probe collection and discrepancy measures.
4. Implement constraint validator.
5. Implement empirical transfer evaluator.
6. Implement decision engine.
7. Implement action projection and fallback.
8. Add fault-injection tests.
9. Analyze compatibility signal predictive value.

Agent constraints:
- Similarity score alone cannot approve a policy.
- A safety filter must not conceal infeasible service.
- Solver failure must have explicit fallback semantics.
- Never label a target accepted without empirical criteria.

Acceptance:
- structured reports with evidence/reason codes;
- positive and negative test cases;
- safety/fallback tests;
- transfer decisions reproducible.

### Workstream D — MLOps, serving and monitoring
Sequence:
1. Package project and lock dependencies.
2. Set up GitHub Actions CI.
3. Set up DVC remote and pipeline.
4. Establish W&B run/artifact conventions.
5. Implement Prefect orchestration.
6. Implement model manifest/loader.
7. Implement FastAPI endpoints.
8. Add safety/compatibility integration.
9. Containerize with Docker Compose.
10. Add Prometheus, Grafana and Evidently.
11. Verify release and rollback.

Agent constraints:
- No secrets in repo or image.
- Do not promote on drift alone.
- Keep metric labels bounded.
- Verify exact tool/plan capabilities before depending on them.
- No live hardware control.

Acceptance:
- clean-install pipeline smoke test;
- API and container tests;
- monitoring scrape/dashboard;
- controlled release/rollback evidence.

## 5. Cross-workstream integration sequence

1. Agree and freeze canonical asset contract.
2. A provides deterministic environment fixture.
3. B produces a specialist checkpoint with loader.
4. C consumes that checkpoint and emits compatibility report.
5. D serves the checkpoint through API with safety integration.
6. D exposes runtime metrics; C validates violation/fallback instrumentation.
7. B/A provide replay scenarios for Evidently and offline evaluation.
8. Team rehearses full release and rollback.

## 6. Agent issue template

```markdown
## Objective
What outcome must be achieved?

## Context
Relevant docs, modules and upstream/downstream contracts.

## Scope
What files/modules are expected to change?

## Non-goals
What must not be changed?

## Acceptance criteria
Observable conditions that define completion.

## Tests
Required unit, integration, negative and regression tests.

## Risks
Physical, scientific, security, data or interface implications.

## Evidence
Commands run, test output, artifact IDs and limitations.
```

## 7. Agent completion report template

```markdown
## Summary
Implemented behavior.

## Files changed
List paths and purpose.

## Contract changes
Schema/API/config changes and migration notes.

## Tests run
Exact commands and pass/fail results.

## Evidence
Run IDs, reports, artifacts or screenshots where relevant.

## Risks and limitations
Known untested cases or assumptions.

## Follow-up
Remaining work, not silently deferred.
```

## 8. Human approval required

Agent-generated changes require human review for:
- physical model assumptions;
- reward and constraint semantics;
- data licensing and split changes;
- compatibility thresholds;
- safety filter and fallback;
- model promotion;
- any move toward real hardware or external actuation.
