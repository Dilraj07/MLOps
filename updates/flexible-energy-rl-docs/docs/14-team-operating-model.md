# 14 — Four-Person Team Operating Model

## 1. Ownership

| Person | Primary ownership | Key deliverables |
|---|---|---|
| A | Data engineering, simulation and asset interface | Dataset manifests, validators, CityLearn/custom environments, canonical asset contract and adapters |
| B | RL research and experiments | Baselines, SAC/PPO, shared policy, domain randomization, transfer/adaptation experiments and results |
| C | Compatibility engine and safety | Four compatibility modules, decision engine, safety projection, fallback and verification |
| D | MLOps, serving and operations | DVC/Prefect/W&B integration, CI, FastAPI, Docker, Prometheus, Grafana and Evidently |

## 2. Shared responsibilities

All four:
- review cross-boundary pull requests;
- write tests for owned modules;
- keep docs and configs synchronized;
- participate in design and integration reviews;
- understand the system-level flow;
- maintain experiment and decision records;
- review final claims and limitations.

## 3. Dependencies and handoffs

| Interface | Primary owner | Consumers | Freeze condition |
|---|---|---|---|
| Data manifest and Parquet schema | A | B, D | Units, timezone, fields and split IDs documented |
| Asset contract and adapters | A, reviewed by B/C | B, C, D | Schema version and action semantics agreed |
| Environment factory | A | B, C, D | Deterministic smoke tests pass |
| Model bundle | B | C, D | Loader, normalizer and manifest stable |
| Compatibility report | C | B, D | Structured schema and reason codes agreed |
| Safety interface | C | A, D | Failure and fallback semantics tested |
| API and metrics | D with all | All | Payload, response and metric names reviewed |

## 4. Decision rights

- Asset physical semantics: A proposes; C reviews constraints; B reviews learning implications.
- Reward and experiment protocol: B proposes; A validates environment meaning; C reviews safety/constraints.
- Compatibility thresholds: C proposes with B; thresholds must be frozen before held-out test.
- API and deployment: D proposes; C approves safety integration; B approves model interface.
- Cross-cutting architecture changes: team review and ADR required.

## 5. Collaboration cadence

Use a cadence appropriate to project capacity:
- planning and dependency review;
- regular subsystem demos;
- integration review against main branch;
- experiment review with run IDs and evidence;
- architecture review when contracts or assumptions change.

No fixed meeting frequency is mandated. The team should choose a sustainable cadence and document it.

## 6. Branch and review policy

- Protect `main`.
- Use short-lived feature branches where practical.
- Require CI and peer review.
- Cross-subsystem PRs need a reviewer from the consuming subsystem.
- Schema, reward, data split, safety and model promotion changes require explicit review.
- Every PR updates docs/tests where relevant.

## 7. Avoiding siloed development

Each owner should maintain a small integration example that another person can run. For example:
- A: environment smoke script;
- B: load-and-evaluate checkpoint script;
- C: compatibility report example;
- D: API + monitoring compose stack.

This ensures subsystem boundaries are testable before full integration.
