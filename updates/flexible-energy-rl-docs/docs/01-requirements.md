# 01 — System Requirements

Requirements use IDs so they can be traced to implementation and tests.

## 1. Functional requirements

| ID | Requirement | Verification |
|---|---|---|
| FR-001 | Ingest approved datasets and simulator scenario assets with provenance | Manifest and ingestion tests |
| FR-002 | Validate schema, units, timestamps, missingness and physical ranges | Data quality report and negative tests |
| FR-003 | Provide a versioned canonical asset contract | Schema validation and contract tests |
| FR-004 | Support at least three representative asset families in the initial research release | Environment integration tests |
| FR-005 | Provide reproducible Gymnasium reset/step environments | Environment smoke and deterministic seed tests |
| FR-006 | Train specialist SAC and a shared/multi-task SAC policy | Reproducible training runs |
| FR-007 | Support PPO comparison when core SAC pipeline is stable | Evaluation report |
| FR-008 | Evaluate held-out-family zero-shot transfer | Leave-one-family-out report |
| FR-009 | Evaluate few-shot adaptation against scratch training | Learning curves at fixed interaction budgets |
| FR-010 | Analyze interface, behavior and constraint compatibility | Structured compatibility report |
| FR-011 | Empirically evaluate transfer quality and assign decision | Zero-shot/few-shot evaluation and decision record |
| FR-012 | Filter actions through a safety layer and fallback | Negative and fault-injection tests |
| FR-013 | Track code, data, configs, models and metrics | Lineage completeness checks |
| FR-014 | Serve versioned model through API | API integration tests |
| FR-015 | Expose operational and control metrics | Prometheus scrape tests |
| FR-016 | Provide Grafana dashboards and alerts | Dashboard/alert verification |
| FR-017 | Generate feature/data drift reports | Evidently report and test fixtures |
| FR-018 | Support approved release and rollback workflow | Release rehearsal |

## 2. Non-functional requirements

| ID | Requirement | Verification |
|---|---|---|
| NFR-001 | Reproducibility: every run identifies code SHA, config, seed, data/scenario version and dependencies | Artifact metadata audit |
| NFR-002 | Safety: invalid or unsupported inference input cannot bypass validation and safety layer | Fault injection |
| NFR-003 | Observability: API health, latency, errors, fallback and violations are measurable | Metrics and dashboards |
| NFR-004 | Maintainability: modules have explicit contracts and automated tests | Review and CI |
| NFR-005 | Portability: local environment can be recreated from setup docs and lockfile | Clean-machine setup |
| NFR-006 | Data governance: licenses, source, transformations and retention are recorded | Data audit |
| NFR-007 | Security: credentials are never committed and access is least-privilege | Secret scan and access review |
| NFR-008 | Statistical validity: held-out evaluation is isolated and uncertainty is reported | Experiment audit |
| NFR-009 | Performance: inference latency target is specified after measurement and demo requirements are known | Load test |
| NFR-010 | Availability: deployment mode and expected uptime are explicitly declared; no unsupported SLA claims | Deployment review |

## 3. Acceptance requirements

A research candidate is not accepted solely because it trains. It must:
- pass environment and schema tests;
- have valid, feasible baselines;
- have model provenance;
- pass interface and constraint checks;
- report per-family service, cost and violation metrics;
- complete held-out transfer experiments;
- pass API and safety tests;
- be deployable in the documented sandbox;
- expose monitoring metrics;
- have a model card and limitations statement.

Numerical thresholds for performance, latency and acceptable transfer gap must be agreed before final held-out evaluation. Do not invent thresholds after observing results.
