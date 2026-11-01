# Engineering Work Breakdown Structure

## 1. Work package structure

| WP | Work package | Primary owner | Dependencies | Completion evidence |
|---|---|---|---|---|
| WP-00 | Project governance and requirements | All | None | Approved charter, requirements, ADRs |
| WP-01 | Dataset audit and acquisition | A | WP-00 | Manifest, source files, license review |
| WP-02 | Data validation and preparation | A | WP-01 | Quality report, Parquet outputs, DVC revision |
| WP-03 | Simulator selection and scenario audit | A | WP-00 | Pinned scenario and capability matrix |
| WP-04 | Canonical asset contract | A with B/C | WP-00, WP-03 | Versioned schema and contract tests |
| WP-05 | Asset adapters and environments | A | WP-04 | Three family environments and tests |
| WP-06 | Rule/MPC baselines | B with A | WP-05 | Feasible baseline scorecards |
| WP-07 | Specialist SAC training | B | WP-05, WP-06 | Checkpoints and evaluation artifacts |
| WP-08 | Shared multi-task SAC | B | WP-07 | Shared policy and per-family results |
| WP-09 | Domain randomization | B with A | WP-08 | Config and robustness results |
| WP-10 | Compatibility interface analysis | C | WP-04 | Analyzer and reports |
| WP-11 | Behavioral analysis | C with A | WP-05 | Probe protocol and discrepancy report |
| WP-12 | Constraint validation and safety | C | WP-04, WP-05 | Constraint tests, projection and fallback |
| WP-13 | Empirical transfer evaluation | C with B | WP-07, WP-08 | Zero-shot/few-shot evaluation |
| WP-14 | Compatibility decision engine | C | WP-10..13 | Decision report and tests |
| WP-15 | DVC/W&B/Prefect workflows | D with A/B | WP-01, WP-07 | Reproducible orchestrated workflow |
| WP-16 | CI and code quality | D with all | WP-00 | Required checks on PR |
| WP-17 | FastAPI and model loader | D with B/C | WP-12, WP-14 | Validated inference API |
| WP-18 | Docker deployment | D | WP-17 | Reproducible sandbox deployment |
| WP-19 | Prometheus/Grafana/Evidently | D with C | WP-17, WP-18 | Dashboards, alerts and drift report |
| WP-20 | Final research validation | All | WP-01..19 | Final report, demo and reproducibility bundle |

## 2. Work package quality gates

Each work package must specify:
- owner and reviewer;
- input dependencies;
- implementation design;
- test plan;
- artifacts produced;
- acceptance criteria;
- unresolved assumptions;
- hand-off consumer.

## 3. Critical integration milestones

- **M1 — Contract freeze:** schema and action semantics agreed.
- **M2 — Environment validated:** representative environments pass checks and baselines are feasible.
- **M3 — RL baseline established:** specialist policies train and evaluate reproducibly.
- **M4 — Shared policy ready:** multi-task policy and lineage available.
- **M5 — Transfer evidence ready:** held-out and adaptation results completed.
- **M6 — Safety/compatibility integrated:** decision and fallback paths tested.
- **M7 — Sandbox deployment ready:** API and Docker service verified.
- **M8 — Observability ready:** metrics, dashboards and drift reports work.
- **M9 — Research handover:** final evidence and reproducibility package complete.

## 4. Scope-change process

A proposed scope change must state:
- reason and expected value;
- affected requirements;
- dependencies and additional work;
- research validity impact;
- safety/security impact;
- whether it displaces an existing deliverable;
- decision and approver.

Do not add optional asset families or advanced algorithms without reviewing their impact on the critical path.
