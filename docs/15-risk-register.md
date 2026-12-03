# 15 — Risk Register

In the Governance dashboard, open **Model Risk Classifications & Assessments** to see each registered model and its review status. The registered tier can exist before a reviewer has submitted an assessment. Users with the `assess_risk` permission can record the intended use, impact of errors, risk tier, and supporting evidence. The submission updates the registered tier and records the reviewer in the audit trail. Expand a model's assessment to see its review history.

| ID | Risk | Impact | Mitigation / evidence |
|---|---|---|---|
| R-01 | Simulator does not support selected asset family | Invalid coverage claims | Inspect scenario schema; implement custom environment; document scope |
| R-02 | Observational data treated as control simulator | Invalid RL transitions | Separate datasets from action-dependent environment dynamics |
| R-03 | Inconsistent asset feature/action semantics | Transfer failure or unsafe command | Versioned contract, unit metadata, adapters and contract tests |
| R-04 | Reward hacking or service degradation | Misleading high reward | Track service and constraints separately; baseline comparisons |
| R-05 | Data leakage across time/building/session | Inflated generalization | Group/time/family splits and frozen test IDs |
| R-06 | Unfair specialist/shared comparison | Invalid research conclusion | Same scenarios, budgets, seeds and metrics |
| R-07 | Transfer across too few asset families | Overclaiming | Bounded claims; additional target instances; report uncertainty |
| R-08 | Compatibility metrics fail to predict transfer | Research hypothesis unsupported | Report negative result; refine metrics; do not force a positive claim |
| R-09 | Safety projection inadequate for coupled constraints | Unsafe action | Formalize feasible set; independent tests; fallback; domain review |
| R-10 | Dataset license/access constraints | Project delay or redistribution risk | Early source audit; retain alternative dataset/synthetic calibrated scenario |
| R-11 | Tool versions incompatible | Broken environment | Lock dependencies; CI clean install; tested version matrix |
| R-12 | Compute limits | Incomplete sweeps | Small smoke tests, staged experiments, prioritize primary hypotheses |
| R-13 | Monitoring high-cardinality metrics | Operational instability | Bounded labels; detailed logs/Parquet for per-episode data |
| R-14 | Drift alert causes unsafe auto-retraining | Model regression | Human approval and offline evaluation gate |
| R-15 | Secrets or data exposed | Security/privacy incident | Secret scanning, least privilege, access review |
| R-16 | Team subsystem integration late | Rework | Freeze contracts early; vertical integration examples |
| R-17 | Scope expansion into physical deployment | Safety and schedule risk | Explicit simulator-only boundary; separate approval gate |
| R-18 | Vendor feature/plan assumptions wrong | MLOps dependency failure | Verify W&B/Prefect workspace features; maintain artifact-based fallback |
