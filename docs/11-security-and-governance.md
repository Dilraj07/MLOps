# 11 — Security, Governance and Model Risk

## 1. Security principles

- Least privilege for GitHub, W&B, DVC storage, Prefect and deployment accounts.
- Use secret stores or environment variables; never commit secrets.
- Separate development, staging and any future production credentials.
- Pin dependencies and scan for known vulnerabilities.
- Use non-root containers where feasible.
- Validate all external inputs.
- Restrict network exposure of dashboards and orchestration UIs.
- Maintain backups for critical metadata and artifacts.

## 2. Data governance

For each dataset:
- source and owner;
- license and terms;
- access restrictions;
- retrieval date and version;
- transformations;
- retention;
- allowed redistribution;
- citation.

Do not assume that open access means unrestricted redistribution or commercial use.

## 3. Model governance

Every candidate model must have:
- immutable artifact identifier;
- model manifest;
- training and evaluation lineage;
- supported asset family/configuration;
- schema version;
- model card;
- compatibility report;
- safety test report;
- approval record;
- rollback reference.

## 4. Model card minimum content

- intended use and prohibited use;
- algorithm and architecture;
- training data and scenario coverage;
- supported asset families;
- evaluation protocol and baselines;
- objective/service/safety results;
- transfer boundaries;
- known failure modes;
- monitoring requirements;
- version and approval date.

## 5. Human oversight

A person reviews candidate promotion and rollback decisions. Drift alerts, automated evaluation or compatibility scores do not independently authorize deployment.

## 6. Auditability

Retain:
- model version;
- schema and adapter version;
- input validation status;
- raw and safe action;
- safety reason codes;
- fallback status;
- timestamp;
- release and approval event.

Avoid logging personal identifiers or sensitive data unless a documented need and lawful basis exist.

## 7. Physical deployment gate

A future physical pilot requires a separate engineering workstream including:
- device manufacturer constraints and interface review;
- hazard and failure-mode analysis;
- independent protection and emergency stop;
- cybersecurity threat model;
- human override;
- commissioning and acceptance testing;
- legal/regulatory review;
- qualified engineering approval.

The research policy must never replace independent device protection.
