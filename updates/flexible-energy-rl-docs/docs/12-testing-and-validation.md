# 12 — Testing and Validation Strategy

## 1. Test pyramid

### Unit tests
- unit conversions;
- normalization;
- schema validation;
- action decoding;
- reward components;
- constraint calculations;
- metric formatting.

### Component tests
- dataset validator;
- asset adapters;
- Gymnasium environments;
- compatibility analyzers;
- safety projection;
- model loader;
- FastAPI routes.

### Integration tests
- dataset to environment;
- environment to training;
- checkpoint to evaluator;
- policy to compatibility engine;
- policy to API;
- API to Prometheus;
- Prefect flow to DVC/W&B artifacts.

### End-to-end tests
- run a small deterministic scenario;
- train a smoke model;
- evaluate it;
- package and load it;
- call API;
- scrape metrics;
- produce a drift report.

## 2. Environment validation

- Gymnasium API compliance.
- SB3 environment checker.
- reset/step behavior.
- action and observation bounds.
- deterministic seeds where expected.
- terminal/truncation semantics.
- reward component accounting.
- physical constraints and service feasibility.

## 3. RL validation

- smoke training completes;
- checkpoint reload produces same policy behavior within expected numerical tolerance;
- evaluation uses deterministic/fixed scenario IDs;
- no train/test leakage;
- reward components are finite and logged;
- specialist and shared agents use fair budgets;
- failed runs are recorded.

## 4. Compatibility validation

Test each analyzer with:
- compatible asset;
- partially compatible asset;
- incompatible asset;
- missing fields;
- wrong units;
- wrong action dimension;
- behavioral discrepancy;
- infeasible service requirement;
- unsupported constraint;
- solver failure.

## 5. Safety validation

Fault injection:
- NaN/Inf observation;
- stale timestamp;
- missing constraint;
- out-of-range action;
- contradictory bounds;
- infeasible service request;
- safety projection exception;
- model load failure;
- adapter exception.

Expected behavior must be explicit for each case. A test must verify that no unvalidated raw action is returned as a safe command.

## 6. API and deployment validation

- request schema;
- invalid payload;
- unsupported family;
- missing model;
- unready safety component;
- timeout;
- health/readiness;
- container restart;
- metrics endpoint;
- secret absence from image/logs.

## 7. Performance testing

Measure:
- inference latency distribution;
- throughput;
- memory;
- startup/load time;
- behavior under concurrent requests;
- queueing/timeouts.

Set service-level targets only after defining expected load and hardware. Do not state production SLAs without measurement.

## 8. Release evidence

A release candidate must include:
- CI report;
- environment validation report;
- data quality report;
- evaluation scorecard;
- transfer report;
- safety test report;
- model card;
- artifact manifest;
- deployment smoke-test evidence;
- rollback rehearsal record.
