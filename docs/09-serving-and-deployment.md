# 09 — Model Serving and Deployment

## 1. Scope

The initial service serves actions to a simulator or sandbox client only. It is not an interface to a live energy device.

## 2. FastAPI endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Process liveness |
| `/ready` | GET | Model, manifest and safety dependencies ready |
| `/metadata` | GET | Policy version, schema and supported families |
| `/compatibility/check` | POST | Validate target metadata and policy compatibility |
| `/action` | POST | Validate observation, infer, safety-filter and return action |
| `/metrics` | GET | Prometheus scrape endpoint |

## 3. Action request validation

Validate:
- request schema version;
- asset family and supported adapter;
- timestamp freshness;
- required features;
- finite numeric values;
- units;
- physical ranges;
- policy support declaration.

Reject malformed requests. Do not silently impute safety-critical state. Return structured error codes and invoke fallback through a controlled path where appropriate.

## 4. Action response

Include:
- request/correlation ID;
- policy artifact version;
- schema version;
- raw proposed action;
- safe action;
- safety filter status;
- fallback status and reason;
- inference latency;
- diagnostic reason codes.

Do not return hidden internal stack traces to clients.

## 5. Model bundle

The model loader must verify:
- artifact exists and is readable;
- manifest parses and validates;
- expected schema is supported;
- normalization statistics are present;
- model class and algorithm match metadata;
- checksum/signature policy passes if implemented;
- safety filter is configured.

Fail readiness if required artifacts are missing.

## 6. Docker

Build a minimal, pinned image. Run as a non-root user where practical. Do not bake secrets into the image. Use health checks, resource limits and a read-only filesystem where feasible.

## 7. Deployment stages

1. Local development.
2. Integration environment.
3. Staging/sandbox.
4. Shadow mode: compute recommendations but do not apply them to an external actuator.
5. Approved demonstration.
6. Future physical pilot only after separate engineering approval.

## 8. Release gates

- all required tests pass;
- artifact lineage complete;
- model card and supported asset declaration present;
- compatibility and safety reports approved;
- performance/service thresholds met;
- rollback artifact available;
- monitoring and alert routing tested;
- reviewer approval recorded.

## 9. Rollback triggers

- unexpected constraint violations;
- service-quality regression;
- inference errors or latency above approved threshold;
- unsupported asset/schema requests;
- abnormal fallback activation;
- corrupted or mismatched artifact;
- drift plus confirmed performance degradation.

Rollback restores the last known-good artifact and image. Preserve incident evidence and do not delete the failed artifact/run.
