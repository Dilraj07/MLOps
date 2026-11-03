# Incident Response Runbook

## 1. Incident categories

- Safety: invalid action, constraint violation, safety filter failure.
- Service: API unavailable, excessive latency, model load failure.
- Data: stale, malformed, missing or shifted observation.
- Model: unexpected performance degradation or unsupported asset.
- Platform: storage, DVC, W&B, Prefect, Prometheus or Grafana outage.

## 2. Initial response

1. Identify scope and severity.
2. If safety or model validity is uncertain, stop candidate inference and invoke approved fallback/sandbox stop behavior.
3. Preserve logs, model version, schema, request metadata and metrics.
4. Confirm whether the issue is data, adapter, model, safety or platform.
5. Notify the subsystem owner and project lead.
6. Do not modify held-out evaluation evidence during incident investigation.

## 3. Investigation

- Check input freshness and schema.
- Check policy and adapter versions.
- Check safety projection diagnostics.
- Compare current features with reference distributions.
- Reproduce in offline simulation.
- Review recent code/config/model releases.
- Identify root cause and corrective action.

## 4. Closure

Record:
- timeline;
- impact;
- root cause;
- containment;
- corrective/preventive actions;
- tests added;
- release/rollback IDs;
- residual risks.

Do not close a safety incident solely because the dashboard returned to normal.
