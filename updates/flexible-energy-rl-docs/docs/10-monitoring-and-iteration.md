# 10 — Monitoring and Iteration

## 1. Monitoring layers

### Service monitoring — Prometheus
- request counts;
- API errors;
- latency histograms;
- readiness;
- container resource use;
- fallback activation;
- action projection distance.

### Control outcome monitoring
- constraint violations;
- service shortfall;
- energy cost;
- peak demand;
- energy/carbon metrics where valid.

### Data quality and drift — Evidently
- missingness;
- out-of-range values;
- feature distribution shift;
- action distribution shift;
- reference/current comparison.

### Visualization and alerting — Grafana
Prometheus is the metrics store/scraper; Grafana is the visualization and alerting layer.

## 2. Suggested Prometheus metrics

| Metric | Type | Meaning |
|---|---|---|
| `rl_action_requests_total` | Counter | Inference requests |
| `rl_action_errors_total` | Counter | API/inference failures |
| `rl_action_latency_seconds` | Histogram | Request latency |
| `rl_constraint_violations_total` | Counter | Observed violations |
| `rl_fallback_activations_total` | Counter | Fallback events |
| `rl_action_projection_distance` | Histogram | Raw-to-safe action difference |
| `rl_observation_staleness_seconds` | Gauge/Histogram | Age of observation |
| `rl_service_shortfall_kwh` | Gauge | Service deficit |
| `rl_episode_cost_total` | Gauge | Episode/rolling cost |
| `rl_policy_info` | Gauge | Loaded policy version |

Avoid high-cardinality labels such as session IDs, episode IDs, raw timestamps or unbounded asset IDs. Store detailed episode evidence in Parquet or structured logs.

## 3. Grafana dashboards

1. **Service health:** request rate, errors, p95/p99 latency, readiness, CPU/memory.
2. **Safety:** violations, fallback activations, projection distance, stale/invalid observations.
3. **Energy outcomes:** cost, import energy, peak, carbon and service shortfall by bounded asset-family labels.
4. **Model lifecycle:** policy version, compatibility decisions, drift status, evaluation run and release annotation.
5. **Experiment comparison:** use W&B for detailed training and research charts; Grafana is primarily operational.

## 4. Evidently drift process

- Establish reference datasets from approved training/validation distributions.
- Compare current observations per asset family and feature group.
- Check data quality before interpreting drift.
- Set sample-size and persistence requirements.
- Store reports and reference version.
- Trigger investigation, not automatic model promotion.

Drift is not equivalent to model degradation. A changed distribution may be expected, harmless, or caused by bad telemetry. Confirm with offline replay or controlled evaluation.

## 5. Iteration loop

```text
Alert or scheduled review
  -> triage and classify
  -> preserve evidence
  -> validate telemetry/data quality
  -> reproduce in offline environment
  -> compatibility and dynamics diagnosis
  -> choose adapter, data, reward or policy change
  -> train and evaluate against frozen test protocol
  -> human approval
  -> staged release
  -> monitor and compare
```

## 6. Alert severity

- Critical: unsafe/invalid action, safety system unavailable, repeated violations, model artifact mismatch.
- High: API unavailable, major latency/error increase, fallback spike.
- Medium: persistent feature drift, service degradation, cost/peak regression.
- Informational: new model release, scheduled evaluation complete.

Alert thresholds must be calibrated from baseline measurements and operational needs, not copied blindly from generic examples.
