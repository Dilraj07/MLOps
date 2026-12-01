# MLOPS Codebase Walkthrough

This guide explains the repository from the model and evaluation workflow through data/model versioning, CI/CD, runtime serving, Docker, Prometheus, Grafana, Prefect, and DVC. It maps the main code locations, explains how components connect, and inventories the tests.

## Important: implementation versus intended architecture

This repository contains both implemented code and broader research/architecture material. Some paths are executable and covered by tests; some experiments use heuristics or simulated values. This guide calls out those differences. A diagram, report, saved model, or README claim is not by itself proof that the corresponding end-to-end behavior was empirically run.

The operational boundary is simulation, sandboxed inference, and shadow-mode telemetry. This codebase is not for direct live electrical-device or grid actuation.

## 1. Repository map

| Area | Main location | Responsibility |
|---|---|---|
| Asset definitions | `src/assets/` | Common physical descriptor for heterogeneous assets |
| Simulated environments | `src/envs/` | Asset dynamics, observation wrappers, domain randomization, district coordination |
| Training | `src/training/` | Generalist and specialist SAC/PPO training |
| Data and CityLearn workflows | `src/rle/`, `src/data/` | Data validation, features, forecasting, baselines, KPIs |
| Compatibility | `src/compatibility/` | Scores whether an asset is a plausible transfer target |
| Transfer | `src/transfer/` | Zero-shot evaluation, adapters, fine-tuning, diagnosis, experiments |
| Explainability | `src/explain/` | Attribution, faithfulness checks, natural-language explanations |
| Model promotion | `src/registry/` | Safety gate, local registry state, optional W&B integration |
| Inference runtime | `src/serving/` | FastAPI endpoints, prediction, shadow mode, logging |
| Monitoring logic | `src/monitor/` | Drift detection, continuous monitoring, audit and benchmarking |
| Workflow orchestration | `src/pipeline/` | Prefect onboarding and scheduled monitoring flows |
| Configuration | `configs/`, `params.yaml` | Descriptors, features, scenarios, training/experiment parameters |
| Reproducible pipeline | `dvc.yaml`, `dvc.lock` | DVC stage graph and resolved state |
| Deployment | `Dockerfile`, `docker-compose.yml`, `deploy/` | Container, local stack, Kubernetes manifests |
| Observability configuration | `monitoring/` | Prometheus, Alertmanager, Grafana provisioning |
| Tests | `tests/` | Pytest unit, integration, and simulation tests |
| Operator UI | `app.py` | Streamlit operations portal; separate from the inference API |

Useful repository-level guides include `README.md`, `SYSTEM_EXPLANATION.md`, `PROJECT_ARCHITECTURE_AND_MLOPS_DEEP_DIVE.md`, `DATASETS.md`, and `RUNBOOK_KAGGLE.md`. Read them as orientation; consult source and tests for exact behavior.

## 2. Start with the model

### 2.1 Asset descriptor

`src/assets/schema.py` defines `AssetDescriptor`, the common interface used to represent an energy asset by its physical/control properties rather than its product name. Its nine-dimensional numeric vector represents:

1. Energy capacity.
2. Maximum power.
3. Efficiency.
4. Minimum action.
5. Maximum action.
6. Service requirement, such as a target charge.
7. Deadline.
8. Response-time category.
9. Reversibility: whether the asset can absorb and deliver power.

The vector encoding deliberately omits the family name. This is intended to encourage the policy to use physical properties rather than memorize labels such as “battery” or “EV.” Descriptor profiles are in `configs/descriptors/`. `src/assets/manager.py` extracts descriptors from supported schemas and helps create descriptors for onboarding.

### 2.2 Environments and action meaning

`src/envs/custom_assets.py` implements custom Gymnasium environments for assets including batteries, EV charging, thermal storage, water heaters, and deferrable loads. Each environment defines its own state transitions, limits, and reward:

- A battery can charge or discharge. Its reward reflects energy cost and may account for cycling wear.
- An EV charger is generally unidirectional; negative actions are clipped, while missed departure service is penalized.
- Thermal storage has charging/discharging behavior and energy-cost reward.
- A water heater includes energy and comfort-related terms.

The precise action semantics and rewards are asset-specific; the shared policy action does not imply identical physical dynamics.

`src/envs/asset_conditioned_wrapper.py` prepends the asset descriptor to an environment observation. `src/envs/multi_asset_env.py` combines multiple asset environments. `src/envs/domain_randomization.py` adds randomized variation. `src/envs/district_coordinator.py` simulates coordination across buildings, including feeder capacity and approximate voltage behavior; it is simulation-only.

### 2.3 Active generalist training path

The Make/DVC generalist entry point is `src/training/train_generalist_runner.py`, invoked with:

```text
make train-generalist
```

or:

```text
python -m src.training.train_generalist_runner
```

`MultiAssetConditionedEnv` combines four custom asset environments: battery, EV, thermal storage, and water heater. It constructs a **51-dimensional observation**: a 9-dimensional descriptor plus a 42-dimensional state slot. Underlying observations are padded or truncated to that slot. The policy has a single continuous action in `[-1, +1]`.

At episode reset, the environment selects one asset environment and resets it with a seed; subsequent steps use that selected environment until the episode terminates. The policy therefore encounters different asset types across episodes, rather than switching physical assets on each timestep.

The runner trains an SB3 SAC MLP policy. Its configured hyperparameters include learning rate `3e-4`, buffer size `10,000`, learning starts `100`, batch size `64`, `tau=0.005`, `gamma=0.99`, and seed `42`. The script's main block trains for **1,500 steps**, even though the training function default is different.

The principal policy artifact is `models/generalist_sac.zip`. The runner also trains a load forecaster and writes `models/load_forecaster.joblib` (with a forecaster alias). The Make target is in `Makefile`; the DVC stage is in `dvc.yaml`.

### 2.4 Alternate generalist and specialist trainers

`src/training/generalist_sac.py` contains a separate CityLearn-based `GeneralistTrainer`, supporting SAC/PPO, normalization, callbacks, checkpoints, and optional W&B tracking. This is **not** the Make/DVC runner above. The alternate implementation currently wraps only the first selected scenario pair rather than training across every supplied pair in one combined environment.

`src/training/specialist_sac.py` implements a specialist CityLearn training/evaluation path. These trainers are used by some flow and experiment code, so it is important to identify which trainer produced a particular artifact or result.

## 3. Data, features, and forecasting

### 3.1 Dataset and configuration

`DATASETS.md` describes the CityLearn dataset scenarios and data fields. `configs/scenarios.yaml` maps scenarios and controllable assets; `params.yaml` contains scenario splits, training parameters, seeds, and experiment settings. `data/` is the data area, with raw and processed data managed through DVC rather than treated as ordinary source code.

### 3.2 Validation and features

`src/data/validator.py` checks tabular data for missing/non-finite values, bounds, and physical validity. `src/rle/features.py` and `src/rle/build_features.py` create features; `configs/features.yaml` describes registered features and scaling settings.

The feature tests check cyclical time encodings, net-load computation, lag construction without future leakage, and train-only scaler fitting to avoid test leakage.

### 3.3 Load forecasting

`src/rle/forecast.py` compares simple persistence/seasonal-naive forecasts with Ridge and HistGradientBoosting models. It evaluates held-out time ranges and rolling time-series splits and reports metrics such as MAE, RMSE, and normalized MAE. Forecast models and reports are written under `models/` and `reports/`.

## 4. Model evaluation and transfer

Evaluation is a sequence of checks, not a single score.

### 4.1 Baselines and KPIs

`src/rle/run_baselines.py` runs baseline controllers such as no control, rule-based control, time-of-use rule-based control, forecast-driven control, and SAC on CityLearn scenarios. `src/rle/common.py` constructs environments, controls simulation splits, and calculates district KPIs.

The KPI calculations include energy cost, carbon, peak demand, load factor, discomfort, and unserved energy. The exact available metrics depend on the evaluation path. `reports/baseline_kpis.csv` and related reports store outputs.

### 4.2 Forecast and specialist evaluation

Forecast evaluation is described above. `src/training/specialist_sac.py` trains a target-specific policy and evaluates it on a test environment. These CityLearn rollouts are distinct from the short custom-environment KPI calculation in the generalist runner.

### 4.3 Compatibility and transfer stages

`src/compatibility/checker.py` computes a weighted five-dimension compatibility assessment:

- Observation compatibility
- Action-space compatibility
- Dynamics compatibility
- Constraint compatibility
- Timescale compatibility

`src/compatibility/metrics.py` contains distance/overlap calculations, and `src/compatibility/report.py` formats the result.

`src/transfer/evaluator.py` loads a trained policy and evaluates it on an environment. `src/transfer/adapter.py` handles observation/action shape and scaling adaptations. `src/transfer/finetuner.py` provides a limited-budget fine-tuning path. `src/transfer/diagnosis.py` identifies likely transfer failures and can recommend asset design changes, for example increased EV power for a departure deadline or increased storage capacity for a duration requirement.

### 4.4 Experiment-code caveats

`src/transfer/experiments.py` contains E1–E5 experiment functions. Interpret their results carefully:

- E1 trainer functions exist, but the main `run_all_experiments()` path does not execute E1; the scenario/descriptor pairing is also limited.
- E2 steps environments but compares hand-written price/descriptor heuristics rather than trained specialist and generalist policy inference.
- E3 generates an adaptation curve by formula; it does not perform SB3 fine-tuning.
- E4 uses mock initial KPIs and does not run a physical post-redesign simulation.
- E5 computes compatibility scores/verdicts, but this alone does not establish that the scores predict empirical transfer success.

Therefore, a CSV in `reports/experiments/` does not by itself prove that the values came from a trained-policy experiment or a fully simulated physical redesign.

## 5. Promotion and model versioning

### 5.1 Safety gate and registry

`src/registry/gate.py` defines the candidate promotion gate. The key limits include cost ratio and peak ratio no greater than `1.05`, zero discomfort penalty, and zero unserved energy. Passing candidates update the local JSON registry/history. When configured and available, W&B integration logs/links model artifacts.

`models/registry_state.json` is the local registry pointer/history. Serving resolves the active model from the registry when the artifact path exists, then can use `SERVE_MODEL_PATH` or known checkpoint paths as fallback. W&B is an optional integration; it is not the only copy of the active pointer.

Rollback selects a prior registry entry and the serving API can reload that model. Relevant tests are in `tests/test_registry.py` and the API rollback test in `tests/test_api.py`.

### 5.2 Keep the three kinds of “versioning” distinct

- **DVC** tracks data and pipeline artifacts.
- **The JSON registry** tracks local model promotion state and history.
- **W&B** provides experiment/artifact/model registry integration when configured.

They complement one another but are not the same service.

## 6. MLOps pipeline and orchestration

### 6.1 DVC pipeline

`dvc.yaml` defines stages for data preparation/acquisition, validation, EDA, feature engineering, forecasting, baselines, reporting, generalist training, and compatibility experiments. `dvc.lock` records resolved stage state. DVC describes a reproducible pipeline graph; it does not itself provide the model-serving API or promotion registry.

The configured default DVC storage is local; cloud remotes may be configured separately. Verify remote configuration and data availability before assuming artifacts are remotely backed up.

### 6.2 Prefect flows

`src/pipeline/flows.py` defines asset onboarding tasks: load/register an asset, assess compatibility, evaluate transfer, diagnose, optionally fine-tune, and send a candidate through the promotion gate.

`src/pipeline/automated_monitoring_flow.py` checks serving/telemetry status, performs monitoring work, and dispatches remediation. Deployment and worker scripts live under `scripts/`.

Prefect and DVC have different roles: DVC defines the reproducible data/training stages; Prefect coordinates onboarding and operational workflows.

## 7. Runtime serving and safety

### 7.1 FastAPI

`src/serving/api.py` implements the inference service. Its endpoints cover health/readiness/metadata, prediction, compatibility and diagnosis, drift alerts, metrics, model reload, and rollback.

The prediction path broadly:

1. Validates request dimensions and values.
2. Invokes the loaded policy.
3. Applies safety handling and records inference/latency/constraint metrics.
4. Returns an action or follows a fail-closed fallback path.

`src/serving/shadow_mode.py` handles sandboxed telemetry inference, stale/corrupt/schema-invalid inputs, fallback behavior, physical action clamping, and latency measurement. This is shadow/sandbox behavior, not a live-device actuation loop.

### 7.2 District coordination and “bus”

`src/envs/district_coordinator.py` simulates multiple buildings sharing a feeder. It aggregates dispatch, enforces a feeder limit, curtails actions when needed, and estimates voltage stability. “Bus” refers to the simulated electrical-network abstraction; it does not connect to a real electrical bus or grid controller.

## 8. Monitoring, alerts, and retraining loop

### 8.1 Prometheus

The API exposes `/metrics`. `monitoring/prometheus.yml` configures Prometheus to scrape the API on a schedule. Prometheus stores time-series measurements such as request latency, inference counts, fallback counts, violations, and drift indicators.

### 8.2 Alertmanager

`monitoring/alert.rules.yml` defines alert conditions, including latency, constraint violations, drift, fallback rate, and availability. `monitoring/alertmanager.yml` routes alerts; drift alerts can be routed back to the serving API. The default receiver does not necessarily send notifications to an external integration unless configured.

### 8.3 Grafana

Grafana provisioning files under `monitoring/grafana/` configure Prometheus as a data source and load dashboards. Grafana queries Prometheus; it is the visualization layer rather than the metrics database.

### 8.4 Drift monitor and closed-loop retraining

`src/monitor/detectors.py` provides PSI/KS-related drift utilities. `src/monitor/continuous_monitor.py` maintains observation windows, evaluates drift, exports metrics, and can call a remediation callback.

The intended operational loop is:

```text
Serving observations and outcomes
  -> Prometheus metrics and/or drift monitor
  -> alert or Prefect monitoring flow
  -> candidate retraining
  -> KPI evaluation
  -> promotion gate
  -> model reload if approved
```

Candidate retraining and hot-swap behavior are implemented in the serving path. Two caveats:

1. The scheduled monitoring flow may use synthetic samples when live telemetry is unavailable. That exercises the flow but is not a real telemetry-derived drift result.
2. In autonomous retraining, an exception during KPI evaluation can lead to favorable hard-coded KPI values being passed to the gate. In that error path, the promotion decision may not be based on measured candidate KPIs.

## 9. CI/CD, Docker, and Kubernetes

### 9.1 GitHub Actions

`.github/workflows/ci.yml` runs linting, tests, contract checks, model/image steps, smoke probes, and security scanning. On pushes to `main`, it can publish tagged images to GHCR and send an optional deployment webhook.

The workflow does **not** itself apply the Kubernetes manifests or perform a Kubernetes rollout. Also, CI invokes some scripts directly rather than running the complete DVC graph with `dvc repro`; the data-validation step is allowed to fail. Thus the existence of DVC stages does not mean every CI run enforces all of them.

### 9.2 Docker and Compose

`Dockerfile` packages the Python API runtime. `docker-compose.yml` connects the API with Prometheus, Alertmanager, Grafana, and a traffic simulator.

The image does not include generated model weights. Compose mounts the models directory; other deployments must arrange model-file availability themselves.

### 9.3 Kubernetes

Kubernetes deployment and autoscaling manifests exist under `deploy/k8s/`. Their presence does not mean the GitHub Actions workflow applies them. The serving artifact and model-volume requirements should be checked for whichever deployment mechanism is actually used.

## 10. Test suite inventory

The repository contains **99 test-function definitions across 15 modules**, based on source inventory. This is not a test execution result: no tests were run for this walkthrough. There are no visible `pytest.mark.parametrize` decorators in the inventory, though pytest collection can still differ if runtime conditions apply.

Run the project’s documented command to verify the current state:

```text
python -m pytest tests/ -v --tb=short
```

### `tests/test_alerting.py` — 5

- `test_prometheus_alert_rules_yaml_validity` — parses Prometheus alert rules.
- `test_alertmanager_config_yaml_validity` — parses Alertmanager configuration.
- `test_p99_latency_alert_condition_evaluation` — checks the latency alert condition.
- `test_alertmanager_firing_webhook_triggers_closed_loop` — firing webhook dispatches remediation.
- `test_alertmanager_resolved_webhook_does_not_retrain` — resolved alert does not retrain.

### `tests/test_api.py` — 19

- `test_health_endpoint`, `test_ready_endpoint`, `test_metadata_endpoint` — health, readiness, and metadata responses.
- `test_metrics_endpoint` — Prometheus metrics endpoint.
- `test_reload_endpoint`, `test_rollback_endpoint` — model reload and rollback.
- `test_predict_endpoint`, `test_predict_dimension_mismatch_returns_422`, `test_predict_nan_input_triggers_fail_closed_fallback` — normal, malformed-shape, and non-finite predictions.
- `test_compatibility_check_endpoint`, `test_transfer_diagnose_endpoint` — compatibility and diagnosis responses.
- `test_shadow_telemetry_valid`, `test_shadow_telemetry_stale_fallback` — shadow inference and stale-input fallback.
- `test_district_coordinate_endpoint` — district-coordination endpoint.
- `test_drift_alert_webhook` — drift webhook handling.
- `test_correlation_id_and_timing_headers` — request correlation/timing headers.
- `test_api_key_security_middleware` — API-key middleware behavior.
- `test_persistent_structured_logging` — structured log persistence.
- `test_drift_incident_audit_trail_and_history` — drift incident history/audit.

### `tests/test_assets.py` — 6

- `test_asset_descriptor_validation` — descriptor validation.
- `test_descriptor_yaml_roundtrip` — descriptor serialization round-trip.
- `test_unseen_dummy_asset_onboarding` — onboarding an unseen asset.
- `test_all_registered_descriptors_valid` — all registered descriptor files validate.
- `test_descriptor_to_vector` — numeric-vector encoding.
- `test_descriptor_expanded_fields` — expanded descriptor fields and encoding.

### `tests/test_closed_loop.py` — 5

- `test_continuous_drift_monitor_buffer_and_status` — monitor buffer, status, and reset.
- `test_continuous_drift_monitor_detects_distribution_shift` — shifted observation detection.
- `test_autonomous_retrain_and_hotswap_pipeline` — retraining, gate approval, registry update, and hot-swap.
- `test_drift_monitor_endpoints` — monitor endpoints.
- `test_continuous_drift_monitor_background_worker_lifecycle` — worker startup/shutdown.

### `tests/test_compatibility.py` — 8

- `test_compatible_asset_gets_high_score` — compatible-asset score.
- `test_unseen_family_gets_lower_score` — unseen-family score.
- `test_incompatible_action_space_warns` — action mismatch warnings.
- `test_report_formatting`, `test_compatibility_report_to_dict` — report display and serialization.
- `test_distance_metrics` — descriptor distance metrics.
- `test_cross_family_hierarchical_scoring` — cross-family scoring.
- `test_physical_deadline_infeasibility_warning` — deadline/power infeasibility warning.

### `tests/test_data_validation.py` — 6

- `test_valid_dataframe_passes` — valid sample data passes.
- `test_out_of_bounds_temperature_fails` — rejects out-of-range temperature.
- `test_negative_solar_generation_fails` — rejects negative generation.
- `test_nan_missing_values_fails` — rejects missing/non-finite values.
- `test_empty_dataframe_fails` — rejects empty data.
- `test_file_and_directory_validation` — file and directory inputs.

### `tests/test_district.py` — 3

- `test_district_dispatch_under_feeder_limit` — dispatch stays within feeder capacity.
- `test_district_curtailment_enforced_when_exceeding_capacity` — curtailment above capacity.
- `test_district_simulate_24h_cycle` — full-day district simulation.

### `tests/test_env_smoke.py` — 3

- `test_smoke_2023_no_control_simulation` — no-control CityLearn smoke test.
- `test_smoke_2023_tou_rbc_simulation` — time-of-use controller smoke test.
- `test_ev_2022_env_initialization` — EV scenario environment initialization.

### `tests/test_envs.py` — 9

- `test_water_heater_env_runs`, `test_deferrable_load_env_runs` — environment stepping.
- `test_asset_conditioned_wrapper_extends_obs` — descriptor extends observations.
- `test_domain_randomization_adds_noise`, `test_domain_randomization_descriptor` — domain-randomization behavior.
- `test_battery_storage_env_dynamics` — battery state/dynamics.
- `test_ev_charging_env_deadline_and_unserved_penalty` — EV deadline and service penalty.
- `test_thermal_storage_env_runs` — thermal-storage stepping.
- `test_fleet_vpp_coordination_and_safety_curtailment` — fleet coordination and curtailment.

### `tests/test_explain.py` — 7

- `test_explanation_generator_battery`, `test_explanation_generator_hold`, `test_explanation_generator_ev` — text explanations for battery, hold, and EV actions.
- `test_explanation_with_attribution` — explanation uses attribution.
- `test_gradient_attributor` — finite-difference attribution output.
- `test_faithfulness_checker`, `test_faithfulness_detects_unfaithful` — faithfulness evaluation and failure detection.

### `tests/test_features.py` — 5

- `test_temporal_cyclical_encoding` — cyclical time features.
- `test_net_load_computation` — net-load derivation.
- `test_lag_features_no_future_leakage` — lag leakage prevention.
- `test_scaler_no_test_leakage` — train-only scaling.
- `test_features_yaml_registry_valid` — feature-registry configuration.

### `tests/test_monitor.py` — 5

- `test_psi_identical_distributions`, `test_psi_drift_detection` — PSI baseline and drift detection.
- `test_ks_test` — KS-test calculation.
- `test_inject_sensor_drift` — sensor drift injection.
- `test_monitor_performance_metrics` — detection and false-alarm metrics.

### `tests/test_registry.py` — 2

- `test_promotion_gate_pass_and_rollback` — promotion and rollback state.
- `test_promotion_gate_rejects_violator` — rejection when a KPI violates the gate.

### `tests/test_shadow_mode.py` — 5

- `test_valid_telemetry_inference` — valid telemetry inference.
- `test_stale_telemetry_triggers_fail_closed_fallback` — stale data fallback.
- `test_corrupted_nan_telemetry_triggers_fallback` — NaN fallback.
- `test_unsupported_schema_version_triggers_fallback` — unsupported-schema fallback.
- `test_latency_sla_benchmarks` — inference latency check.

### `tests/test_transfer.py` — 11

- `test_diagnosis_detects_action_mismatch`, `test_diagnosis_detects_constraint_violation` — diagnosis of action and constraint issues.
- `test_action_adapter_rescales`, `test_action_adapter_from_descriptors` — action adaptation.
- `test_observation_adapter_pads`, `test_observation_adapter_truncates` — observation shape adaptation.
- `test_constraint_mask_clips` — constraint clipping.
- `test_diagnosis_generates_asset_optimization_plan` — optimization-plan generation.
- `test_asset_optimization_recommends_power_for_ev_deadline` — EV power recommendation.
- `test_asset_optimization_recommends_capacity_for_storage_duration` — storage capacity recommendation.
- `test_closed_loop_asset_optimization_resolves_bottleneck` — modeled bottleneck after asset optimization.

## 11. Recommended reading order

1. `src/assets/schema.py` — shared asset contract.
2. `src/envs/custom_assets.py` — simulated dynamics and rewards.
3. `src/training/train_generalist_runner.py` — active generalist training path.
4. `src/rle/run_baselines.py`, `src/rle/forecast.py`, and `src/rle/common.py` — baselines, forecasting, and KPIs.
5. `src/compatibility/checker.py` and `src/transfer/` — compatibility and transfer workflow.
6. `src/registry/gate.py` and `src/serving/api.py` — promotion and serving.
7. `src/monitor/`, `monitoring/`, `docker-compose.yml`, and `.github/workflows/ci.yml` — monitoring, deployment, and automation.
8. Corresponding files in `tests/` — executable expectations and safety behaviors.

## 12. End-to-end connection summary

```text
CityLearn / processed data
  -> validation and feature engineering
  -> forecasting and baseline evaluation
  -> asset descriptors + simulated environments
  -> SAC training and saved policy artifact
  -> compatibility and transfer evaluation
  -> KPI safety gate and model registry
  -> FastAPI loads active model and serves predictions
  -> safety handling, metrics, and structured logs
  -> Prometheus scrapes metrics; Grafana visualizes; Alertmanager routes alerts
  -> monitoring/Prefect may request candidate retraining
  -> candidate is evaluated and gated before model reload
```

The central connection is: **the descriptor and environment define what the policy sees; training learns from simulated interactions; evaluation and the promotion gate decide whether a candidate is acceptable; serving validates and safely handles inference; monitoring observes the runtime and may request retraining.**
