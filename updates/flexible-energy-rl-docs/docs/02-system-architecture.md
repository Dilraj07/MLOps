# 02 — System Architecture

## 1. Architecture overview

```mermaid
flowchart TD
  A[External datasets and scenario data] --> B[Ingestion and validation]
  B --> C[DVC-versioned data and Parquet]
  C --> D[Environment factory and asset adapters]
  D --> E[Gymnasium environments]
  E --> F[RL training: SAC / PPO]
  F --> G[W&B runs, checkpoints and artifacts]
  G --> H[Offline evaluation]
  H --> I[Compatibility engine]
  I --> J{Transfer decision}
  J -->|Accept| K[Approved model artifact]
  J -->|Adapt| L[Few-shot fine-tuning]
  L --> H
  J -->|Optimize| M[Adapter/model redesign]
  M --> H
  J -->|Reject| N[Fallback policy]
  K --> O[FastAPI model service]
  O --> P[Input validation and safety projection]
  P --> Q[Simulator or sandbox client]
  O --> R[Prometheus]
  Q --> R
  R --> S[Grafana dashboards and alerts]
  O --> T[Evidently feature/drift checks]
  T --> U[Review and controlled iteration]
  U --> F
```

## 2. Component responsibilities

### Data layer
- Source manifests and licenses.
- Raw immutable data and curated subsets.
- Timestamp, unit and schema normalization.
- Data quality reports and split definitions.
- Parquet for tabular and trajectory storage.

### Environment layer
- Gymnasium-compatible reset/step interface.
- Asset-specific dynamics and adapters.
- Canonical observation/action mapping.
- Explicit service requirements and constraints.
- Reproducible scenario and seed configuration.

### Learning layer
- Specialist policies and shared multi-task policy.
- SAC primary; PPO comparison.
- Domain randomization and family-balanced sampling.
- Checkpointing, evaluation callbacks and W&B lineage.

### Compatibility layer
- Interface analyzer.
- Behavioral analyzer.
- Constraint validator.
- Empirical transfer evaluator.
- Decision engine: accept, adapt, optimize or reject.

### Safety layer
- Validate proposed action.
- Project action into feasible set where mathematically appropriate.
- Verify post-projection validity.
- Invoke fallback on invalid state, solver failure or unsupported asset.
- Emit reason codes and metrics.

### Serving layer
- Load immutable model bundle.
- Validate request schema and timestamp.
- Resolve asset adapter and normalization.
- Predict, filter and return action with diagnostics.
- Expose health, readiness, metadata and metrics endpoints.

### Operations layer
- Prometheus scrapes metrics.
- Grafana displays metrics and alerts.
- Evidently compares current feature data with reference data.
- Prefect coordinates approved evaluation/retraining workflows.
- Human approval controls model promotion.

## 3. Data flow

1. Source files or simulator scenario are acquired and recorded in a manifest.
2. Validation runs before transformations.
3. Normalized data is stored in versioned Parquet outputs.
4. Environment factory loads the scenario and asset adapters.
5. Training runs consume a pinned configuration and seed.
6. Evaluation writes episode-level data and summary metrics.
7. Compatibility engine consumes asset metadata, probes and policy evaluation.
8. Approved model bundle is published with a manifest.
9. FastAPI loads the bundle and serves sandbox requests.
10. Metrics and drift evidence are reviewed; iteration is controlled through a new experiment and release.

## 4. Architectural invariants

- The policy never directly interprets raw device-specific schemas.
- The adapter is responsible for mapping device state and action semantics.
- Hard constraints are enforced independently of reward penalties.
- The compatibility engine may reject an asset even if the interface is technically parseable.
- The API cannot load an artifact without a valid manifest.
- Every model action has a policy version and diagnostics.
- The simulator remains the source of ground-truth outcomes for research evaluation.
- Monitoring does not replace offline evaluation.

## 5. Deployment topology

Initial topology is a local or team-managed sandbox:
- FastAPI inference container.
- Simulator/client process.
- Prometheus.
- Grafana.
- Optional Prefect server/worker.
- W&B hosted tracking/artifact service.
- DVC remote storage.

A later staging topology may use a managed container host and managed object storage. Cloud provider selection, identity integration, network boundaries, backups and cost limits must be decided in a separate ADR before implementation.
