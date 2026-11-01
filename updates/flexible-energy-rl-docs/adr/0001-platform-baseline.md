# ADR 0001 — Initial Platform Baseline

- Status: Proposed baseline; confirm during implementation review
- Date: 2026-11-01

## Context

The project needs a practical research stack for continuous-control RL, heterogeneous simulation, reproducible datasets, experiment tracking, orchestration, serving and monitoring.

## Decision

- Stable-Baselines3 + PyTorch for SAC and PPO.
- Gymnasium as environment API.
- CityLearn for supported energy-community/building scenarios; custom Gymnasium environments for unsupported asset families.
- Parquet for trajectory and processed tabular data.
- DVC + Git for data and pipeline versioning.
- Weights & Biases for experiment tracking and artifacts.
- Prefect for workflow orchestration.
- GitHub Actions for CI.
- FastAPI and Docker for sandbox inference.
- Prometheus and Grafana for operational metrics and dashboards.
- Evidently for feature/data drift analysis.

## Rationale

This stack uses widely adopted Python tooling and separates experiment tracking, data versioning, orchestration, CI, serving and monitoring responsibilities.

## Consequences

- Dependency versions must be tested and pinned together.
- W&B registry capabilities and workspace permissions must be verified.
- DVC remote storage must be selected and secured.
- Prefect deployment mode must be selected after local workflow validation.
- CityLearn scenario capabilities must be inspected; it is not assumed to cover every asset.
- Real hardware control is explicitly excluded from this baseline.

## Alternatives to revisit

- Alternative RL libraries if custom hybrid/discrete action semantics become central.
- Alternative experiment tracking/registry if workspace capability or governance requirements cannot be met.
- Managed monitoring/storage if the project moves beyond a team sandbox.
