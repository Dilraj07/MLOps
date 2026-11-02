# RL Controller for Flexible Energy Assets

**Project documentation repository**  
**Document set version:** 1.0  
**Status:** Engineering baseline — subject to architecture review and controlled change  
**Project class:** Research and industry-oriented software engineering prototype

## 1. Purpose

This repository defines the complete technical, research, operational and governance approach for developing a self-learning reinforcement-learning controller that can transfer across heterogeneous flexible energy assets.

The central research question is:

> Can one self-learning RL controller, using a unified asset interface, transfer across heterogeneous energy asset families and adapt to previously unseen assets with little or no retraining?

The project will establish evidence for where cross-asset transfer works, where it needs adaptation, and where it should be rejected. It will not claim universal compatibility with every possible energy device.

## 2. Documentation map

| Document | Purpose |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Repository rules and instructions for AI coding agents and human contributors |
| [`docs/00-project-charter.md`](docs/00-project-charter.md) | Scope, objectives, stakeholders, outcomes and non-goals |
| [`docs/01-requirements.md`](docs/01-requirements.md) | Functional, non-functional and acceptance requirements |
| [`docs/02-system-architecture.md`](docs/02-system-architecture.md) | End-to-end architecture, components and data flow |
| [`docs/03-research-methodology.md`](docs/03-research-methodology.md) | Hypotheses, experimental design, baselines and statistical approach |
| [`docs/04-data-strategy.md`](docs/04-data-strategy.md) | Dataset strategy, sourcing, lineage, validation and splits |
| [`docs/05-asset-interface.md`](docs/05-asset-interface.md) | Canonical asset contract, adapters, observations and actions |
| [`docs/06-rl-model-development.md`](docs/06-rl-model-development.md) | SAC/PPO, multi-task training, domain randomization and adaptation |
| [`docs/07-compatibility-engine.md`](docs/07-compatibility-engine.md) | Interface, behavior, constraint and empirical transfer checks |
| [`docs/08-mlops-platform.md`](docs/08-mlops-platform.md) | Git, DVC, Parquet, W&B, Prefect and GitHub Actions |
| [`docs/09-serving-and-deployment.md`](docs/09-serving-and-deployment.md) | FastAPI, Docker, release gates, staged deployment and rollback |
| [`docs/10-monitoring-and-iteration.md`](docs/10-monitoring-and-iteration.md) | Prometheus, Grafana, Evidently, alerting and retraining decisions |
| [`docs/11-security-and-governance.md`](docs/11-security-and-governance.md) | Secrets, access, model lineage, data governance and audit |
| [`docs/12-testing-and-validation.md`](docs/12-testing-and-validation.md) | Test strategy, safety verification and release validation |
| [`docs/13-implementation-roadmap.md`](docs/13-implementation-roadmap.md) | Dependency-driven phases, stage gates and workstreams |
| [`docs/14-team-operating-model.md`](docs/14-team-operating-model.md) | Four-person ownership, collaboration and integration responsibilities |
| [`docs/15-risk-register.md`](docs/15-risk-register.md) | Technical, research, delivery and operational risks |
| [`plans/AGENT_IMPLEMENTATION_PLAN.md`](plans/AGENT_IMPLEMENTATION_PLAN.md) | Detailed plan for AI coding agents to implement the repository safely |
| [`plans/ENGINEERING_WORK_BREAKDOWN.md`](plans/ENGINEERING_WORK_BREAKDOWN.md) | Work packages, dependencies, deliverables and definition of done |
| [`runbooks/LOCAL_DEVELOPMENT.md`](runbooks/LOCAL_DEVELOPMENT.md) | Developer environment and local setup |
| [`runbooks/EXPERIMENT_RUNBOOK.md`](runbooks/EXPERIMENT_RUNBOOK.md) | Reproducible training and evaluation workflow |
| [`runbooks/RELEASE_AND_ROLLBACK.md`](runbooks/RELEASE_AND_ROLLBACK.md) | Model promotion, deployment, verification and rollback |
| [`runbooks/INCIDENT_RESPONSE.md`](runbooks/INCIDENT_RESPONSE.md) | Monitoring alert triage and incident handling |
| [`schemas/asset-contract.example.yaml`](schemas/asset-contract.example.yaml) | Example canonical asset metadata |
| [`schemas/model-manifest.example.yaml`](schemas/model-manifest.example.yaml) | Example model provenance and serving manifest |
| [`adr/0001-platform-baseline.md`](adr/0001-platform-baseline.md) | Initial architecture decision record |

## 3. Technology baseline

| Concern | Selected technology | Responsibility |
|---|---|---|
| RL algorithms | Stable-Baselines3, PyTorch | SAC primary; PPO comparison |
| Environment API | Gymnasium | Standardized reset/step and spaces |
| Energy simulation | CityLearn plus custom Gymnasium environments | Simulated dynamics and control episodes |
| Data formats | Parquet, YAML, JSON | Efficient trajectory storage and explicit schemas |
| Data/pipeline versioning | DVC + Git | Dataset and reproducible pipeline versioning |
| Experiment tracking | Weights & Biases | Runs, metrics, configs, checkpoints and artifacts |
| Workflow orchestration | Prefect | Coordinate end-to-end jobs and operational workflows |
| CI | GitHub Actions | PR checks, tests, packaging and container builds |
| Serving | FastAPI | Inference and compatibility APIs |
| Packaging | Docker / Docker Compose | Reproducible service deployment |
| Metrics | Prometheus | Scrape and retain operational time-series metrics |
| Dashboards/alerts | Grafana | Operational visualization and alerting |
| Drift analysis | Evidently | Data quality and feature distribution checks |
| Collaboration | GitHub | Source control, review, issues and releases |

Versions must be pinned and tested together in a lockfile. The table defines responsibilities, not an assumption that every tool is automatically compatible with every other tool or available under every plan.

## 4. Operating principles

1. Safety and service feasibility take precedence over reward maximization.
2. No policy is considered transferable based only on matching input dimensions.
3. A policy is not promoted based only on training reward.
4. Every reported result must be reproducible from a versioned config, dataset/scenario and code revision.
5. Held-out assets and scenarios must remain isolated from model selection.
6. Every inference action passes through validation and a safety layer.
7. Unsupported, stale, malformed or unsafe inputs fail closed to a documented fallback.
8. Monitoring signals trigger investigation and evaluation, not blind automatic retraining or promotion.
9. Build the smallest complete vertical slice, then scale the number of asset families and operational features.
10. This project initially controls simulators and sandbox environments only. Real hardware control requires a separate safety, cybersecurity, legal and engineering approval process.

## 5. How to use this documentation

- Read the project charter, requirements and architecture before implementation.
- Freeze the asset contract before parallelizing environment, RL and serving work.
- Use the roadmap and work breakdown to plan delivery based on dependencies and team capacity.
- Record material design changes as Architecture Decision Records (ADRs).
- Update documentation in the same pull request as code/schema changes.
- Treat the acceptance criteria as gates, not aspirational checkboxes.
