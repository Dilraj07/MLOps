# 08 — MLOps Platform

## 1. Tool responsibility matrix

| Tool | Responsibility | Must not be used as |
|---|---|---|
| Git/GitHub | Source, review, issue tracking, releases | Large raw-data storage |
| DVC | Dataset versions and reproducible ML stages | Long-running operational orchestrator |
| Parquet | Efficient structured data/trajectory storage | Model registry |
| W&B | Experiment tracking, metrics, artifacts and lineage | Sole source of truth for code |
| Prefect | Orchestrate training/evaluation/release workflows | Replacement for version control |
| GitHub Actions | CI and repository automation | Full research scheduler for expensive sweeps |

## 2. Git workflow

- Protect `main`.
- Use feature branches and pull requests.
- Require CI checks and review.
- Tag meaningful releases.
- Use ADRs for material architectural changes.
- Keep configs and schema changes in version control.

## 3. DVC

Typical workflow:

```bash
pip install dvc
dvc init
dvc remote add -d team-storage <TEAM_STORAGE_URL>
dvc add data/raw/selected_source
git add data/raw/selected_source.dvc .gitignore
git commit -m "data: add versioned source"
dvc push
```

Use a team-controlled remote with access controls. Test `dvc pull` on a clean developer environment. Do not store credentials in `.dvc/config` if it will be committed; use supported secret/config mechanisms.

## 4. DVC pipeline

Example conceptual `dvc.yaml`:

```yaml
stages:
  validate_data:
    cmd: python -m src.data.validate --config configs/data.yaml
    deps:
      - src/data/validate.py
      - data/raw
    outs:
      - reports/data_quality.json

  prepare:
    cmd: python -m src.data.prepare --config configs/data.yaml
    deps:
      - src/data/prepare.py
      - data/raw
      - configs/data.yaml
    outs:
      - data/processed

  train:
    cmd: python -m src.training.train --config configs/rl/sac.yaml
    deps:
      - src/training/train.py
      - data/processed
      - configs/rl/sac.yaml
    outs:
      - artifacts/checkpoints
    metrics:
      - reports/train_metrics.json

  evaluate:
    cmd: python -m src.evaluation.evaluate --config configs/evaluation.yaml
    deps:
      - src/evaluation/evaluate.py
      - artifacts/checkpoints
    metrics:
      - reports/evaluation.json
```

The actual pipeline must be tested with small fixtures before full datasets.

## 5. W&B

Use W&B for:
- run configs and metrics;
- per-family evaluation charts;
- reward-component tracking;
- checkpoint and dataset artifacts;
- run comparison and lineage.

Required run metadata:
- Git SHA;
- DVC revision/data artifact;
- scenario ID/version;
- seed;
- algorithm/config;
- dependency lock hash;
- hardware;
- evaluation protocol.

Registry and alias capabilities may depend on workspace and plan. If unavailable, use immutable W&B Artifacts and a Git-tagged approval manifest as the promotion record.

## 6. Prefect

Use Prefect to coordinate:
- data validation;
- environment preparation;
- training run submission;
- evaluation;
- compatibility checks;
- artifact packaging;
- approval request;
- deployment/rollback tasks.

Use retries for transient infrastructure errors, not for deterministic invalid data or failed scientific acceptance. Store credentials using supported secret blocks or environment variables. Keep DVC as the reproducibility record for data and pipeline stages.

## 7. GitHub Actions

PR checks:
- formatting/lint;
- unit and integration tests;
- schema validation;
- environment smoke test;
- API tests;
- Docker build;
- dependency and secret scanning where configured.

Do not run expensive full training on every PR. Use scheduled or manually approved workflows for longer experiments.

## 8. Pipeline observability

Each orchestrated run should record:
- run ID;
- owner/trigger;
- source revision;
- config and data versions;
- start/end status;
- task logs;
- retry/failure reason;
- output artifact references.

## 9. Reproducibility and retention

Define retention for:
- raw data;
- processed datasets;
- W&B runs/artifacts;
- checkpoints;
- evaluation outputs;
- logs and monitoring metrics.

Retention must reflect source licenses, team storage budget and reproducibility requirements.
