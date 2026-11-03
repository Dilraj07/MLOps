# Local Development Runbook

## 1. Prerequisites

- Git.
- Python version selected in the repository lockfile (initial target Python 3.11; verify package compatibility).
- Docker Engine/Desktop and Docker Compose plugin for local infrastructure.
- Access to approved DVC remote storage.
- W&B account/project access.
- Optional Prefect server/work pool access for orchestration development.

## 2. Clone and create environment

```bash
git clone <TEAM_REPOSITORY_URL>
cd flexible-energy-rl

python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
.venv\\Scripts\\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

The project must commit a tested dependency lockfile. Use the lockfile install command selected by the team rather than independently upgrading packages.

## 3. Configure credentials

Create a local `.env` from `.env.example` if required. Keep `.env` out of Git.

Configure:
- W&B authentication;
- DVC remote credentials;
- Prefect API/server connection if used.

Do not paste tokens into source files, notebooks or logs.

## 4. Initialize and retrieve data

```bash
dvc pull
python -m src.data.validate --config configs/data.yaml
```

If the repository is newly initialized, follow the DVC setup and remote configuration documented in `docs/08-mlops-platform.md`.

## 5. Validate environment

```bash
pytest -q
python -m src.environments.smoke_test
```

The smoke test must run a short episode and report observation/action bounds, reward components and constraint outcomes.

## 6. Run a small training experiment

```bash
python -m src.training.train --config configs/rl/sac.yaml
python -m src.evaluation.evaluate --config configs/evaluation.yaml
```

Use a smoke configuration before launching full experiments. Record W&B run ID and artifact reference.

## 7. Run local services

```bash
docker compose up --build
```

Expected local endpoints are defined in the deployment configuration:
- API docs: `/docs` on the API host.
- Prometheus: configured local port.
- Grafana: configured local port.

Credentials and ports must be documented in `.env.example` and the Compose file; do not assume default credentials are safe.

## 8. Troubleshooting

- Dependency conflict: rebuild environment from lockfile; do not randomly upgrade packages.
- DVC pull failure: verify remote URL and credentials.
- W&B failure: verify project/team permissions and network access.
- Environment checker failure: inspect schema, action/observation bounds and Gymnasium API.
- API not ready: inspect manifest, model path and safety dependency health.
- Prometheus target down: inspect scrape config and Docker network/service names.
