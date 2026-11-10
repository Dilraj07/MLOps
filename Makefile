.PHONY: help setup test test-e2e lint eda features forecast baselines train-generalist report artifacts serve ui docker-build docker-up docker-down docker-status docker-logs clean

PYTHON ?= python

help:
	@echo "MLOps Production Pipeline CLI Commands:"
	@echo "  make setup            - Install pinned dependencies"
	@echo "  make lint             - Run Ruff code quality and style checks"
	@echo "  make test             - Run unit & integration test suite (99 tests)"
	@echo "  make test-e2e         - Run live network socket end-to-end integration test"
	@echo "  make train-generalist - Train Multi-Asset Generalist SAC policy & forecaster"
	@echo "  make eda              - Run exploratory data analysis and generate profile plots"
	@echo "  make features         - Build engineered feature tables"
	@echo "  make forecast         - Train and evaluate load forecasters"
	@echo "  make baselines        - Run baseline simulation controllers"
	@echo "  make report           - Generate evaluation report"
	@echo "  make artifacts        - Register 11 MLOps coursework artifacts to W&B"
	@echo "  make serve            - Launch production FastAPI inference & shadow server"
	@echo "  make ui               - Launch interactive Streamlit operations platform"
	@echo "  make docker-build     - Build hardened production Docker container"
	@echo "  make docker-up        - Start complete 5-container production stack with persistent TSDB"
	@echo "  make docker-down      - Gracefully terminate Docker compose stack"
	@echo "  make docker-status    - Inspect health and runtime status of Docker compose services"
	@echo "  make docker-logs      - Stream live logs from all Docker compose services"

setup:
	pip install --upgrade pip
	pip install "numpy==1.26.4" "scikit-learn<=1.2.2" "gymnasium==0.28.1" "stable-baselines3==2.0.0" "simplejson" "pyyaml" "matplotlib" "seaborn" "lz4" "pytest" "scipy" "ruff>=0.1.0"
	pip install --no-deps "citylearn==3.0.2"

lint:
	$(PYTHON) -m ruff check src/ tests/

test:
	$(PYTHON) -m pytest tests/ -v --tb=short

test-e2e:
	$(PYTHON) scripts/test_live_server_e2e.py

train-generalist:
	$(PYTHON) -m src.training.train_generalist_runner

eda:
	$(PYTHON) -m src.rle.eda

features:
	$(PYTHON) -m src.rle.build_features

forecast:
	$(PYTHON) -m src.rle.forecast

baselines:
	$(PYTHON) -m src.rle.run_baselines

report:
	$(PYTHON) -m src.rle.report

artifacts:
	$(PYTHON) scripts/log_artifacts_to_wandb.py

serve:
	uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

ui:
	streamlit run app.py

docker-build:
	docker build -t energy-controller:latest .

docker-up:
	docker compose up -d

docker-down:
	docker compose down

docker-status:
	docker compose ps

docker-logs:
	docker compose logs -f

monitor-flow:
	$(PYTHON) src/pipeline/automated_monitoring_flow.py

monitor-serve:
	$(PYTHON) scripts/run_prefect_worker.py

tunnel-ui:
	bin/cloudflared tunnel --url http://localhost:8501

tunnel-grafana:
	bin/cloudflared tunnel --url http://localhost:3000

tunnel-api:
	bin/cloudflared tunnel --url http://localhost:8000
