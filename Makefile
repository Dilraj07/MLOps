.PHONY: help setup test audit eda baselines clean docker-build

PYTHON ?= python

help:
	@echo "MLOps Pipeline CLI Commands:"
	@echo "  make setup        - Install pinned dependencies"
	@echo "  make test         - Run test suite (pytest)"
	@echo "  make eda          - Run exploratory data analysis and generate profile plots"
	@echo "  make features     - Build engineered feature tables"
	@echo "  make forecast     - Train and evaluate load forecasters"
	@echo "  make baselines    - Run baseline simulation controllers"
	@echo "  make report       - Generate Phase 1 evaluation report"
	@echo "  make docker-build - Build reproducible Docker container"

setup:
	pip install --upgrade pip
	pip install "numpy==1.26.4" "scikit-learn<=1.2.2" "gymnasium==0.28.1" "stable-baselines3==2.0.0" "simplejson" "pyyaml" "matplotlib" "seaborn" "lz4" "pytest" "scipy"
	pip install --no-deps "citylearn==3.0.2"

test:
	$(PYTHON) -m pytest tests/ -v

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

docker-build:
	docker build -t energy-controller:phase1 .
