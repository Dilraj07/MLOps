#!/usr/bin/env bash
set -e

echo "=== Running Phase 1 Pipeline End-to-End ==="

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

export PYTHONPATH="src:${PYTHONPATH}"
export P1_FAST="${P1_FAST:-1}"

echo "Step 1: Running automated unit and smoke tests..."
pytest tests/ -v

echo "Step 2: Running Exploratory Data Analysis (EDA)..."
python -m src.rle.eda

echo "Step 3: Building feature engineering tables..."
python -m src.rle.build_features

echo "Step 4: Running next-hour load forecasting baselines..."
python -m src.rle.forecast

echo "Step 5: Running simulation baselines and RL smoke evaluation..."
python -m src.rle.run_baselines

echo "Step 6: Generating Phase 1 evaluation report..."
python -m src.rle.report

echo "=== Pipeline Completed Successfully! ==="
cat reports/PHASE1_EVALUATION.md
