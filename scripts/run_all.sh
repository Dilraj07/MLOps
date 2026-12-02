#!/usr/bin/env bash
set -e

echo "========================================================"
echo " AI-Based Energy Conservation Awareness System (MLOPS)"
echo " Running Complete Pipeline End-to-End (Phases 1 & 2)"
echo "========================================================"

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

export PYTHONPATH="src:${PYTHONPATH}"
export P1_FAST="${P1_FAST:-1}"

echo ""
echo "[Step 1/8] Running automated unit, environment, and shadow gateway tests..."
python -m pytest tests/ -v

echo ""
echo "[Step 2/8] Running Exploratory Data Analysis (EDA)..."
python -m src.rle.eda

echo ""
echo "[Step 3/8] Building feature engineering tables..."
python -m src.rle.build_features

echo ""
echo "[Step 4/8] Running next-hour load forecasting baselines..."
python -m src.rle.forecast

echo ""
echo "[Step 5/8] Running simulation baselines and RL smoke evaluation..."
python -m src.rle.run_baselines

echo ""
echo "[Step 6/8] Running Phase 2 empirical transfer and compatibility benchmarks..."
python -m src.transfer.experiments

echo ""
echo "[Step 7/8] Generating evaluation summary..."
python -m src.rle.report

echo ""
echo "[Step 8/8] Running live server network socket E2E integration test..."
python scripts/test_live_server_e2e.py

echo ""
echo "========================================================"
echo " Complete Pipeline Executed Successfully!"
echo "========================================================"
