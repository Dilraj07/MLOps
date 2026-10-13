#!/usr/bin/env bash
set -e

echo "=== Setting up Python environment ==="

PYTHON_BIN="python3"
if command -v python3.11 &> /dev/null; then
    PYTHON_BIN="python3.11"
fi

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment using $PYTHON_BIN..."
    $PYTHON_BIN -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip

echo "Installing pinned dependencies..."
pip install -r requirements.lock

echo "Fetching datasets..."
python scripts/fetch_data.py

echo "Environment setup complete: $(python --version)"
