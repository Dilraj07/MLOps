@echo off
echo === Setting up Python environment ===

if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo Installing pinned dependencies...
pip install -r requirements.lock

echo Fetching datasets...
python scripts/fetch_data.py

echo Environment setup complete.
