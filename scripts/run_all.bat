@echo off
setlocal
echo === Running Phase 1 Pipeline End-to-End ===

set "PYTHONPATH=src;%PYTHONPATH%"
if "%P1_FAST%"=="" set "P1_FAST=1"

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

echo Step 1: Running automated unit and smoke tests...
python -m pytest tests/ -v
if %errorlevel% neq 0 exit /b %errorlevel%

echo Step 2: Running Exploratory Data Analysis (EDA)...
python -m src.rle.eda
if %errorlevel% neq 0 exit /b %errorlevel%

echo Step 3: Building feature engineering tables...
python -m src.rle.build_features
if %errorlevel% neq 0 exit /b %errorlevel%

echo Step 4: Running next-hour load forecasting baselines...
python -m src.rle.forecast
if %errorlevel% neq 0 exit /b %errorlevel%

echo Step 5: Running simulation baselines and RL smoke evaluation...
python -m src.rle.run_baselines
if %errorlevel% neq 0 exit /b %errorlevel%

echo Step 6: Generating Phase 1 evaluation report...
python -m src.rle.report
if %errorlevel% neq 0 exit /b %errorlevel%

echo === Pipeline Completed Successfully! ===
type reports\PHASE1_EVALUATION.md
endlocal
