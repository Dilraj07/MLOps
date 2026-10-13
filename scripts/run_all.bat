@echo off
setlocal
echo === Running Phase 1 Pipeline End-to-End ===

set "PYTHONPATH=src;%PYTHONPATH%"
if "%P1_FAST%"=="" set "P1_FAST=1"

echo Step 1: Running automated unit and smoke tests...
.venv\Scripts\pytest.exe tests/ -v
if %errorlevel% neq 0 exit /b %errorlevel%

echo Step 2: Running Exploratory Data Analysis (EDA)...
.venv\Scripts\python.exe -m src.rle.eda
if %errorlevel% neq 0 exit /b %errorlevel%

echo Step 3: Building feature engineering tables...
.venv\Scripts\python.exe -m src.rle.build_features
if %errorlevel% neq 0 exit /b %errorlevel%

echo Step 4: Running next-hour load forecasting baselines...
.venv\Scripts\python.exe -m src.rle.forecast
if %errorlevel% neq 0 exit /b %errorlevel%

echo Step 5: Running simulation baselines and RL smoke evaluation...
.venv\Scripts\python.exe -m src.rle.run_baselines
if %errorlevel% neq 0 exit /b %errorlevel%

echo Step 6: Generating Phase 1 evaluation report...
.venv\Scripts\python.exe -m src.rle.report
if %errorlevel% neq 0 exit /b %errorlevel%

echo === Pipeline Completed Successfully! ===
type reports\PHASE1_EVALUATION.md
endlocal
