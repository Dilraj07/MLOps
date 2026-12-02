@echo off
setlocal
echo ========================================================
echo  AI-Based Energy Conservation Awareness System (MLOPS)
echo  Running Complete Pipeline End-to-End (Phases 1 ^& 2)
echo ========================================================

set "PYTHONPATH=src;%PYTHONPATH%"
if "%P1_FAST%"=="" set "P1_FAST=1"

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

echo.
echo [Step 1/8] Running automated unit, environment, and shadow gateway tests...
python -m pytest tests/ -v
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo [Step 2/8] Running Exploratory Data Analysis (EDA)...
python -m src.rle.eda
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo [Step 3/8] Building feature engineering tables...
python -m src.rle.build_features
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo [Step 4/8] Running next-hour load forecasting baselines...
python -m src.rle.forecast
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo [Step 5/8] Running simulation baselines and RL smoke evaluation...
python -m src.rle.run_baselines
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo [Step 6/8] Running Phase 2 empirical transfer and compatibility benchmarks...
python -m src.transfer.experiments
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo [Step 7/8] Generating evaluation summary...
python -m src.rle.report
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo [Step 8/8] Running live server network socket E2E integration test...
python scripts/test_live_server_e2e.py
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo ========================================================
echo  Complete Pipeline Executed Successfully!
echo ========================================================
endlocal
