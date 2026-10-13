@echo off
echo === Initializing Git and DVC repository ===

if not exist ".git" (
    git init -b main
    git config user.name "Energy ML Team" 2>nul
    git config user.email "energy-ml@example.com" 2>nul
    echo Git repository initialized.
)

if exist ".venv\Scripts\dvc.exe" (
    if not exist ".dvc" (
        .venv\Scripts\dvc.exe init
        if not exist "dvc_remote" mkdir dvc_remote
        .venv\Scripts\dvc.exe remote add -d local_storage dvc_remote -f
        echo DVC initialized with local storage remote.
    )
)

echo Repository setup complete.
