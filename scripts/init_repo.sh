#!/usr/bin/env bash
set -e

echo "=== Initializing Git and DVC repository ==="

if [ ! -d ".git" ]; then
    git init -b main
    git config user.name "Energy ML Team" || true
    git config user.email "energy-ml@example.com" || true
    echo "Git repository initialized."
fi

# Initialize DVC
if command -v dvc &> /dev/null; then
    if [ ! -d ".dvc" ]; then
        dvc init
        mkdir -p dvc_remote
        dvc remote add -d local_storage dvc_remote -f
        echo "DVC initialized with local storage remote."
    fi
else
    echo "DVC not in PATH yet; will initialize once environment is active."
fi

echo "Repository setup complete."
