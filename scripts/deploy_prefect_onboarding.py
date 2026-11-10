"""
Deploy Production Asset Onboarding Pipeline to Prefect Cloud.
Registers the onboarding and transfer pipeline to workspace 'dilraj07/mlops'.
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.abspath("."))

from src.pipeline.flows import run_production_pipeline  # noqa: E402

if __name__ == "__main__":
    print("[*] Registering production asset onboarding deployment to Prefect Cloud...")
    deployment = run_production_pipeline.to_deployment(
        name="production-asset-onboarding-service",
        tags=["production", "asset-onboarding", "zero-shot-transfer", "safety-gate"],
        description="Production asset onboarding: compatibility assessment, transfer evaluation, SHAP explainability, and safety promotion gate.",
        version="2.0.0",
    )
    deployment.apply()
    print("[+] Successfully registered deployment 'production-asset-onboarding-pipeline/production-asset-onboarding-service' in Prefect Cloud!")
