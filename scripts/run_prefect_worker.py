"""
Continuous Prefect Deployment Runner & Scheduler.
Serves registered Prefect Cloud deployments, continuously listening for
scheduled runs, telemetry audits, and automated closed-loop retrains.
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.abspath("."))

from src.pipeline.automated_monitoring_flow import run_automated_monitoring  # noqa: E402
from src.pipeline.flows import run_production_pipeline  # noqa: E402

if __name__ == "__main__":
    print("[*] Starting Prefect Cloud continuous deployment runner...")
    print(f"[*] Workspace: {os.getenv('PREFECT_API_URL')}")

    # Build deployments with active schedule
    monitoring_dep = run_automated_monitoring.to_deployment(
        name="automated-hourly-drift-monitor",
        interval=3600,
        tags=["production", "automated-monitoring"],
        version="2.0.0",
    )
    onboarding_dep = run_production_pipeline.to_deployment(
        name="production-asset-onboarding-service",
        tags=["production", "asset-onboarding"],
        version="2.0.0",
    )

    from prefect import serve
    print("[+] Serving deployments in Prefect Cloud. Listening for scheduled triggers...")
    serve(monitoring_dep, onboarding_dep)
