"""
Deploy Automated Energy RL Controller Monitoring to Prefect Cloud.
Registers the scheduled monitoring deployment to workspace 'dilraj07/mlops'.
Schedule: Hourly automated drift audit, model health verification, and W&B sync.
"""
import os
import sys

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.abspath("."))

from src.pipeline.automated_monitoring_flow import run_automated_monitoring  # noqa: E402

if __name__ == "__main__":
    print("[*] Registering automated monitoring deployment to Prefect Cloud...")
    deployment = run_automated_monitoring.to_deployment(
        name="automated-hourly-drift-monitor",
        interval=3600,  # Scheduled hourly
        tags=["production", "automated-monitoring", "energy-controller", "drift-detection"],
        description="Hourly autonomous drift audit, health check, W&B sync, and closed-loop retraining.",
        version="2.0.0",
    )
    deployment.apply()
    print("[+] Successfully registered deployment 'automated-energy-controller-monitoring/automated-hourly-drift-monitor' in Prefect Cloud!")
