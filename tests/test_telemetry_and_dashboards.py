"""
Unit tests for W&B and Prefect dashboard telemetry, naming conventions,
artifact organization, failure visibility, and cross-platform linking.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.pipeline.telemetry import (
    PipelineExecutionTracker,
    configure_wandb_metrics,
    format_evaluation_kpis,
    init_wandb_run,
    log_wandb_artifact,
    log_wandb_evaluation_kpis,
)
from src.training.callbacks import (
    SafetyConstraintCallback,
    TrajectoryParquetCallback,
    WandbTrainingCallback,
)


def _mock_wandb():
    wb = MagicMock()
    wb.run = MagicMock()
    wb.run.id = "wb-run-123"
    wb.run.name = "test-run"
    wb.run.get_url.return_value = "https://wandb.ai/test/energy-rl-controller/runs/wb-run-123"
    wb.Table = MagicMock(side_effect=lambda **kwargs: kwargs)
    wb.Artifact = MagicMock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs, add_file=MagicMock()))
    wb.init.return_value = wb.run
    return wb


def test_configure_wandb_metrics_defines_clean_sections():
    wb = _mock_wandb()
    configure_wandb_metrics(wb)
    defined = [call.args[0] for call in wb.define_metric.call_args_list]
    assert "Training/Step" in defined
    assert "Training/Mean Episode Reward" in defined
    assert "Training/Actor Loss" in defined
    assert "Training/Critic Loss" in defined
    assert "Training/Learning Rate" in defined
    assert "Evaluation/Electricity Cost Ratio" in defined
    assert "Evaluation/Daily Peak Ratio" in defined
    assert "Evaluation/Thermal Discomfort (deg-h)" in defined
    assert "Evaluation/Unserved Energy (kWh)" in defined
    assert "Safety/Constraint Violation Rate" in defined
    assert "Drift/Temperature PSI" in defined
    assert "Serving/Inference Latency (ms)" in defined


def test_format_and_log_evaluation_kpis():
    raw_kpis = {
        "cost_total": 0.88,
        "daily_peak_average": 0.94,
        "carbon_emissions_total": 0.91,
        "discomfort_cold": 0.0,
        "discomfort_hot": 0.0,
        "unserved_energy": 0.0,
    }
    formatted = format_evaluation_kpis(raw_kpis)
    assert formatted["Evaluation/Electricity Cost Ratio"] == 0.88
    assert formatted["Evaluation/Daily Peak Ratio"] == 0.94
    assert formatted["Evaluation/Carbon Emissions Ratio"] == 0.91
    assert formatted["Evaluation/Thermal Discomfort (deg-h)"] == 0.0
    assert formatted["Evaluation/Unserved Energy (kWh)"] == 0.0

    wb = _mock_wandb()
    log_wandb_evaluation_kpis(
        wb,
        raw_kpis,
        evaluation_mode="zero_shot",
        asset_id="battery_10kwh",
        gate_decision="PASS",
    )
    assert wb.log.call_count == 2
    first_payload = wb.log.call_args_list[0].args[0]
    assert first_payload["Evaluation/Safety Gate Passed"] == 1.0
    second_payload = wb.log.call_args_list[1].args[0]
    assert "Evaluation/Model Performance Summary" in second_payload


def test_init_wandb_run_attaches_lineage_and_prefect_context(monkeypatch):
    wb = _mock_wandb()
    monkeypatch.setattr(
        "src.pipeline.telemetry.get_prefect_run_context",
        lambda: {
            "prefect_flow_run_id": "prefect-flow-999",
            "prefect_flow_name": "asset_onboarding_pipeline",
            "prefect_deployment_id": None,
            "prefect_task_run_id": None,
            "prefect_ui_run_url": "https://app.prefect.cloud/runs/flow-run/prefect-flow-999",
        },
    )
    init_wandb_run(
        wb,
        name="train-generalist-sac-seed42",
        job_type="generalist-training",
        config={"algorithm": "SAC"},
    )
    init_cfg = wb.init.call_args.kwargs["config"]
    assert init_cfg["prefect_flow_run_id"] == "prefect-flow-999"
    assert init_cfg["prefect_flow_name"] == "asset_onboarding_pipeline"
    assert "dataset_version" in init_cfg
    assert "git_commit" in init_cfg


def test_log_wandb_artifact_includes_lineage_metadata(tmp_path):
    wb = _mock_wandb()
    dummy_file = tmp_path / "weights.zip"
    dummy_file.write_bytes(b"weights")
    log_wandb_artifact(
        wb,
        name="model-release-generalist-sac",
        artifact_type="model",
        file_paths=[str(dummy_file)],
        description="Test release",
        aliases=["latest"],
    )
    wb.log_artifact.assert_called_once()
    art = wb.Artifact.call_args.kwargs
    assert art["type"] == "model"
    assert art["metadata"]["wandb_run_id"] == "wb-run-123"
    assert "dataset_version" in art["metadata"]


def test_wandb_training_and_safety_callbacks(monkeypatch):
    wb = _mock_wandb()
    monkeypatch.setattr("src.training.callbacks.wandb", wb)

    cb = WandbTrainingCallback(log_freq=1)
    cb.n_calls = 1
    cb.num_timesteps = 100
    cb.model = SimpleNamespace(
        ep_info_buffer=[{"r": -12.5, "l": 24}],
        logger=SimpleNamespace(
            name_to_value={
                "train/actor_loss": -1.23,
                "train/critic_loss": 0.45,
                "train/learning_rate": 0.0003,
            }
        ),
    )
    assert cb._on_step() is True
    logged = wb.log.call_args.args[0]
    assert logged["Training/Step"] == 100
    assert logged["Training/Mean Episode Reward"] == -12.5
    assert logged["Training/Actor Loss"] == -1.23
    assert logged["Training/Critic Loss"] == 0.45
    assert logged["Training/Learning Rate"] == 0.0003

    scb = SafetyConstraintCallback(check_freq=1)
    scb.num_timesteps = 100
    scb.locals = {"infos": [{"indoor_temperature": 28.5}]}
    assert scb._on_step() is True
    safety_logged = wb.log.call_args.args[0]
    assert safety_logged["Safety/Constraint Violation Rate"] == 1.0
    assert safety_logged["Safety/Total Violations"] == 1


def test_trajectory_callback_consolidates_wandb_artifact(tmp_path, monkeypatch):
    wb = _mock_wandb()
    monkeypatch.setattr("src.training.callbacks.wandb", wb)

    tcb = TrajectoryParquetCallback(save_dir=str(tmp_path), flush_freq=1, run_name="test_run")
    tcb._init_callback()
    tcb.n_calls = 1
    tcb.num_timesteps = 1
    tcb.locals = {
        "obs_tensor": np.array([[0.1, 0.2]]),
        "actions": np.array([[0.5]]),
        "rewards": np.array([-0.1]),
        "dones": np.array([False]),
    }
    tcb._on_step()
    # Should not spam W&B artifacts on intermediate flush
    assert wb.log_artifact.call_count == 0
    # Should log once at training end
    tcb._on_training_end()
    assert wb.log_artifact.call_count == 1
    assert wb.Artifact.call_args.kwargs["type"] == "training-trajectory"


def test_pipeline_execution_tracker_records_stages_and_failures():
    tracker = PipelineExecutionTracker(
        pipeline_name="asset_onboarding_pipeline",
        responsibility="Validate and onboard new energy assets.",
        model_version="generalist_sac.zip",
    )
    tracker.capture_wandb_run(
        SimpleNamespace(id="wb-777", get_url=lambda: "https://wandb.ai/test/runs/wb-777")
    )

    res = tracker.run_stage("asset_registration_and_validation", lambda x: x * 2, 21)
    assert res == 42

    with pytest.raises(ValueError, match="bad yaml"):
        tracker.run_stage(
            "compatibility_assessment",
            lambda: (_ for _ in ()).throw(ValueError("bad yaml")),
            remediation_hint="Fix descriptor YAML.",
        )

    md = tracker.build_summary_markdown(final_status="FAILED")
    assert "asset_onboarding_pipeline" in md
    assert "wb-777" in md
    assert "compatibility_assessment" in md
    assert "ValueError: bad yaml" in md
    assert "Fix descriptor YAML." in md

