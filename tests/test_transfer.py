"""Tests for transfer learning diagnosis and adapters."""
from unittest.mock import Mock

import numpy as np
import pytest

from src.assets.schema import AssetDescriptor
from src.compatibility.checker import CompatibilityChecker, CompatibilityReport, TransferVerdict
from src.transfer.adapter import ActionAdapter, ConstraintMask, ObservationAdapter
from src.transfer.diagnosis import DiagnosisResult, FailureCause, TransferFailureDiagnoser


@pytest.fixture
def sample_descriptor():
    return AssetDescriptor(
        asset_id="test_battery", family="electrical_storage",
        capacity=10.0, power_limit=5.0, efficiency=0.95,
        action_min=-1.0, action_max=1.0, response_time="fast", reversible=True,
    )


@pytest.fixture
def sample_compat_report(sample_descriptor):
    return CompatibilityReport(
        target_asset=sample_descriptor,
        verdict=TransferVerdict.FEW_SHOT_REQUIRED,
        overall_score=0.45,
        dimension_scores={"observation": 0.7, "action_space": 0.8,
                          "dynamics": 0.3, "constraints": 0.5, "timescale": 1.0},
        nearest_train_asset="battery_10kwh",
    )


def test_onboarding_returns_zero_shot_kpis_when_diagnosis_skips_retraining(
    monkeypatch, sample_descriptor, sample_compat_report,
):
    from src.pipeline import flows, telemetry

    kpis = {"cost_total": 1.2}
    diagnosis = DiagnosisResult(primary_cause=FailureCause.ACTION_SPACE_MISMATCH, retrain_budget=0)
    tracker = Mock(wandb_run_id=None)
    tracker.run_stage.side_effect = [
        sample_descriptor, sample_compat_report, {"kpis": kpis}, {"decision": "FAIL"}, diagnosis,
    ]
    monkeypatch.setattr(flows, "wandb", None)
    monkeypatch.setattr(telemetry, "PipelineExecutionTracker", Mock(return_value=tracker))

    result = flows.onboard_new_asset.fn("asset.yaml", "generalist.zip", "test", {}, [])

    assert result["status"] == "requires_adapter_or_manual_review"
    assert result["kpis"] == kpis
    assert result["diagnosis"] is diagnosis
    tracker.publish_prefect_artifacts.assert_called_once_with(final_status="COMPLETED")


def test_diagnosis_detects_action_mismatch(sample_descriptor, sample_compat_report):
    diagnoser = TransferFailureDiagnoser()
    # Actions mostly out of bounds
    actions = np.random.uniform(2.0, 5.0, size=(100, 1))
    states = np.random.randn(100, 10)
    kpis = {"cost_total": 1.5, "discomfort_cold": 0.0, "discomfort_hot": 0.0, "unserved_energy": 0.0}

    result = diagnoser.diagnose(sample_compat_report, kpis, actions, states, sample_descriptor)
    assert FailureCause.ACTION_SPACE_MISMATCH in [result.primary_cause] + result.secondary_causes
    assert len(result.recommended_fixes) > 0


def test_diagnosis_detects_constraint_violation(sample_descriptor, sample_compat_report):
    diagnoser = TransferFailureDiagnoser()
    actions = np.random.uniform(-0.5, 0.5, size=(100, 1))
    states = np.random.randn(100, 10)
    kpis = {"cost_total": 0.9, "discomfort_cold": 0.5, "discomfort_hot": 0.3, "unserved_energy": 0.1}

    result = diagnoser.diagnose(sample_compat_report, kpis, actions, states, sample_descriptor)
    assert FailureCause.CONSTRAINT_VIOLATION in [result.primary_cause] + result.secondary_causes


def test_action_adapter_rescales():
    adapter = ActionAdapter(source_min=-1.0, source_max=1.0,
                            target_min=0.0, target_max=10.0)
    action = np.array([0.0])
    adapted = adapter.adapt(action)
    assert adapted == pytest.approx(np.array([5.0]), abs=0.01)

    action = np.array([-1.0])
    adapted = adapter.adapt(action)
    assert adapted == pytest.approx(np.array([0.0]), abs=0.01)


def test_action_adapter_from_descriptors():
    source = AssetDescriptor(asset_id="a", family="x", capacity=1, power_limit=1,
                             action_min=-1.0, action_max=1.0)
    target = AssetDescriptor(asset_id="b", family="y", capacity=1, power_limit=1,
                             action_min=0.0, action_max=5.0)
    adapter = ActionAdapter.from_descriptors(source, target)
    assert adapter.adapt(np.array([1.0])) == pytest.approx(np.array([5.0]), abs=0.01)


def test_observation_adapter_pads():
    adapter = ObservationAdapter(source_dim=5, target_dim=10, fill_value=0.0)
    obs = np.ones(5)
    adapted = adapter.adapt(obs)
    assert len(adapted) == 10
    assert adapted[5] == 0.0


def test_observation_adapter_truncates():
    adapter = ObservationAdapter(source_dim=10, target_dim=5)
    obs = np.arange(10, dtype=np.float32)
    adapted = adapter.adapt(obs)
    assert len(adapted) == 5


def test_constraint_mask_clips(sample_descriptor):
    mask = ConstraintMask(sample_descriptor)
    action = np.array([2.0])
    clipped = mask.apply(action, {"soc": 0.5})
    assert clipped[0] <= sample_descriptor.action_max


def test_diagnosis_generates_asset_optimization_plan(sample_descriptor, sample_compat_report):
    """Verify that diagnosis outputs an AssetOptimizationPlan with recommended parameter adjustments."""
    diagnoser = TransferFailureDiagnoser()
    actions = np.random.uniform(-0.5, 0.5, size=(100, 1))
    states = np.random.randn(100, 10)
    # High cost and discomfort
    kpis = {"cost_total": 1.25, "daily_peak_average": 1.10, "discomfort_cold": 0.4, "discomfort_hot": 0.0, "unserved_energy": 0.0}

    result = diagnoser.diagnose(sample_compat_report, kpis, actions, states, sample_descriptor)
    assert result.asset_optimization_plan is not None
    plan = result.asset_optimization_plan
    assert plan.target_asset_id == sample_descriptor.asset_id
    assert len(plan.verification_steps) > 0
    # Serialization
    res_dict = result.to_dict()
    assert "asset_optimization_plan" in res_dict


def test_asset_optimization_recommends_power_for_ev_deadline(sample_compat_report):
    """Test critical feedback: when EV charger fails deadline, advisor computes mathematically required power."""
    ev_desc = AssetDescriptor(
        asset_id="undersized_ev_charger",
        family="electric_vehicle_storage",
        capacity=60.0,
        power_limit=3.3,  # 3.3 kW cannot deliver 50 kWh in 4 hours
        efficiency=0.90,
        service_requirement=0.85,
        deadline=4.0,
        action_min=0.0,
        action_max=1.0,
        response_time="fast",
        reversible=False,
    )
    diagnoser = TransferFailureDiagnoser()
    actions = np.ones((50, 1))  # Fully saturated actions
    states = np.zeros((50, 5))
    kpis = {"cost_total": 0.95, "unserved_energy": 18.5, "discomfort_cold": 0.0, "discomfort_hot": 0.0}

    result = diagnoser.diagnose(sample_compat_report, kpis, actions, states, ev_desc)
    assert FailureCause.SERVICE_DEADLINE_UNREACHABLE in [result.primary_cause] + result.secondary_causes

    plan = result.asset_optimization_plan
    assert plan is not None
    # Check that power_limit was recommended to increase
    power_recs = [r for r in plan.recommendations if r.parameter_name == "power_limit"]
    assert len(power_recs) > 0
    assert power_recs[0].recommended_value > ev_desc.power_limit
    # Verify updated descriptor was built
    assert plan.optimized_descriptor is not None
    assert plan.optimized_descriptor.power_limit >= power_recs[0].recommended_value


def test_asset_optimization_recommends_capacity_for_storage_duration(sample_compat_report):
    """Test critical feedback: when battery duration is too short for peak arbitrage, advisor computes optimal capacity."""
    short_battery = AssetDescriptor(
        asset_id="short_duration_bat",
        family="electrical_storage",
        capacity=2.0,   # 2 kWh with 5 kW power = 0.4 hour duration
        power_limit=5.0,
        efficiency=0.95,
        action_min=-1.0,
        action_max=1.0,
    )
    diagnoser = TransferFailureDiagnoser()
    actions = np.zeros((100, 1))
    states = np.zeros((100, 5))
    kpis = {"cost_total": 1.18, "daily_peak_average": 1.08, "discomfort_cold": 0.0, "discomfort_hot": 0.0, "unserved_energy": 0.0}

    result = diagnoser.diagnose(sample_compat_report, kpis, actions, states, short_battery)
    plan = result.asset_optimization_plan
    assert plan is not None
    cap_recs = [r for r in plan.recommendations if r.parameter_name == "capacity"]
    assert len(cap_recs) > 0
    assert cap_recs[0].recommended_value > short_battery.capacity
    assert plan.optimized_descriptor.capacity == cap_recs[0].recommended_value


def test_closed_loop_asset_optimization_resolves_bottleneck(sample_compat_report):
    """Verify that replacing the bottlenecked descriptor with the optimized descriptor resolves physical infeasibility."""
    ev_desc = AssetDescriptor(
        asset_id="undersized_ev", family="electric_vehicle_storage",
        capacity=60.0, power_limit=3.0, efficiency=0.90, deadline=4.0, service_requirement=0.85
    )
    diagnoser = TransferFailureDiagnoser()
    res1 = diagnoser.diagnose(sample_compat_report, {"unserved_energy": 25.0}, np.ones((50, 1)), np.zeros((50, 5)), ev_desc)
    assert res1.asset_optimization_plan.is_physically_feasible is False
    opt_desc = res1.asset_optimization_plan.optimized_descriptor
    assert opt_desc is not None

    # Re-diagnosing with optimized parameters and eliminated deficit
    res2 = diagnoser.diagnose(sample_compat_report, {"unserved_energy": 0.0, "cost_total": 0.90}, np.zeros((50, 1)), np.zeros((50, 5)), opt_desc)
    assert res2.asset_optimization_plan.is_physically_feasible is True

