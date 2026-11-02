"""Tests for transfer learning diagnosis and adapters."""
import numpy as np
import pytest

from src.assets.schema import AssetDescriptor
from src.compatibility.checker import CompatibilityChecker, CompatibilityReport, TransferVerdict
from src.transfer.diagnosis import TransferFailureDiagnoser, FailureCause
from src.transfer.adapter import ActionAdapter, ObservationAdapter, ConstraintMask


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

