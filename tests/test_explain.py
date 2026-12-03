"""Tests for the explainability module."""
import numpy as np
import pytest

from src.explain.attributor import SimpleGradientAttributor
from src.explain.faithfulness import FaithfulnessChecker
from src.explain.shapley import group_shapley_values
from src.explain.templates import ExplanationGenerator


def test_exact_group_shapley_shares_an_interaction():
    observations = np.array([[0.0, 0.0, 20.0], [2.0, 4.0, 20.0]])
    baseline, actions, values = group_shapley_values(
        lambda batch: batch[:, 0] * batch[:, 1] + batch[:, 2],
        observations,
        [(0,), (1,)],
    )
    assert baseline == 24.0
    np.testing.assert_allclose(values, [[-2.0, -2.0], [2.0, 2.0]])
    np.testing.assert_allclose(baseline + values.sum(axis=1), actions)


def test_explanation_generator_battery():
    gen = ExplanationGenerator()
    obs = {
        "electricity_pricing": 0.08,
        "avg_price_24h": 0.15,
        "battery_soc": 0.3,
        "outdoor_dry_bulb_temperature": 30.0,
        "carbon_intensity": 200.0,
    }
    explanation = gen.explain_action(0.5, obs, descriptor_family="electrical_storage")
    assert "Charging" in explanation or "battery" in explanation.lower()
    assert len(explanation) > 20


def test_explanation_generator_hold():
    gen = ExplanationGenerator()
    obs = {"electricity_pricing": 0.15, "avg_price_24h": 0.15}
    explanation = gen.explain_action(0.0, obs, descriptor_family="electrical_storage")
    assert "No action" in explanation or "normal" in explanation.lower()


def test_explanation_generator_ev():
    gen = ExplanationGenerator()
    obs = {"electricity_pricing": 0.10, "avg_price_24h": 0.15, "ev_soc": 0.3}
    explanation = gen.explain_action(0.8, obs, descriptor_family="ev_charger")
    assert "EV" in explanation or "Charging" in explanation


def test_explanation_with_attribution():
    gen = ExplanationGenerator()
    obs = {"electricity_pricing": 0.08, "avg_price_24h": 0.15}
    attrs = {"electricity_pricing": 0.85, "outdoor_temp": 0.10, "battery_soc": 0.05}
    explanation = gen.explain_action(0.5, obs, descriptor_family="electrical_storage",
                                     attribution_scores=attrs)
    assert "factors" in explanation.lower()


def test_gradient_attributor():
    def dummy_predict(obs_batch):
        return obs_batch[:, :1] * 0.5

    feature_names = ["price", "temp", "soc"]
    attributor = SimpleGradientAttributor(dummy_predict, feature_names)
    obs = np.array([0.15, 25.0, 0.5], dtype=np.float32)
    attrs = attributor.attribute(obs)
    assert "price" in attrs
    assert attrs["price"] > 0  # Price directly affects output


def test_faithfulness_checker():
    def dummy_predict(obs_batch):
        # Action depends heavily on first feature (price)
        return obs_batch[:, :1] * 2.0

    feature_names = ["price", "temp", "soc"]
    checker = FaithfulnessChecker(dummy_predict, feature_names)
    obs = np.array([0.15, 25.0, 0.5], dtype=np.float32)

    result = checker.check_faithfulness(obs, claimed_top_features=["price"])
    assert result["is_faithful"]
    assert result["faithfulness_score"] >= 0.5


def test_faithfulness_detects_unfaithful():
    def dummy_predict(obs_batch):
        return obs_batch[:, 2:3] * 2.0  # Depends on soc (index 2)

    feature_names = ["price", "temp", "soc"]
    checker = FaithfulnessChecker(dummy_predict, feature_names)
    obs = np.array([0.15, 25.0, 0.5], dtype=np.float32)

    # Claim price is top factor, but it's actually soc
    result = checker.check_faithfulness(obs, claimed_top_features=["price"])
    # price has no influence, so this should catch it
    assert result["actual_top"][0] == "soc"

