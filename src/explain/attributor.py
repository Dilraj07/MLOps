"""
SHAP/gradient-based feature attribution for RL policy decisions.
"""
from typing import Dict, List, Optional

import numpy as np

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


class PolicyAttributor:
    """
    Compute feature attributions for RL policy decisions using SHAP.
    Explains WHICH input features most influenced the chosen action.
    """

    def __init__(self, predict_fn, feature_names: List[str],
                 background_data: Optional[np.ndarray] = None):
        """
        Args:
            predict_fn: function(obs_batch) -> actions_batch
            feature_names: names for each observation dimension
            background_data: reference observations for SHAP (100-200 samples)
        """
        self.predict_fn = predict_fn
        self.feature_names = feature_names
        self.background_data = background_data
        self._explainer = None

    def _init_explainer(self, background: np.ndarray):
        if not HAS_SHAP:
            raise ImportError("shap is required: pip install shap")
        self._explainer = shap.KernelExplainer(self.predict_fn, background)

    def attribute(self, observation: np.ndarray, n_samples: int = 100) -> Dict[str, float]:
        """
        Compute SHAP values for a single observation.
        Returns dict mapping feature_name -> attribution_value.
        """
        if self._explainer is None:
            if self.background_data is None:
                raise ValueError("Must provide background_data to initialize SHAP explainer")
            self._init_explainer(self.background_data)

        obs_2d = observation.reshape(1, -1)
        shap_values = self._explainer.shap_values(obs_2d, nsamples=n_samples)

        # Handle multi-output (SAC has continuous actions)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        attributions = {}
        values = shap_values.flatten()
        for i, name in enumerate(self.feature_names):
            if i < len(values):
                attributions[name] = float(values[i])

        return attributions

    def top_factors(self, observation: np.ndarray, k: int = 3,
                     n_samples: int = 100) -> List[Dict[str, float]]:
        """Return top-k most influential features for this decision."""
        attrs = self.attribute(observation, n_samples=n_samples)
        sorted_attrs = sorted(attrs.items(), key=lambda x: abs(x[1]), reverse=True)
        return [{"feature": name, "attribution": val} for name, val in sorted_attrs[:k]]


class SimpleGradientAttributor:
    """
    Lightweight attribution using finite differences.
    Faster than SHAP but less accurate — good for real-time explanations.
    """

    def __init__(self, predict_fn, feature_names: List[str], epsilon: float = 0.01):
        self.predict_fn = predict_fn
        self.feature_names = feature_names
        self.epsilon = epsilon

    def attribute(self, observation: np.ndarray) -> Dict[str, float]:
        """Compute gradient-based attribution via finite differences."""
        base_action = self.predict_fn(observation.reshape(1, -1)).flatten()
        attributions = {}

        for i, name in enumerate(self.feature_names):
            if i >= len(observation):
                break
            perturbed = observation.copy()
            perturbed[i] += self.epsilon
            perturbed_action = self.predict_fn(perturbed.reshape(1, -1)).flatten()
            grad = float(np.mean(np.abs(perturbed_action - base_action)) / self.epsilon)
            attributions[name] = grad

        return attributions

