"""
Explanation faithfulness verification.
Checks that generated explanations actually match the policy's behavior.
Addresses Risk R4: unfaithful/misleading explanations.
"""
import numpy as np
from typing import Dict, List, Tuple


class FaithfulnessChecker:
    """
    Verify that explanations are faithful to actual policy behavior.
    
    Method: If explanation says 'price is the top factor', then perturbing
    price should change the action more than perturbing other features.
    """

    def __init__(self, predict_fn, feature_names: List[str], epsilon: float = 0.1):
        self.predict_fn = predict_fn
        self.feature_names = feature_names
        self.epsilon = epsilon

    def check_faithfulness(self, observation: np.ndarray,
                            claimed_top_features: List[str],
                            n_perturbations: int = 10) -> Dict:
        """
        Check if claimed top features actually have the most impact.
        
        Returns:
            dict with faithfulness_score (0-1), details per feature,
            and whether the explanation is faithful.
        """
        base_action = self.predict_fn(observation.reshape(1, -1)).flatten()

        sensitivities = {}
        for i, name in enumerate(self.feature_names):
            if i >= len(observation):
                break
            deltas = []
            for _ in range(n_perturbations):
                perturbed = observation.copy()
                perturbed[i] += np.random.uniform(-self.epsilon, self.epsilon)
                new_action = self.predict_fn(perturbed.reshape(1, -1)).flatten()
                deltas.append(np.mean(np.abs(new_action - base_action)))
            sensitivities[name] = float(np.mean(deltas))

        # Rank by actual sensitivity
        ranked = sorted(sensitivities.items(), key=lambda x: x[1], reverse=True)
        actual_top_k = [name for name, _ in ranked[:len(claimed_top_features)]]

        # Compute faithfulness: fraction of claimed features that are actually top
        matches = sum(1 for f in claimed_top_features if f in actual_top_k)
        faithfulness_score = matches / max(len(claimed_top_features), 1)

        return {
            "faithfulness_score": faithfulness_score,
            "is_faithful": faithfulness_score >= 0.5,
            "claimed_top": claimed_top_features,
            "actual_top": actual_top_k,
            "all_sensitivities": sensitivities,
        }

    def batch_faithfulness_audit(self, observations: np.ndarray,
                                  explanations: List[Dict],
                                  top_k: int = 3) -> Dict:
        """Run faithfulness check on a batch of (observation, explanation) pairs."""
        scores = []
        failures = []

        for i, (obs, expl) in enumerate(zip(observations, explanations)):
            claimed_features = expl.get("top_features", [])[:top_k]
            if not claimed_features:
                continue
            result = self.check_faithfulness(obs, claimed_features)
            scores.append(result["faithfulness_score"])
            if not result["is_faithful"]:
                failures.append({
                    "index": i,
                    "claimed": claimed_features,
                    "actual": result["actual_top"],
                    "score": result["faithfulness_score"],
                })

        return {
            "mean_faithfulness": float(np.mean(scores)) if scores else 0.0,
            "n_checked": len(scores),
            "n_faithful": sum(1 for s in scores if s >= 0.5),
            "n_unfaithful": sum(1 for s in scores if s < 0.5),
            "failure_rate": sum(1 for s in scores if s < 0.5) / max(len(scores), 1),
            "failures": failures[:10],  # Cap at 10 for readability
        }

