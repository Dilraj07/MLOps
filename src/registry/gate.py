"""
MLOps Model Registry & Safety Promotion Gate.
Uses W&B Model Registry for versioning and artifact management,
with JSON fallback for offline/CI environments.
"""
import json
import os
import time
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()

try:
    import wandb
except ImportError:
    wandb = None


class PromotionGate:
    """
    Automated gate that inspects candidate model KPIs against production
    safety thresholds before promoting them via W&B Model Registry.
    Falls back to local JSON registry when W&B is unavailable.
    """

    def __init__(
        self,
        max_cost_ratio: float = 1.05,
        max_peak_ratio: float = 1.05,
        max_discomfort: float = 0.0,
        max_unserved_energy: float = 0.0,
        wandb_project: str = "energy-rl-controller",
        registry_name: str = "energy-controller",
        registry_file: str = "models/registry_state.json",
    ):
        self.max_cost_ratio = max_cost_ratio
        self.max_peak_ratio = max_peak_ratio
        self.max_discomfort = max_discomfort
        self.max_unserved_energy = max_unserved_energy
        self.wandb_project = wandb_project
        self.registry_name = registry_name
        self.registry_file = registry_file
        os.makedirs(os.path.dirname(self.registry_file), exist_ok=True)
        self._init_registry()

    def _init_registry(self):
        if not os.path.exists(self.registry_file):
            state = {"production": None, "history": []}
            with open(self.registry_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)

    def evaluate_candidate(self, candidate_id: str, kpis: Dict[str, float]) -> Dict[str, Any]:
        """Audit candidate against strict safety and operational constraints."""
        violations = []
        cost = kpis.get("cost_total", kpis.get("cost", 1.0))
        peak = kpis.get("daily_peak_average", kpis.get("daily_peak", 1.0))
        cold_disc = kpis.get("discomfort_cold", 0.0)
        hot_disc = kpis.get("discomfort_hot", 0.0)
        unserved = kpis.get("unserved_energy", 0.0)

        if cost > self.max_cost_ratio:
            violations.append(f"Cost ratio {cost:.3f} exceeds threshold {self.max_cost_ratio:.3f}")
        if peak > self.max_peak_ratio:
            violations.append(f"Daily peak ratio {peak:.3f} exceeds threshold {self.max_peak_ratio:.3f}")
        if (cold_disc + hot_disc) > self.max_discomfort:
            violations.append(f"Thermal discomfort {cold_disc + hot_disc:.3f} exceeds threshold {self.max_discomfort:.3f}")
        if unserved > self.max_unserved_energy:
            violations.append(f"Unserved energy {unserved:.3f} exceeds threshold {self.max_unserved_energy:.3f}")

        decision = "PASS" if len(violations) == 0 else "FAIL"
        return {
            "candidate_id": candidate_id,
            "decision": decision,
            "violations": violations,
            "kpis_evaluated": kpis,
            "timestamp": time.time(),
        }

    def promote_candidate(self, candidate_id: str, kpis: Dict[str, float],
                          model_path: str = None, metadata: dict = None) -> Dict[str, Any]:
        """Evaluate candidate and promote to registry if gate passes."""
        audit = self.evaluate_candidate(candidate_id, kpis)
        if audit["decision"] == "PASS":
            # Update local JSON registry
            with open(self.registry_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            prev_prod = state.get("production")
            new_prod_entry = {
                "model_id": candidate_id,
                "kpis": kpis,
                "promoted_at": time.time(),
                "previous_production": prev_prod["model_id"] if prev_prod else None,
            }
            state["production"] = new_prod_entry
            state["history"].append(new_prod_entry)
            with open(self.registry_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)

            # Promote to W&B Model Registry if available
            if wandb is not None and model_path and os.path.exists(model_path):
                try:
                    entity = os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e")
                    run = wandb.init(
                        entity=entity,
                        project=self.wandb_project,
                        job_type="model-promotion",
                        reinit=True,
                    )
                    artifact = wandb.Artifact(
                        name=self.registry_name,
                        type="model",
                        metadata={
                            "candidate_id": candidate_id,
                            "kpis": kpis,
                            "promoted_at": time.time(),
                            **(metadata or {}),
                        },
                    )
                    artifact.add_file(model_path)
                    run.log_artifact(artifact)
                    run.link_artifact(
                        artifact,
                        target_path=f"{self.wandb_project}/model-registry/{self.registry_name}",
                    )
                    wandb.finish()
                    audit["wandb_registry"] = f"wandb://{self.registry_name}"
                except Exception as e:
                    audit["wandb_warning"] = f"W&B promotion failed: {e}"

            audit["promoted"] = True
            audit["current_production"] = candidate_id
        else:
            audit["promoted"] = False
        return audit

    def rollback(self) -> Dict[str, Any]:
        """Rollback production model to the immediately preceding version."""
        with open(self.registry_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        curr_prod = state.get("production")
        if not curr_prod or not curr_prod.get("previous_production"):
            return {"status": "ROLLBACK_FAILED", "reason": "No previous production model in history."}
        prev_id = curr_prod["previous_production"]
        prev_entry = next((item for item in state["history"] if item["model_id"] == prev_id), None)
        if not prev_entry:
            return {"status": "ROLLBACK_FAILED", "reason": f"Previous model {prev_id} not found."}
        state["production"] = prev_entry
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        return {
            "status": "ROLLBACK_SUCCESSFUL",
            "active_production": prev_id,
            "rolled_back_from": curr_prod["model_id"],
        }

    def get_production_model(self) -> Optional[Dict[str, Any]]:
        with open(self.registry_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        return state.get("production")
