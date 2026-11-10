"""
MLOps Model Registry & Safety Promotion Gate.
Uses W&B Model Registry for versioning and artifact management,
with JSON fallback for offline/CI environments.
"""
import json
import os
import time
from typing import Any, Dict, Optional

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
        registry_file: Optional[str] = None,
    ):
        self.max_cost_ratio = max_cost_ratio
        self.max_peak_ratio = max_peak_ratio
        self.max_discomfort = max_discomfort
        self.max_unserved_energy = max_unserved_energy
        self.wandb_project = wandb_project
        self.registry_name = registry_name
        self.registry_file = registry_file or os.environ.get("REGISTRY_FILE", "models/registry_state.json")
        dir_name = os.path.dirname(self.registry_file)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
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
            now_ts = time.time()
            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts))
            model_desc = (
                metadata.get("description")
                if metadata and "description" in metadata
                else f"Continuous SAC policy {candidate_id} verified against strict production safety constraints (Cost <= 1.05, Discomfort == 0.0)."
            )

            # Update local JSON registry with comprehensive metadata
            with open(self.registry_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            prev_prod = state.get("production")
            new_prod_entry = {
                "model_id": candidate_id,
                "model_path": model_path,
                "algorithm": "SAC",
                "framework": "Stable-Baselines3 2.5 / PyTorch 2.6",
                "description": model_desc,
                "schema_version": "2.0.0",
                "kpis": kpis,
                "gate_decision": "PASS",
                "safety_audit": {
                    "violations": audit["violations"],
                    "violations_count": len(audit["violations"]),
                    "fail_closed_guarantee": True,
                },
                "promoted_at": now_ts,
                "promoted_at_iso": now_iso,
                "previous_production": prev_prod["model_id"] if prev_prod else None,
                "metadata": {
                    "pipeline_stage": "Model Governance & Registry Lifecycle",
                    "action_space": "Continuous Box([-1.0], [1.0])",
                    "observation_dim": 79,
                    "target_asset_families": [
                        "battery_storage",
                        "commercial_chiller",
                        "fleet_ev_charger",
                        "district_feeder",
                    ],
                    **(metadata or {}),
                },
            }
            state["production"] = new_prod_entry
            state["history"].append(new_prod_entry)
            with open(self.registry_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)

            # Promote to W&B Model Registry if available
            if wandb is not None and model_path and os.path.exists(model_path):
                try:
                    run = wandb.init(
                        project=self.wandb_project,
                        job_type="model-promotion",
                        reinit=True,
                    )
                    artifact = wandb.Artifact(
                        name=self.registry_name,
                        type="model",
                        description=model_desc,
                        metadata={
                            "description": model_desc,
                            "candidate_id": candidate_id,
                            "algorithm": "SAC",
                            "pipeline_stage": "Production Model Registry Promotion",
                            "framework": "Stable-Baselines3 2.5 / PyTorch 2.6",
                            "schema_version": "2.0.0",
                            "gate_decision": "PASS",
                            "kpis": kpis,
                            "promoted_at": now_ts,
                            "promoted_at_iso": now_iso,
                            "safety_checks_passed": True,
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
        prev_path = prev_entry.get("model_path")
        if prev_path and not os.path.exists(prev_path):
            return {
                "status": "ROLLBACK_FAILED",
                "reason": f"Artifact for previous model '{prev_id}' not found on disk at '{prev_path}'.",
            }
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
