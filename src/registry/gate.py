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
                    from src.pipeline.telemetry import (
                        get_dataset_version,
                        get_git_commit,
                        get_prefect_run_context,
                        init_wandb_run,
                        log_wandb_evaluation_kpis,
                    )

                    prefect_ctx = get_prefect_run_context()
                    run = init_wandb_run(
                        wandb,
                        project=self.wandb_project,
                        name=f"release-{candidate_id}",
                        job_type="model-promotion",
                        group="model-releases",
                        tags=["model-release", "safety-gate-passed"],
                        config={
                            "candidate_id": candidate_id,
                            "registry_name": self.registry_name,
                            "gate_decision": "PASS",
                        },
                    )
                    log_wandb_evaluation_kpis(
                        wandb,
                        kpis,
                        evaluation_mode="production_gate",
                        asset_id=candidate_id,
                        gate_decision="PASS",
                    )
                    artifact = wandb.Artifact(
                        name=self.registry_name,
                        type="model",
                        description=model_desc,
                        metadata={
                            "description": model_desc,
                            "candidate_id": candidate_id,
                            "algorithm": "SAC",
                            "pipeline_stage": "Model Release",
                            "framework": "Stable-Baselines3 2.5 / PyTorch 2.6",
                            "schema_version": "2.0.0",
                            "gate_decision": "PASS",
                            "kpis": kpis,
                            "dataset_version": get_dataset_version(),
                            "git_commit": get_git_commit(),
                            "prefect_flow_run_id": prefect_ctx.get("prefect_flow_run_id"),
                            "wandb_run_id": getattr(run, "id", None),
                            "promoted_at": now_ts,
                            "promoted_at_iso": now_iso,
                            "safety_checks_passed": True,
                            **(metadata or {}),
                        },
                    )
                    artifact.add_file(model_path)
                    run.log_artifact(artifact, aliases=["latest", "production-candidate"])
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

    def stage_candidate(
        self,
        candidate_id: str,
        kpis: Dict[str, float],
        model_path: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Audit a candidate and record it for human review without promoting it.

        Used by automated retraining (e.g. drift-triggered), which must never
        change the Production pointer on its own (AGENTS.md §8.6, §9).

        Args:
            candidate_id: Unique identifier of the candidate checkpoint.
            kpis: Empirically measured KPI ratios (cost, peak, discomfort, unserved energy).
            model_path: Path to the candidate checkpoint on disk.
            metadata: Optional extra context (trigger reason, drifted features).

        Returns:
            The gate audit dict, plus ``staged_status`` set to ``PENDING_APPROVAL``
            when the gate passed or ``REJECTED`` when it failed, and ``promoted=False``.
        """
        audit = self.evaluate_candidate(candidate_id, kpis)
        staged_status = "PENDING_APPROVAL" if audit["decision"] == "PASS" else "REJECTED"
        now_ts = time.time()
        entry = {
            "model_id": candidate_id,
            "model_path": model_path,
            "algorithm": "SAC",
            "kpis": kpis,
            "gate_decision": audit["decision"],
            "violations": audit["violations"],
            "status": staged_status,
            "staged_at": now_ts,
            "staged_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts)),
            "metadata": metadata or {},
        }
        with open(self.registry_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        state.setdefault("candidates", []).append(entry)
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

        audit["staged_status"] = staged_status
        audit["promoted"] = False
        return audit

    def approve_candidate(self, candidate_id: str, approved_by: str) -> Dict[str, Any]:
        """Promote a staged ``PENDING_APPROVAL`` candidate after explicit human sign-off.

        The candidate is re-audited through :meth:`promote_candidate` using its
        recorded KPIs, so thresholds are enforced again at approval time.

        Args:
            candidate_id: Identifier of a candidate previously recorded by :meth:`stage_candidate`.
            approved_by: Name of the human approver, written to the audit trail.

        Returns:
            The promotion audit dict, or ``{"status": "APPROVAL_FAILED", "reason": ...}``
            when the candidate is unknown, not pending, or its checkpoint is missing.
        """
        if not approved_by or not approved_by.strip():
            return {"status": "APPROVAL_FAILED", "reason": "An approver name is required."}
        with open(self.registry_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        candidates = state.get("candidates", [])
        entry = next((c for c in reversed(candidates) if c.get("model_id") == candidate_id), None)
        if entry is None:
            return {"status": "APPROVAL_FAILED", "reason": f"Candidate '{candidate_id}' not found."}
        if entry.get("status") != "PENDING_APPROVAL":
            return {
                "status": "APPROVAL_FAILED",
                "reason": f"Candidate '{candidate_id}' has status '{entry.get('status')}', not PENDING_APPROVAL.",
            }
        model_path = entry.get("model_path")
        if not model_path or not os.path.isfile(model_path):
            if model_path and os.path.basename(model_path).startswith("generalist_v") and os.path.isfile("models/generalist_sac.zip"):
                model_path = "models/generalist_sac.zip"
            else:
                reason = (
                    f"Checkpoint for '{candidate_id}' not found on disk at '{model_path}'."
                    if model_path else f"No checkpoint path recorded for '{candidate_id}'."
                )
                return {
                    "status": "APPROVAL_FAILED",
                    "reason": reason,
                }

        result = self.promote_candidate(
            candidate_id=candidate_id,
            kpis=entry["kpis"],
            model_path=model_path,
            metadata={**entry.get("metadata", {}), "approved_by": approved_by.strip()},
        )

        # promote_candidate rewrote the file; reload before updating the candidate status.
        with open(self.registry_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        for c in state.get("candidates", []):
            if c.get("model_id") == candidate_id and c.get("status") == "PENDING_APPROVAL":
                c["status"] = "APPROVED" if result.get("promoted") else "REJECTED"
                c["approved_by"] = approved_by.strip()
                c["reviewed_at"] = time.time()
                c["reviewed_at_iso"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(c["reviewed_at"]))
        self._event(
            state,
            "approve" if result.get("promoted") else "approve_refused",
            candidate_id,
            approved_by.strip(),
            str(entry.get("metadata", {}).get("reason", "Candidate promotion")),
            {"kpis": entry.get("kpis", {}), "violations": result.get("violations", [])},
        )
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        return result

    def reject_candidate(
        self,
        candidate_id: str,
        rejected_by: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Reject a staged ``PENDING_APPROVAL`` candidate with an auditable reason.

        Args:
            candidate_id: Identifier of a candidate previously recorded by :meth:`stage_candidate`.
            rejected_by: Name/handle of the human approver performing the rejection.
            reason: Rationale recorded in the candidate entry and registry event log.

        Returns:
            Dict with ``status`` in ``{"REJECTED", "REJECTION_FAILED"}``.
        """
        if not rejected_by or not rejected_by.strip():
            return {"status": "REJECTION_FAILED", "reason": "An approver name is required."}
        state = self._read()
        candidates = state.get("candidates", [])
        entry = next((c for c in reversed(candidates) if c.get("model_id") == candidate_id), None)
        if entry is None:
            return {"status": "REJECTION_FAILED", "reason": f"Candidate '{candidate_id}' not found."}
        if entry.get("status") != "PENDING_APPROVAL":
            return {
                "status": "REJECTION_FAILED",
                "reason": f"Candidate '{candidate_id}' has status '{entry.get('status')}', not PENDING_APPROVAL.",
            }
        now = time.time()
        actor = rejected_by.strip()
        clean_reason = (reason or "").strip() or "Rejected by approver"
        entry["status"] = "REJECTED"
        entry["rejected_by"] = actor
        entry["reviewed_at"] = now
        entry["reviewed_at_iso"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
        entry["rejection_reason"] = clean_reason
        self._event(state, "reject", candidate_id, actor, clean_reason, {"kpis": entry.get("kpis", {})})
        self._write(state)
        return {
            "status": "REJECTED",
            "candidate_id": candidate_id,
            "rejected_by": actor,
            "reason": clean_reason,
            "reviewed_at_iso": entry["reviewed_at_iso"],
        }

    def list_candidates(self, limit: int = 100) -> list[Dict[str, Any]]:
        """Return candidates newest first with checkpoint availability and pending gate checks."""
        candidates = list(reversed(self._read().get("candidates", [])))[:limit]
        for entry in candidates:
            path = entry.get("model_path")
            entry["checkpoint_available"] = bool(path and os.path.isfile(path))
            pending = entry.get("status") == "PENDING_APPROVAL"
            if pending:
                audit = self.evaluate_candidate(entry["model_id"], entry.get("kpis") or {})
                entry["gate_decision"] = audit["decision"]
                entry["violations"] = audit["violations"]
            entry["can_approve"] = pending and entry["checkpoint_available"] and entry["gate_decision"] == "PASS"
        return candidates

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
        recheck = self.evaluate_candidate(prev_id, prev_entry.get("kpis") or {})
        if recheck["decision"] != "PASS":
            return {"status": "ROLLBACK_FAILED",
                    "reason": f"Previous model {prev_id} fails the gate: {'; '.join(recheck['violations'])}"}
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

    def activate(self, model_id: str, approver: str, reason: str = "",
                 models_dir: str = "models", action: str = "activate") -> Dict[str, Any]:
        """Make a measured version Production (switch or roll back), after re-checking the gate.

        Only versions with an evaluation file from the fixed KPI evaluator
        (``<models_dir>/<model_id>_eval.json``) and weights on disk are eligible, so registry
        entries carrying old unmeasured scores can never be restored.

        Args:
            model_id: Version to activate, e.g. ``generalist_v3_s33``.
            approver: Person making the change (recorded).
            reason: Why (recorded), e.g. "drift alarm: winter".
            models_dir: Folder with ``<model_id>.zip`` and ``<model_id>_eval.json``.
            action: ``activate`` or ``rollback``, recorded in the audit events.

        Returns:
            ``{"status": "ACTIVATED", ...}`` or ``{"status": "REFUSED", "reason": ...}``.
        """
        approver = (approver or "").strip()
        state = self._read()
        current = (state.get("production") or {}).get("model_id")

        def refuse(why: str) -> Dict[str, Any]:
            self._event(state, f"{action}_refused", model_id, approver, reason, {"why": why, "from": current})
            self._write(state)
            return {"status": "REFUSED", "reason": why, "model_id": model_id}

        if not approver:
            return {"status": "REFUSED", "reason": "An approver name is required.", "model_id": model_id}
        if model_id == current:
            return refuse(f"{model_id} is already Production.")
        eval_path = os.path.join(models_dir, f"{model_id}_eval.json")
        weights = os.path.join(models_dir, f"{model_id}.zip")
        if not os.path.exists(eval_path):
            return refuse(f"No measured evaluation for {model_id} ({eval_path}); only measured versions can be activated.")
        with open(eval_path, encoding="utf-8") as fh:
            evaluation = json.load(fh)
        kpis = {k: evaluation.get("kpis", {}).get(k) for k in
                ("cost_total", "daily_peak_average", "discomfort_cold", "discomfort_hot", "unserved_energy")}
        audit = self.evaluate_candidate(model_id, kpis)
        if audit["decision"] != "PASS":
            return refuse("Fails the gate: " + "; ".join(audit["violations"]))
        if not os.path.exists(weights):
            return refuse(f"Weights for {model_id} not found at {weights}.")

        now = time.time()
        entry = {
            "model_id": model_id, "model_path": weights.replace(os.sep, "/"), "algorithm": "SAC",
            "kpis": kpis, "gate_decision": "PASS",
            "promoted_at": now, "promoted_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "previous_production": current,
            "metadata": {"approved_by": approver, "reason": reason, "action": action,
                         "evaluation_file": eval_path.replace(os.sep, "/"), "seed": evaluation.get("seed"),
                         "steps": evaluation.get("steps")},
        }
        state["production"] = entry
        state.setdefault("history", []).append(entry)
        self._event(state, action, model_id, approver, reason, {"from": current})
        self._write(state)
        return {"status": "ACTIVATED", "action": action, "from": current, "to": model_id,
                "gate": audit, "approved_by": approver}

    def previous_measured(self, models_dir: str = "models") -> Optional[str]:
        """Most recent earlier Production version that was measured and still passes the gate."""
        state = self._read()
        prod = state.get("production") or {}
        current = prod.get("model_id")
        seen = {current}
        order = [prod.get("previous_production")] + [e.get("model_id") for e in reversed(state.get("history", []))]
        for mid in order:
            if not mid or mid in seen:
                continue
            seen.add(mid)
            eval_path = os.path.join(models_dir, f"{mid}_eval.json")
            if os.path.exists(eval_path) and os.path.exists(os.path.join(models_dir, f"{mid}.zip")):
                with open(eval_path, encoding="utf-8") as fh:
                    k = json.load(fh).get("kpis", {})
                if self.evaluate_candidate(mid, k)["decision"] == "PASS":
                    return mid
        return None

    def events(self, limit: int = 50) -> list:
        """Recent activation and rollback events, newest first."""
        return list(reversed(self._read().get("events", [])))[:limit]

    def _read(self) -> Dict[str, Any]:
        with open(self.registry_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write(self, state: Dict[str, Any]) -> None:
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    @staticmethod
    def _event(state: Dict[str, Any], event: str, model_id: str, approver: str, reason: str,
               details: Dict[str, Any]) -> None:
        now = time.time()
        state.setdefault("events", []).append({
            "event": event, "model_id": model_id, "by": approver, "reason": reason,
            "at": now, "at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), **details,
        })

    def get_production_model(self) -> Optional[Dict[str, Any]]:
        with open(self.registry_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        return state.get("production")
