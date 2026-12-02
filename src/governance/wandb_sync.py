"""
Weights & Biases (W&B) Governance Sync integration.

Pulls real experiment runs, hyperparameters, metrics, git commits, and artifact
digests from W&B (``WANDB_ENTITY/WANDB_PROJECT``) into the local Governance DB,
and pushes governance stage/approval metadata back to W&B Artifacts.

Never fabricates W&B records when offline or unconfigured.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional

from src.governance.audit import record_audit_event
from src.governance.db import get_connection, run_migrations


def get_wandb_config() -> Dict[str, Any]:
    """Return current W&B configuration from environment variables."""
    entity = os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e")
    project = os.getenv("WANDB_PROJECT", "energy-rl-controller")
    base_url = os.getenv("WANDB_BASE_URL", "https://api.forge.coreweave.com")
    api_key = os.getenv("WANDB_API_KEY", "")
    return {
        "configured": bool(api_key),
        "entity": entity,
        "project": project,
        "base_url": base_url,
    }


def sync_from_wandb(
    *,
    actor: str = "system",
    actor_role: str = "platform_admin",
    limit: int = 25,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Pull runs from W&B into ``training_runs`` and link them to registered models."""
    cfg = get_wandb_config()
    if not cfg["configured"]:
        return {
            "synced": False,
            "reason": "WANDB_API_KEY is not set in environment.",
            "runs_synced": 0,
        }

    try:
        import wandb
    except ImportError:
        return {"synced": False, "reason": "wandb package is not installed.", "runs_synced": 0}

    run_migrations(db_path)
    api = wandb.Api(overrides={"base_url": cfg["base_url"]} if cfg["base_url"] else None)
    path = f"{cfg['entity']}/{cfg['project']}"
    try:
        runs = list(api.runs(path, per_page=limit))[:limit]
    except Exception as exc:
        return {"synced": False, "reason": f"W&B API error: {exc}", "runs_synced": 0}

    synced_count = 0
    linked_models: List[str] = []
    now = time.time()

    with get_connection(db_path) as conn:
        known_models = [
            str(r["model_id"]) for r in conn.execute("SELECT model_id FROM models").fetchall()
        ]
        for run in runs:
            run_id = f"wandb_{run.id}"
            run_name = str(getattr(run, "name", "") or "")
            matched_model = next(
                (m for m in known_models if m in run_name or run_name in m),
                None,
            )
            if not matched_model:
                continue

            exists = conn.execute(
                "SELECT 1 FROM training_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if exists:
                continue

            config_dict = dict(getattr(run, "config", {}) or {})
            summary_dict = {
                k: v for k, v in dict(getattr(run, "summary", {}) or {}).items()
                if isinstance(v, (int, float, str, bool))
            }
            commit = str(getattr(run, "commit", "") or config_dict.get("git_commit") or "")
            run_url = str(getattr(run, "url", "") or "")
            dataset_ver = str(config_dict.get("dataset_version") or "wandb")
            prefect_flow_id = str(config_dict.get("prefect_flow_run_id") or "")
            notes = f"Synced from W&B run {run.id} ({run_url})"
            if prefect_flow_id:
                notes += f" | Prefect flow_run_id={prefect_flow_id}"

            conn.execute(
                """
                INSERT INTO training_runs (
                    run_id, model_id, experiment_id, git_commit, git_dirty,
                    dataset_ref, dataset_version, dataset_sha256,
                    feature_config_json, hyperparameters_json, random_seeds_json,
                    script_entrypoint, framework_versions_json, python_version,
                    system_env_json, container_digest, hardware_info_json,
                    training_logs_ref, metrics_json, artifact_path, artifact_sha256,
                    reproducibility_status, reproducibility_notes, started_by, created_at
                ) VALUES (?, ?, ?, ?, 0, 'W&B Tracked Run', ?, '', '{}', ?, '[]',
                          'wandb_sync', '{}', '', '{}', '', '{}', ?, ?, '', '',
                          'partial', ?, ?, ?)
                """,
                (
                    run_id,
                    matched_model,
                    str(run.id),
                    commit,
                    dataset_ver,
                    json.dumps(config_dict, sort_keys=True, default=str),
                    run_url,
                    json.dumps(summary_dict, sort_keys=True, default=str),
                    notes,
                    actor,
                    now,
                ),
            )
            synced_count += 1
            linked_models.append(matched_model)

    record_audit_event(
        category="lineage",
        action="wandb_sync",
        actor=actor,
        actor_role=actor_role,
        resource_type="wandb",
        resource_id=path,
        resulting_state=f"synced={synced_count}",
        details={"linked_models": linked_models},
        db_path=db_path,
    )
    return {
        "synced": True,
        "project": path,
        "runs_inspected": len(runs),
        "runs_synced": synced_count,
        "linked_models": linked_models,
    }


def push_stage_to_wandb(
    *,
    model_id: str,
    stage: str,
    actor: str,
    approval_ref: Optional[str] = None,
) -> Dict[str, Any]:
    """Best-effort update of W&B Model Registry artifact metadata/alias on stage transition."""
    cfg = get_wandb_config()
    if not cfg["configured"]:
        return {"pushed": False, "reason": "WANDB_API_KEY not set"}
    try:
        import wandb
        api = wandb.Api(overrides={"base_url": cfg["base_url"]} if cfg["base_url"] else None)
        art_path = f"{cfg['entity']}/{cfg['project']}/energy-controller:latest"
        art = api.artifact(art_path)
        art.metadata = {
            **(art.metadata or {}),
            "governance_model_id": model_id,
            "governance_stage": stage,
            "governance_approved_by": actor,
            "governance_approval_ref": approval_ref or "",
        }
        if stage in {"staging", "production"} and stage not in (art.aliases or []):
            art.aliases.append(stage)
        art.save()
        return {"pushed": True, "artifact": art_path, "stage": stage}
    except Exception as exc:
        return {"pushed": False, "reason": str(exc)}
