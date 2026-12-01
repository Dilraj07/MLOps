"""
Reproducibility and Experiment Lineage capture & comparison.

Records the exact code commit, dataset reference/checksum, hyperparameters,
random seeds, framework versions, Python/system environment, hardware details,
and artifact SHA-256 for every training run, and assesses reproducibility honestly.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from typing import Any, Dict, List, Optional

from src.governance.audit import record_audit_event
from src.governance.db import get_connection, run_migrations


def sha256_file(path: Optional[str]) -> str:
    """Compute SHA-256 hex digest of a file on disk, or empty string if absent."""
    if not path or not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_info() -> Dict[str, Any]:
    """Read current Git commit hash and working-tree dirty state."""
    commit = ""
    dirty = False
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True, timeout=3
        ).strip()
        dirty = bool(status)
    except Exception:
        pass
    return {"commit": commit, "dirty": dirty}


def current_framework_versions() -> Dict[str, str]:
    """Capture exact installed versions of key ML/RL libraries."""
    pkgs = ["numpy", "torch", "stable-baselines3", "gymnasium", "citylearn", "scikit-learn", "fastapi", "dvc", "wandb"]
    versions: Dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def current_hardware_info() -> Dict[str, Any]:
    """Capture CPU/OS and CUDA accelerator availability."""
    cuda_available = False
    gpu_name = None
    try:
        import torch
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
    }


def assess_reproducibility(
    *,
    git_commit: str,
    git_dirty: bool,
    dataset_ref: str,
    dataset_sha256: str,
    seeds: List[int],
    artifact_sha256: str,
    hardware_info: Dict[str, Any],
) -> tuple[str, str]:
    """Honestly classify reproducibility status and explain limitations."""
    notes: List[str] = []
    if not git_commit:
        notes.append("Git commit hash not captured.")
    elif git_dirty:
        notes.append("Working tree had uncommitted changes during capture.")
    if not dataset_ref:
        notes.append("Dataset reference missing.")
    elif not dataset_sha256:
        notes.append("Dataset checksum unavailable (directory/DVC or synthetic env).")
    if not seeds:
        notes.append("Random seeds not recorded.")
    if not artifact_sha256:
        notes.append("Model artifact file missing on disk; SHA-256 unavailable.")
    if hardware_info.get("cuda_available"):
        notes.append("CUDA execution may introduce minor floating-point nondeterminism.")

    if git_commit and not git_dirty and seeds and artifact_sha256 and dataset_sha256:
        return "reproducible", "All code, dataset checksum, seeds, environment, and artifact hashes captured."
    if artifact_sha256 and seeds:
        return "partial", " ".join(notes) if notes else "Partial environment metadata captured."
    return "incomplete", " ".join(notes) if notes else "Critical reproducibility metadata missing."


def capture_training_run(
    *,
    model_id: str,
    experiment_id: str = "",
    dataset_ref: str = "MultiAssetConditionedEnv (configs/descriptors/*.yaml)",
    dataset_version: str = "v3",
    dataset_path_for_hash: Optional[str] = None,
    feature_config: Optional[Dict[str, Any]] = None,
    hyperparameters: Optional[Dict[str, Any]] = None,
    random_seeds: Optional[List[int]] = None,
    script_entrypoint: str = "src/training/train_generalist_runner.py",
    training_logs_ref: str = "",
    metrics: Optional[Dict[str, Any]] = None,
    artifact_path: str = "",
    container_digest: str = "",
    started_by: str = "system",
    actor_role: str = "ml_engineer",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Capture and persist a complete training run lineage record."""
    run_migrations(db_path)
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    git_info = current_git_info()
    fw = current_framework_versions()
    hw = current_hardware_info()
    py_ver = sys.version.split()[0]
    ds_sha = sha256_file(dataset_path_for_hash) if dataset_path_for_hash else ""
    art_sha = sha256_file(artifact_path)
    seeds = random_seeds or []
    status, notes = assess_reproducibility(
        git_commit=git_info["commit"],
        git_dirty=git_info["dirty"],
        dataset_ref=dataset_ref,
        dataset_sha256=ds_sha,
        seeds=seeds,
        artifact_sha256=art_sha,
        hardware_info=hw,
    )
    now = time.time()

    with get_connection(db_path) as conn:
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
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id, model_id, experiment_id, git_info["commit"], int(git_info["dirty"]),
                dataset_ref, dataset_version, ds_sha,
                json.dumps(feature_config or {}, sort_keys=True),
                json.dumps(hyperparameters or {}, sort_keys=True),
                json.dumps(seeds),
                script_entrypoint,
                json.dumps(fw, sort_keys=True),
                py_ver,
                json.dumps({"platform": platform.system(), "release": platform.release()}, sort_keys=True),
                container_digest,
                json.dumps(hw, sort_keys=True),
                training_logs_ref,
                json.dumps(metrics or {}, sort_keys=True),
                artifact_path,
                art_sha,
                status,
                notes,
                started_by,
                now,
            ),
        )

    record_audit_event(
        category="lineage",
        action="training_run_captured",
        actor=started_by,
        actor_role=actor_role,
        resource_type="training_run",
        resource_id=run_id,
        model_id=model_id,
        resulting_state=status,
        details={"artifact_sha256": art_sha[:16] if art_sha else "", "git_commit": git_info["commit"][:12]},
        db_path=db_path,
    )
    return {
        "run_id": run_id,
        "model_id": model_id,
        "reproducibility_status": status,
        "reproducibility_notes": notes,
        "artifact_sha256": art_sha,
        "git_commit": git_info["commit"],
    }


def get_model_lineage(model_id: str, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Return all training runs and reproduction config for a model."""
    run_migrations(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM training_runs WHERE model_id = ? ORDER BY created_at DESC",
            (model_id,),
        ).fetchall()
    runs: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        for jkey, outkey in [
            ("feature_config_json", "feature_config"),
            ("hyperparameters_json", "hyperparameters"),
            ("random_seeds_json", "random_seeds"),
            ("framework_versions_json", "framework_versions"),
            ("system_env_json", "system_env"),
            ("hardware_info_json", "hardware_info"),
            ("metrics_json", "metrics"),
        ]:
            try:
                d[outkey] = json.loads(d.pop(jkey, "{}"))
            except json.JSONDecodeError:
                d[outkey] = {}
        runs.append(d)

    repro_config = None
    if runs:
        latest = runs[0]
        repro_config = {
            "model_id": model_id,
            "run_id": latest["run_id"],
            "git_commit": latest["git_commit"],
            "script_entrypoint": latest["script_entrypoint"],
            "dataset_ref": latest["dataset_ref"],
            "dataset_version": latest["dataset_version"],
            "dataset_sha256": latest["dataset_sha256"],
            "hyperparameters": latest["hyperparameters"],
            "random_seeds": latest["random_seeds"],
            "python_version": latest["python_version"],
            "framework_versions": latest["framework_versions"],
            "reproducibility_status": latest["reproducibility_status"],
            "reproducibility_notes": latest["reproducibility_notes"],
        }
    return {"model_id": model_id, "runs": runs, "reproduction_config": repro_config}


def compare_models_lineage(model_a: str, model_b: str, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Compare two model versions across hyperparameters, datasets, code, and metrics."""
    lin_a = get_model_lineage(model_a, db_path)
    lin_b = get_model_lineage(model_b, db_path)
    run_a = lin_a["runs"][0] if lin_a["runs"] else {}
    run_b = lin_b["runs"][0] if lin_b["runs"] else {}

    diffs: Dict[str, Any] = {}
    for field in ["git_commit", "dataset_ref", "dataset_version", "python_version", "random_seeds", "reproducibility_status"]:
        va = run_a.get(field)
        vb = run_b.get(field)
        if va != vb:
            diffs[field] = {"a": va, "b": vb}

    hp_a = run_a.get("hyperparameters", {})
    hp_b = run_b.get("hyperparameters", {})
    hp_diffs = {}
    for k in sorted(set(hp_a.keys()) | set(hp_b.keys())):
        if hp_a.get(k) != hp_b.get(k):
            hp_diffs[k] = {"a": hp_a.get(k), "b": hp_b.get(k)}

    met_a = run_a.get("metrics", {})
    met_b = run_b.get("metrics", {})
    met_diffs = {}
    for k in sorted(set(met_a.keys()) | set(met_b.keys())):
        if isinstance(met_a.get(k), (int, float)) or isinstance(met_b.get(k), (int, float)):
            met_diffs[k] = {"a": met_a.get(k), "b": met_b.get(k)}

    return {
        "model_a": model_a,
        "model_b": model_b,
        "run_a": run_a,
        "run_b": run_b,
        "field_diffs": diffs,
        "hyperparameter_diffs": hp_diffs,
        "metric_comparison": met_diffs,
    }
