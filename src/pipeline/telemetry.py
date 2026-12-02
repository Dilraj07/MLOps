"""
Unified Observability, Naming, and Cross-Platform Telemetry for W&B and Prefect.

Centralizes:
1. Human-readable W&B metric naming and ``define_metric`` dashboard sections.
2. Consistent W&B run initialization, dataset/git lineage, and artifact categorization
   (Model Training, Model Evaluation, Model Release).
3. Prefect runtime context extraction and stage-level execution tracking with
   actionable failure diagnostics and native Prefect summary artifacts.
4. Bidirectional linking between Prefect flow runs and W&B experiment runs.
"""
from __future__ import annotations

import logging
import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None

try:
    import psutil
except ImportError:
    psutil = None


# ── Dataset & Git Lineage Helpers ─────────────────────────────────────────────

def get_git_commit() -> str:
    """Return the short Git commit hash, or ``'unknown'`` if unavailable."""
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def get_dataset_version(dvc_lock_path: str = "dvc.lock") -> str:
    """Return a concise dataset version identifier from ``dvc.lock`` if present."""
    if os.path.exists(dvc_lock_path):
        try:
            with open(dvc_lock_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped.startswith("md5:"):
                        md5_val = stripped.split(":", 1)[1].strip()
                        return f"citylearn-3.0.2 (dvc:{md5_val[:8]})"
        except Exception:
            pass
    return "citylearn-3.0.2"


def collect_system_metrics() -> Dict[str, float]:
    """Collect lightweight CPU, RAM, and optional GPU memory utilization metrics."""
    metrics: Dict[str, float] = {}
    if psutil is not None:
        try:
            metrics["System/CPU Utilization (%)"] = round(float(psutil.cpu_percent(interval=None)), 2)
            proc = psutil.Process(os.getpid())
            metrics["System/Memory Used (MB)"] = round(float(proc.memory_info().rss) / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    if torch is not None and torch.cuda.is_available():
        try:
            mem_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
            metrics["System/GPU Memory Used (MB)"] = round(mem_mb, 2)
        except Exception:
            pass
    return metrics


# ── Prefect Runtime Context ───────────────────────────────────────────────────

def get_prefect_run_context() -> Dict[str, Optional[str]]:
    """Extract real Prefect flow/task run identifiers when executing inside Prefect."""
    ctx: Dict[str, Optional[str]] = {
        "prefect_flow_run_id": None,
        "prefect_flow_name": None,
        "prefect_deployment_id": None,
        "prefect_task_run_id": None,
        "prefect_ui_run_url": None,
    }
    try:
        from prefect import runtime as prefect_runtime

        flow_id = getattr(prefect_runtime.flow_run, "id", None)
        flow_name = getattr(prefect_runtime.flow_run, "name", None)
        dep_id = getattr(prefect_runtime.flow_run, "deployment_id", None)
        task_id = getattr(prefect_runtime.task_run, "id", None)

        ctx["prefect_flow_run_id"] = str(flow_id) if flow_id else None
        ctx["prefect_flow_name"] = str(flow_name) if flow_name else None
        ctx["prefect_deployment_id"] = str(dep_id) if dep_id else None
        ctx["prefect_task_run_id"] = str(task_id) if task_id else None

        prefect_ui = (os.getenv("PREFECT_UI_URL") or "").rstrip("/")
        if prefect_ui and flow_id:
            base = prefect_ui[:-5] if prefect_ui.endswith("/runs") else prefect_ui
            ctx["prefect_ui_run_url"] = f"{base}/runs/flow-run/{flow_id}"
    except Exception:
        pass
    return ctx


# ── W&B Metric Schema & Human-Readable Naming ─────────────────────────────────

def configure_wandb_metrics(wandb_mod: Any) -> None:
    """
    Configure W&B ``define_metric`` sections and X-axes for the active run.

    Organizes the W&B dashboard into clear, non-redundant sections:
    - ``Training/*`` (indexed by ``Training/Step``)
    - ``Safety/*`` (indexed by ``Training/Step``)
    - ``System/*`` (indexed by ``Training/Step``)
    - ``Evaluation/*`` (decision-relevant KPIs with min/max summaries)
    - ``Compatibility/*``
    - ``Drift/*``
    - ``Serving/*``
    - ``Forecast/*``
    """
    if wandb_mod is None or getattr(wandb_mod, "run", None) is None:
        return
    try:
        # Define canonical X-axes
        wandb_mod.define_metric("Training/Step")
        wandb_mod.define_metric("Evaluation/Step")

        # Training curves
        wandb_mod.define_metric("Training/Mean Episode Reward", step_metric="Training/Step", summary="max")
        wandb_mod.define_metric("Training/Mean Episode Length", step_metric="Training/Step", summary="mean")
        wandb_mod.define_metric("Training/Actor Loss", step_metric="Training/Step", summary="min")
        wandb_mod.define_metric("Training/Critic Loss", step_metric="Training/Step", summary="min")
        wandb_mod.define_metric("Training/Entropy Coefficient", step_metric="Training/Step", summary="last")
        wandb_mod.define_metric("Training/Learning Rate", step_metric="Training/Step", summary="last")

        # Safety during training
        wandb_mod.define_metric("Safety/Constraint Violation Rate", step_metric="Training/Step", summary="min")
        wandb_mod.define_metric("Safety/Total Violations", step_metric="Training/Step", summary="last")

        # System resources
        wandb_mod.define_metric("System/CPU Utilization (%)", step_metric="Training/Step", summary="mean")
        wandb_mod.define_metric("System/Memory Used (MB)", step_metric="Training/Step", summary="max")
        wandb_mod.define_metric("System/GPU Memory Used (MB)", step_metric="Training/Step", summary="max")

        # Evaluation KPIs (decision-relevant)
        wandb_mod.define_metric("Evaluation/Electricity Cost Ratio", summary="min")
        wandb_mod.define_metric("Evaluation/Daily Peak Ratio", summary="min")
        wandb_mod.define_metric("Evaluation/Carbon Emissions Ratio", summary="min")
        wandb_mod.define_metric("Evaluation/Thermal Discomfort (deg-h)", summary="min")
        wandb_mod.define_metric("Evaluation/Unserved Energy (kWh)", summary="min")
        wandb_mod.define_metric("Evaluation/Safety Gate Passed", summary="last")

        # Compatibility & Drift & Serving
        wandb_mod.define_metric("Compatibility/Overall Score", summary="last")
        wandb_mod.define_metric("Drift/Temperature PSI", summary="max")
        wandb_mod.define_metric("Drift/KS Test p-Value", summary="min")
        wandb_mod.define_metric("Drift/Drift Detected", summary="last")
        wandb_mod.define_metric("Serving/API Healthy", summary="last")
        wandb_mod.define_metric("Serving/Inference Latency (ms)", summary="mean")
    except Exception as exc:
        logger.debug("wandb.define_metric skipped: %s", exc)


def init_wandb_run(
    wandb_mod: Any,
    *,
    name: str,
    job_type: str,
    tags: Optional[List[str]] = None,
    config: Optional[Dict[str, Any]] = None,
    group: Optional[str] = None,
    project: Optional[str] = None,
    entity: Optional[str] = None,
    resume: Optional[str] = None,
) -> Any:
    """
    Initialize a W&B run with standardized naming, lineage config, Prefect links,
    and clean metric definitions.
    """
    if wandb_mod is None:
        return None

    resolved_entity = entity or os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e")
    resolved_project = project or os.getenv("WANDB_PROJECT", "energy-rl-controller")
    prefect_ctx = get_prefect_run_context()

    merged_config: Dict[str, Any] = {
        "dataset_version": get_dataset_version(),
        "git_commit": get_git_commit(),
        **(config or {}),
    }
    if prefect_ctx["prefect_flow_run_id"]:
        merged_config["prefect_flow_run_id"] = prefect_ctx["prefect_flow_run_id"]
    if prefect_ctx["prefect_flow_name"]:
        merged_config["prefect_flow_name"] = prefect_ctx["prefect_flow_name"]
    if prefect_ctx["prefect_ui_run_url"]:
        merged_config["prefect_ui_run_url"] = prefect_ctx["prefect_ui_run_url"]

    init_kwargs: Dict[str, Any] = {
        "entity": resolved_entity,
        "project": resolved_project,
        "name": name,
        "job_type": job_type,
        "tags": tags or [],
        "config": merged_config,
        "reinit": True,
    }
    if group:
        init_kwargs["group"] = group
    if resume:
        init_kwargs["resume"] = resume

    run = wandb_mod.init(**init_kwargs)
    configure_wandb_metrics(wandb_mod)
    return run


def format_evaluation_kpis(kpis: Dict[str, Any]) -> Dict[str, float]:
    """
    Map raw CityLearn / Energy KPI dictionaries to clean, human-readable
    ``Evaluation/*`` metric names with units.
    """
    mapped: Dict[str, float] = {}
    cost = kpis.get("cost_total", kpis.get("cost"))
    if cost is not None:
        mapped["Evaluation/Electricity Cost Ratio"] = float(cost)

    peak = kpis.get("daily_peak_average", kpis.get("daily_peak"))
    if peak is not None:
        mapped["Evaluation/Daily Peak Ratio"] = float(peak)

    all_time_peak = kpis.get("all_time_peak_average")
    if all_time_peak is not None:
        mapped["Evaluation/All-Time Peak Ratio"] = float(all_time_peak)

    carbon = kpis.get("carbon_emissions_total")
    if carbon is not None:
        mapped["Evaluation/Carbon Emissions Ratio"] = float(carbon)

    load_factor = kpis.get("one_minus_load_factor_average")
    if load_factor is not None:
        mapped["Evaluation/Load Factor Deficit"] = float(load_factor)

    cold = float(kpis.get("discomfort_cold", 0.0) or 0.0)
    hot = float(kpis.get("discomfort_hot", 0.0) or 0.0)
    if "discomfort_cold" in kpis or "discomfort_hot" in kpis:
        mapped["Evaluation/Thermal Discomfort (deg-h)"] = round(cold + hot, 4)

    if "unserved_energy" in kpis and kpis["unserved_energy"] is not None:
        mapped["Evaluation/Unserved Energy (kWh)"] = float(kpis["unserved_energy"])

    return mapped


def log_wandb_evaluation_kpis(
    wandb_mod: Any,
    kpis: Dict[str, Any],
    *,
    evaluation_mode: str = "evaluation",
    asset_id: Optional[str] = None,
    gate_decision: Optional[str] = None,
) -> Dict[str, float]:
    """
    Log normalized ``Evaluation/*`` metrics and a structured summary table to W&B.
    """
    formatted = format_evaluation_kpis(kpis)
    if gate_decision is not None:
        formatted["Evaluation/Safety Gate Passed"] = 1.0 if gate_decision == "PASS" else 0.0

    if wandb_mod is None or getattr(wandb_mod, "run", None) is None:
        return formatted

    wandb_mod.log(formatted)

    # Also record a compact structured table for experiment comparison
    if hasattr(wandb_mod, "Table"):
        try:
            table = wandb_mod.Table(
                columns=[
                    "Evaluation Mode",
                    "Asset ID",
                    "Electricity Cost Ratio",
                    "Daily Peak Ratio",
                    "Carbon Emissions Ratio",
                    "Thermal Discomfort (deg-h)",
                    "Unserved Energy (kWh)",
                    "Safety Gate",
                ],
                data=[[
                    evaluation_mode,
                    asset_id or "default",
                    formatted.get("Evaluation/Electricity Cost Ratio", 1.0),
                    formatted.get("Evaluation/Daily Peak Ratio", 1.0),
                    formatted.get("Evaluation/Carbon Emissions Ratio", 1.0),
                    formatted.get("Evaluation/Thermal Discomfort (deg-h)", 0.0),
                    formatted.get("Evaluation/Unserved Energy (kWh)", 0.0),
                    gate_decision or "N/A",
                ]],
            )
            wandb_mod.log({"Evaluation/Model Performance Summary": table})
        except Exception:
            pass
    return formatted


def log_wandb_artifact(
    wandb_mod: Any,
    *,
    name: str,
    artifact_type: str,
    file_paths: List[str],
    description: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    aliases: Optional[List[str]] = None,
) -> Optional[Any]:
    """
    Create and log a W&B artifact with standardized lineage metadata
    (Prefect flow run ID, dataset version, git commit, W&B run ID).
    """
    if wandb_mod is None or getattr(wandb_mod, "run", None) is None:
        return None

    prefect_ctx = get_prefect_run_context()
    full_meta: Dict[str, Any] = {
        "dataset_version": get_dataset_version(),
        "git_commit": get_git_commit(),
        "wandb_run_id": getattr(wandb_mod.run, "id", None),
        "wandb_run_name": getattr(wandb_mod.run, "name", None),
        **(metadata or {}),
    }
    if prefect_ctx["prefect_flow_run_id"]:
        full_meta["prefect_flow_run_id"] = prefect_ctx["prefect_flow_run_id"]
    if prefect_ctx["prefect_flow_name"]:
        full_meta["prefect_flow_name"] = prefect_ctx["prefect_flow_name"]

    artifact = wandb_mod.Artifact(
        name=name,
        type=artifact_type,
        description=description,
        metadata=full_meta,
    )
    for path in file_paths:
        if path and os.path.exists(path):
            artifact.add_file(path)

    return wandb_mod.log_artifact(artifact, aliases=aliases)


# ── Prefect Stage & Execution Visibility Tracker ──────────────────────────────

@dataclass
class StageRecord:
    """Single stage execution record within a Prefect flow run."""
    stage_name: str
    status: str  # COMPLETED | FAILED | SKIPPED
    started_at_iso: str
    duration_s: float
    summary: str = ""
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    remediation_hint: Optional[str] = None


@dataclass
class PipelineExecutionTracker:
    """
    Tracks stage timings, outcomes, failures, and cross-platform links for a
    Prefect flow run and publishes native Prefect Markdown & Table artifacts.
    """
    pipeline_name: str
    responsibility: str
    model_version: str = "unknown"
    dataset_version: str = field(default_factory=get_dataset_version)
    stages: List[StageRecord] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    wandb_run_id: Optional[str] = None
    wandb_run_url: Optional[str] = None
    prefect_ctx: Dict[str, Optional[str]] = field(default_factory=get_prefect_run_context)

    def capture_wandb_run(self, run: Any) -> None:
        """Record the linked W&B run ID and URL for cross-platform traceability."""
        if run is None:
            return
        self.wandb_run_id = getattr(run, "id", None)
        try:
            self.wandb_run_url = run.get_url() if hasattr(run, "get_url") else getattr(run, "url", None)
        except Exception:
            self.wandb_run_url = getattr(run, "url", None)

    def run_stage(
        self,
        stage_name: str,
        fn: Any,
        *args: Any,
        remediation_hint: str = "Inspect task logs and verify input artifact paths and environment variables.",
        summary_fn: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        """
        Execute a pipeline stage callable, measuring duration and capturing
        structured error & remediation details if it fails.
        """
        t0 = time.time()
        started_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))
        try:
            result = fn(*args, **kwargs)
            dur = round(time.time() - t0, 3)
            summary = summary_fn(result) if summary_fn else "Completed successfully"
            self.stages.append(
                StageRecord(
                    stage_name=stage_name,
                    status="COMPLETED",
                    started_at_iso=started_iso,
                    duration_s=dur,
                    summary=str(summary),
                )
            )
            return result
        except Exception as exc:
            dur = round(time.time() - t0, 3)
            self.stages.append(
                StageRecord(
                    stage_name=stage_name,
                    status="FAILED",
                    started_at_iso=started_iso,
                    duration_s=dur,
                    summary=f"Failed: {type(exc).__name__}",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    remediation_hint=remediation_hint,
                )
            )
            self.publish_prefect_artifacts(final_status="FAILED")
            raise

    def record_skipped(self, stage_name: str, reason: str) -> None:
        """Record a conditionally skipped stage for complete pipeline visibility."""
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.stages.append(
            StageRecord(
                stage_name=stage_name,
                status="SKIPPED",
                started_at_iso=now_iso,
                duration_s=0.0,
                summary=reason,
            )
        )

    def build_summary_markdown(self, final_status: str = "COMPLETED") -> str:
        """Render a clean, readable Markdown execution summary for Prefect UI."""
        total_dur = round(time.time() - self.started_at, 2)
        ended_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        flow_run_id = self.prefect_ctx.get("prefect_flow_run_id") or "local-execution"
        wandb_link = (
            f"[{self.wandb_run_id}]({self.wandb_run_url})"
            if self.wandb_run_id and self.wandb_run_url
            else (self.wandb_run_id or "Not connected")
        )

        lines = [
            f"# Pipeline Execution Summary: `{self.pipeline_name}`",
            "",
            f"**Responsibility:** {self.responsibility}",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| **Execution ID** | `{flow_run_id}` |",
            f"| **Final Status** | `{final_status}` |",
            f"| **Completed At (UTC)** | `{ended_iso}` |",
            f"| **Total Duration** | `{total_dur:.2f}s` |",
            f"| **Model Version** | `{self.model_version}` |",
            f"| **Dataset Version** | `{self.dataset_version}` |",
            f"| **W&B Experiment Run** | {wandb_link} |",
            "",
            "## Stage Breakdown",
            "",
            "| # | Stage | Status | Duration (s) | Details |",
            "|---|---|---|---|---|",
        ]
        for idx, st in enumerate(self.stages, start=1):
            lines.append(
                f"| {idx} | `{st.stage_name}` | `{st.status}` | {st.duration_s:.3f} | {st.summary} |"
            )

        failed = [s for s in self.stages if s.status == "FAILED"]
        if failed:
            lines.extend(["", "## Failure Diagnostics & Remediation"])
            for st in failed:
                lines.extend([
                    f"- **Failed Stage:** `{st.stage_name}`",
                    f"  - **Error:** `{st.error_type}: {st.error_message}`",
                    f"  - **Action Needed:** {st.remediation_hint}",
                ])
        return "\n".join(lines)

    def publish_prefect_artifacts(self, final_status: str = "COMPLETED") -> None:
        """Publish Markdown summary and stage timing table to Prefect Artifacts if active."""
        try:
            from prefect.artifacts import create_markdown_artifact, create_table_artifact
        except ImportError:
            return

        # Only publish when actually inside a Prefect flow/task run context
        if not self.prefect_ctx.get("prefect_flow_run_id"):
            return

        slug = self.pipeline_name.lower().replace("_", "-")
        try:
            create_markdown_artifact(
                key=f"{slug}-summary",
                markdown=self.build_summary_markdown(final_status=final_status),
                description=f"Execution summary and W&B lineage for {self.pipeline_name} ({final_status})",
            )
            table_rows = [
                {
                    "Stage": st.stage_name,
                    "Status": st.status,
                    "Started (UTC)": st.started_at_iso,
                    "Duration (s)": round(st.duration_s, 3),
                    "Summary": st.summary,
                    "Error": f"{st.error_type}: {st.error_message}" if st.error_type else "",
                }
                for st in self.stages
            ]
            if table_rows:
                create_table_artifact(
                    key=f"{slug}-stages",
                    table=table_rows,
                    description=f"Stage-by-stage timing and status for {self.pipeline_name}",
                )
        except Exception as exc:
            logger.debug("Prefect artifact publication skipped: %s", exc)

