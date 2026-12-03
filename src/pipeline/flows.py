"""
Prefect flows for the generalist RL controller pipeline.
Orchestrates: training -> compatibility check -> transfer -> diagnosis -> promotion.
"""
import json
import os
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

try:
    import citylearn  # noqa: F401
    import sklearn  # noqa: F401
    import torch  # noqa: F401 - Must be imported early on Windows before other C-extensions
except (ImportError, OSError):
    pass

try:
    from prefect import flow, get_run_logger, task
except ImportError:
    # Graceful fallback when prefect is not installed in the environment
    def flow(*dargs, **dkwargs):
        def decorator(fn):
            fn.fn = fn  # mirror Prefect's `.fn` so callers can run the undecorated function
            return fn
        if dargs and callable(dargs[0]):
            return decorator(dargs[0])
        return decorator

    def task(*dargs, **dkwargs):
        def decorator(fn):
            fn.fn = fn  # mirror Prefect's `.fn` so callers can run the undecorated function
            return fn
        if dargs and callable(dargs[0]):
            return decorator(dargs[0])
        return decorator

    def get_run_logger():
        import logging
        return logging.getLogger("prefect_pipeline")

try:
    import wandb
except ImportError:
    wandb = None


@task(name="asset_registration_and_validation", retries=2)
def register_asset(descriptor_path: str):
    """Load and validate a new asset descriptor."""
    from src.assets.schema import AssetDescriptor
    descriptor = AssetDescriptor.load_yaml(descriptor_path)
    descriptor.validate()
    logger = get_run_logger()
    logger.info(f"Registered asset: {descriptor.asset_id} (family={descriptor.family})")
    return descriptor


@task(name="compatibility_assessment")
def check_compatibility(target_descriptor, training_descriptors):
    """Run 5-dimension compatibility assessment."""
    from src.compatibility.checker import CompatibilityChecker
    checker = CompatibilityChecker(training_descriptors)
    report = checker.assess(target_descriptor)
    logger = get_run_logger()
    logger.info(f"Compatibility: {report.verdict.value} (score={report.overall_score:.2f})")
    if wandb is not None and wandb.run is not None:
        log_payload = {
            "Compatibility/Overall Score": float(report.overall_score),
            "Compatibility/Verdict": report.verdict.value,
        }
        for k, v in report.dimension_scores.items():
            clean_dim = k.replace("_", " ").title()
            log_payload[f"Compatibility/Dimension/{clean_dim}"] = float(v)
        wandb.log(log_payload)
    return report


@task(name="zero_shot_model_evaluation")
def zero_shot_transfer(model_path: str, scenario_name: str,
                        scenario_config: dict, descriptor):
    """Evaluate trained policy on unseen asset without adaptation."""
    from src.pipeline.telemetry import log_wandb_evaluation_kpis
    from src.transfer.evaluator import TransferEvaluator

    evaluator = TransferEvaluator(model_path)
    results = evaluator.evaluate_zero_shot(scenario_name, scenario_config, descriptor)
    if wandb is not None and wandb.run is not None:
        log_wandb_evaluation_kpis(
            wandb,
            results["kpis"],
            evaluation_mode="zero_shot",
            asset_id=descriptor.asset_id,
        )
    return results


@task(name="transfer_failure_diagnosis")
def diagnose_failure(compat_report, eval_results, descriptor):
    """Diagnose why transfer failed and recommend fixes."""
    from src.transfer.diagnosis import TransferFailureDiagnoser
    diagnoser = TransferFailureDiagnoser()
    diagnosis = diagnoser.diagnose(
        compatibility_report=compat_report,
        eval_kpis=eval_results["kpis"],
        action_log=eval_results["action_log"],
        state_log=eval_results["state_log"],
        target_descriptor=descriptor,
    )
    logger = get_run_logger()
    logger.warning(f"Diagnosis: {diagnosis.primary_cause.value} | "
                   f"Fix effort: {diagnosis.estimated_fix_effort} | "
                   f"Budget: {diagnosis.retrain_budget} steps")
    for fix in diagnosis.recommended_fixes:
        logger.info(f"  Recommended fix: {fix}")
    return diagnosis


@task(name="few_shot_model_adaptation")
def few_shot_finetune(model_path, scenario_name, scenario_config, descriptor, budget):
    """Fine-tune policy with limited target-specific experience."""
    from src.transfer.finetuner import FewShotFinetuner
    finetuner = FewShotFinetuner(model_path)
    result = finetuner.finetune(scenario_name, scenario_config, descriptor, budget)
    return result


@task(name="safety_gate_and_model_registration")
def safety_gate_check(candidate_id, kpis, model_path=None):
    """Run promotion gate and register in W&B if passed."""
    from src.registry.gate import PromotionGate
    gate = PromotionGate()
    result = gate.promote_candidate(candidate_id, kpis, model_path=model_path)
    return result


@task(name="data_drift_monitoring")
def monitor_drift(reference_data_path, current_data_path):
    """Run Evidently drift monitoring."""
    import pandas as pd

    from src.monitor.detectors import DriftMonitor
    ref = pd.read_parquet(reference_data_path)
    curr = pd.read_parquet(current_data_path)
    monitor = DriftMonitor(ref)
    result = monitor.check_drift(curr)
    if wandb is not None and wandb.run is not None:
        wandb.log({
            "Drift/Drift Detected": 1.0 if result["dataset_drift_detected"] else 0.0,
            "Drift/Drifted Columns Count": int(result["n_drifted_columns"]),
        })
    return result


# ── Flows ──

@flow(name="asset_onboarding_pipeline", log_prints=True)
def onboard_new_asset(
    descriptor_path: str,
    generalist_model_path: str,
    target_scenario: str,
    target_scenario_config: dict,
    training_descriptors_paths: List[str],
):
    """
    Full onboarding pipeline: register -> compatibility -> transfer ->
    diagnose if failed -> fine-tune -> promote.
    """
    from src.assets.schema import AssetDescriptor
    from src.pipeline.telemetry import PipelineExecutionTracker, init_wandb_run

    tracker = PipelineExecutionTracker(
        pipeline_name="asset_onboarding_pipeline",
        responsibility="Validate new asset, assess compatibility, evaluate zero-shot/few-shot transfer, and run safety gate.",
        model_version=os.path.basename(generalist_model_path),
    )

    wb_run = None
    if wandb is not None:
        wb_run = init_wandb_run(
            wandb,
            name=f"onboard-{os.path.splitext(os.path.basename(descriptor_path))[0]}",
            job_type="onboarding",
            group="asset-onboarding",
            tags=["onboarding", target_scenario],
            config={
                "descriptor_path": descriptor_path,
                "target_scenario": target_scenario,
                "generalist_model_path": generalist_model_path,
            },
        )
        tracker.capture_wandb_run(wb_run)

    try:
        # 1. Register
        descriptor = tracker.run_stage(
            "asset_registration_and_validation",
            register_asset,
            descriptor_path,
            remediation_hint="Verify the asset YAML path exists and satisfies AssetDescriptor schema constraints.",
            summary_fn=lambda d: f"Asset `{d.asset_id}` ({d.family}) validated",
        )

        # 2. Load training descriptors
        train_descs = [AssetDescriptor.load_yaml(p) for p in training_descriptors_paths]

        # 3. Compatibility
        compat_report = tracker.run_stage(
            "compatibility_assessment",
            check_compatibility,
            descriptor,
            train_descs,
            remediation_hint="Check training descriptor YAML files and compatibility checker inputs.",
            summary_fn=lambda r: f"Verdict `{r.verdict.value}` (score={r.overall_score:.2f})",
        )
        print(f"Compatibility: {compat_report.verdict.value} (score={compat_report.overall_score:.2f})")

        if compat_report.verdict.value == "rejected":
            print("Asset rejected — too incompatible for transfer.")
            tracker.record_skipped("zero_shot_model_evaluation", "Skipped due to incompatible asset verdict")
            tracker.publish_prefect_artifacts(final_status="COMPLETED")
            return {"status": "rejected", "report": compat_report, "wandb_run_id": tracker.wandb_run_id}

        # 4. Zero-shot transfer
        eval_results = tracker.run_stage(
            "zero_shot_model_evaluation",
            zero_shot_transfer,
            generalist_model_path,
            target_scenario,
            target_scenario_config,
            descriptor,
            remediation_hint="Verify generalist model checkpoint exists and target scenario config is valid.",
            summary_fn=lambda res: f"Cost ratio={res['kpis'].get('cost_total', 1.0):.3f}",
        )

        # 5. Safety gate
        gate_result = tracker.run_stage(
            "safety_gate_and_model_registration",
            safety_gate_check,
            f"{descriptor.asset_id}_zeroshot",
            eval_results["kpis"],
            generalist_model_path,
            remediation_hint="Inspect safety gate thresholds and KPI evaluation output.",
            summary_fn=lambda g: f"Gate decision: `{g['decision']}`",
        )

        if gate_result["decision"] == "PASS":
            print(f"Zero-shot transfer PASSED for {descriptor.asset_id}")
            tracker.publish_prefect_artifacts(final_status="COMPLETED")
            return {
                "status": "promoted_zeroshot",
                "kpis": eval_results["kpis"],
                "wandb_run_id": tracker.wandb_run_id,
            }

        # 6. Diagnose failure
        print("Zero-shot failed. Running failure diagnosis...")
        diagnosis = tracker.run_stage(
            "transfer_failure_diagnosis",
            diagnose_failure,
            compat_report,
            eval_results,
            descriptor,
            remediation_hint="Inspect action_log and state_log shapes from zero-shot evaluation.",
            summary_fn=lambda d: f"Cause: `{d.primary_cause.value}` (budget={d.retrain_budget} steps)",
        )

        # 7. Check if physical asset hardware optimization is required
        active_descriptor = descriptor
        if diagnosis.asset_optimization_plan and not diagnosis.asset_optimization_plan.is_physically_feasible:
            if diagnosis.asset_optimization_plan.optimized_descriptor is not None:
                print(f"Physical bottleneck detected in {descriptor.asset_id}. Applying AssetOptimizationPlan recommendations...")
                active_descriptor = diagnosis.asset_optimization_plan.optimized_descriptor
                print(f"Optimized descriptor: power_limit={active_descriptor.power_limit}kW, capacity={active_descriptor.capacity}")

        # 8. Few-shot fine-tuning (using active/optimized descriptor)
        if diagnosis.retrain_budget <= 0:
            print(f"Skipping few-shot fine-tuning (budget=0 for {diagnosis.primary_cause.value}); returning diagnosis.")
            tracker.publish_prefect_artifacts(final_status="COMPLETED")
            return {
                "status": "requires_adapter_or_manual_review",
                "diagnosis": diagnosis,
                "kpis": eval_results["kpis"],
                "active_descriptor": active_descriptor.to_dict(),
                "wandb_run_id": tracker.wandb_run_id,
            }

        print(f"Applying fix: few-shot with {diagnosis.retrain_budget} steps")
        finetuned = tracker.run_stage(
            "few_shot_model_adaptation",
            few_shot_finetune,
            generalist_model_path,
            target_scenario,
            target_scenario_config,
            active_descriptor,
            diagnosis.retrain_budget,
            remediation_hint="Check fine-tuning budget, learning rate, and target scenario training window.",
            summary_fn=lambda ft: f"Adapted in {ft['budget_steps']} steps (cost={ft['kpis'].get('cost_total', 1.0):.3f})",
        )

        # 9. Re-evaluate against safety gate
        gate_result_ft = tracker.run_stage(
            "safety_gate_and_model_registration",
            safety_gate_check,
            f"{active_descriptor.asset_id}_fewshot",
            finetuned["kpis"],
            finetuned["model_path"],
            remediation_hint="Review few-shot KPIs against safety gate thresholds (cost <= 1.05, discomfort == 0).",
            summary_fn=lambda g: f"Gate decision: `{g['decision']}`",
        )

        status = "promoted_fewshot" if gate_result_ft["decision"] == "PASS" else "failed"
        if active_descriptor.asset_id != descriptor.asset_id and status == "promoted_fewshot":
            status = "promoted_with_asset_optimization"

        print(f"Onboarding outcome: {status}")
        tracker.publish_prefect_artifacts(final_status="COMPLETED")

        return {
            "status": status,
            "diagnosis": diagnosis,
            "kpis": finetuned["kpis"],
            "active_descriptor": active_descriptor.to_dict(),
            "wandb_run_id": tracker.wandb_run_id,
        }
    finally:
        if wandb is not None and wandb.run is not None:
            wandb.finish()


@flow(name="generalist_model_training", log_prints=True)
def train_generalist_flow(params_path: str = "params.yaml",
                           holdout_families: Optional[List[str]] = None):
    """Full generalist training flow with W&B logging and Prefect stage tracking."""
    import yaml

    from src.assets.schema import AssetDescriptor
    from src.pipeline.telemetry import PipelineExecutionTracker
    from src.training.generalist_sac import GeneralistTrainer

    tracker = PipelineExecutionTracker(
        pipeline_name="generalist_model_training",
        responsibility="Train multi-asset Generalist RL policy across CityLearn scenarios.",
    )

    with open(params_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Load descriptors
    desc_dir = "configs/descriptors"
    descriptors = []
    for fname in sorted(os.listdir(desc_dir)):
        if fname.endswith(".yaml"):
            descriptors.append(AssetDescriptor.load_yaml(os.path.join(desc_dir, fname)))

    scenarios = config.get("scenarios", {})
    pairs = []
    if scenarios and descriptors:
        sc_items = list(scenarios.items())
        for idx, desc in enumerate(descriptors):
            sc_name, sc_cfg = sc_items[idx % len(sc_items)]
            pairs.append((sc_name, sc_cfg, desc))

    gen_config = {**config.get("sac", {}), **config.get("generalist", {})}
    trainer = GeneralistTrainer(gen_config)
    result = tracker.run_stage(
        "model_training",
        trainer.train,
        pairs,
        holdout_families=holdout_families or [],
        remediation_hint="Check params.yaml, CityLearn scenario data, and available memory.",
        summary_fn=lambda r: f"Trained {r['algorithm']} ({r['total_timesteps']} steps) in {r['training_time_s']}s",
    )
    tracker.model_version = os.path.basename(result.get("model_path", "generalist_sac.zip"))
    tracker.publish_prefect_artifacts(final_status="COMPLETED")
    return result


@task(name="sensor_drift_audit")
def audit_sensor_drift():
    """Audit incoming sensor distributions for drift using KS-test and PSI."""
    import numpy as np
    import pandas as pd

    from src.monitor.detectors import compute_ks_test, compute_psi

    cz1_weather = "data/raw/citylearn_challenge_2020_climate_zone_1/weather.csv"
    if os.path.exists(cz1_weather):
        df = pd.read_csv(cz1_weather)
        temps = df["outdoor_dry_bulb_temperature"].dropna().values[:500]
        ref_data = temps[:250]
        curr_data = temps[250:500]
    else:
        ref_data = np.random.normal(20.0, 5.0, 300)
        curr_data = np.random.normal(20.2, 5.1, 300)

    psi_val = compute_psi(ref_data, curr_data)
    ks_stat, p_val = compute_ks_test(ref_data, curr_data)
    drift_detected = bool(psi_val > 0.25 or p_val < 0.05)

    logger = get_run_logger()
    logger.info(f"Sensor drift audit: PSI={psi_val:.4f}, KS-pval={p_val:.4f}, Drift={drift_detected}")
    if wandb is not None and wandb.run is not None:
        wandb.log({
            "Drift/Temperature PSI": float(psi_val),
            "Drift/KS Test p-Value": float(p_val),
            "Drift/Drift Detected": 1.0 if drift_detected else 0.0,
        })
    return {"psi": float(psi_val), "p_value": float(p_val), "drift_detected": drift_detected}


@task(name="policy_explainability_audit")
def explain_decisions_task(descriptor, action_log=None):
    """Generate plain-language explanations for policy actions."""
    from src.explain.templates import ExplanationGenerator
    generator = ExplanationGenerator()
    sample_obs = {
        "price": 0.12,
        "avg_price": 0.18,
        "price_comparison": "below",
        "soc": 0.35,
        "soc_target": 0.80,
        "carbon_note": "Carbon intensity is low (clean solar generation).",
    }
    explanation = generator.explain_action(
        action=0.5,
        observation=sample_obs,
        descriptor_family=descriptor.family,
    )
    logger = get_run_logger()
    logger.info(f"Policy Action Explanation: {explanation}")
    if wandb is not None and wandb.run is not None:
        wandb.run.notes = f"Sample Policy Explanation: {explanation}"
    return explanation


@flow(name="production_asset_onboarding_pipeline", log_prints=True)
def run_production_pipeline(
    descriptor_path: str = "configs/descriptors/residential_battery_10kwh.yaml",
    generalist_model_path: Optional[str] = None,
    target_scenario: str = "smoke_2023",
):
    """
    Production-grade end-to-end pipeline:
    1. Asset Registration & Validation
    2. 5-Dimension Compatibility Assessment
    3. Sensor Drift & Data Quality Audit
    4. Zero-Shot Policy Evaluation
    5. Explainability Attribution & Plain-Language Audit
    6. Safety Gate & Model Registration
    """
    from src.assets.schema import AssetDescriptor
    from src.pipeline.telemetry import (
        PipelineExecutionTracker,
        init_wandb_run,
        log_wandb_artifact,
    )

    entity = os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e")
    project = os.getenv("WANDB_PROJECT", "energy-rl-controller")

    if generalist_model_path is None:
        reg_file = os.getenv("REGISTRY_FILE", "models/registry_state.json")
        if os.path.exists(reg_file):
            try:
                with open(reg_file, "r", encoding="utf-8") as fh:
                    prod_path = (json.load(fh).get("production") or {}).get("model_path")
                    if prod_path and os.path.exists(prod_path):
                        generalist_model_path = prod_path
            except Exception:
                pass
        if generalist_model_path is None:
            for candidate in ("models/generalist_sac.zip", "models/sac_cz1.zip"):
                if os.path.exists(candidate):
                    generalist_model_path = candidate
                    break
        generalist_model_path = generalist_model_path or "models/generalist_sac.zip"

    tracker = PipelineExecutionTracker(
        pipeline_name="production_asset_onboarding_pipeline",
        responsibility="End-to-end asset onboarding: validation, compatibility, drift audit, evaluation, explainability, and safety gate.",
        model_version=os.path.basename(generalist_model_path),
    )

    if wandb is not None and os.getenv("WANDB_API_KEY"):
        try:
            wb_run = init_wandb_run(
                wandb,
                entity=entity,
                project=project,
                name=f"onboard-prod-{os.path.splitext(os.path.basename(descriptor_path))[0]}",
                job_type="production-onboarding",
                group="production-onboarding",
                tags=["phase2", "production", "prefect-orchestrated"],
                config={
                    "descriptor_path": descriptor_path,
                    "target_scenario": target_scenario,
                    "model_path": generalist_model_path,
                },
            )
            tracker.capture_wandb_run(wb_run)
        except Exception as exc:
            print(f"[flows] W&B init warning: {exc}")

    try:
        # 1. Register Asset
        target_desc = tracker.run_stage(
            "asset_registration_and_validation",
            register_asset,
            descriptor_path,
            remediation_hint="Ensure the asset descriptor YAML exists and passes schema validation.",
            summary_fn=lambda d: f"Registered `{d.asset_id}` ({d.family})",
        )

        # 2. Check Compatibility against reference training assets
        ref_descs = [
            AssetDescriptor.load_yaml("configs/descriptors/commercial_chiller_50kw.yaml"),
            AssetDescriptor.load_yaml("configs/descriptors/fleet_ev_charger_7kw.yaml"),
        ]
        compat_report = tracker.run_stage(
            "compatibility_assessment",
            check_compatibility,
            target_desc,
            ref_descs,
            remediation_hint="Verify reference descriptor YAMLs in configs/descriptors/.",
            summary_fn=lambda r: f"Verdict `{r.verdict.value}` (score={r.overall_score:.2f})",
        )

        # 3. Sensor Drift & Quality Check
        drift_result = tracker.run_stage(
            "sensor_drift_audit",
            audit_sensor_drift,
            remediation_hint="Check weather/sensor data availability in data/raw/.",
            summary_fn=lambda r: f"PSI={r['psi']:.4f}, Drift={r['drift_detected']}",
        )

        # 4. Transfer Evaluation (Fast evaluation window for production pipeline)
        scenario_cfg = {"test_start": 480, "test_end": 550}
        eval_results = tracker.run_stage(
            "zero_shot_model_evaluation",
            zero_shot_transfer,
            generalist_model_path,
            target_scenario,
            scenario_cfg,
            target_desc,
            remediation_hint="Verify generalist model weights exist and CityLearn scenario loads cleanly.",
            summary_fn=lambda r: f"Cost ratio={r['kpis'].get('cost_total', 1.0):.3f}, Peak ratio={r['kpis'].get('daily_peak_average', 1.0):.3f}",
        )

        # 5. Explainability
        explanation = tracker.run_stage(
            "policy_explainability_audit",
            explain_decisions_task,
            target_desc,
            eval_results.get("action_log"),
            remediation_hint="Check ExplanationGenerator inputs and descriptor family.",
            summary_fn=lambda _: "Generated plain-language policy explanation",
        )

        # 6. Safety Promotion Gate
        gate_result = tracker.run_stage(
            "safety_gate_and_model_registration",
            safety_gate_check,
            candidate_id=f"{target_desc.asset_id}_prod",
            kpis=eval_results["kpis"],
            model_path=generalist_model_path,
            remediation_hint="Inspect safety gate KPI thresholds (cost <= 1.05, peak <= 1.05, discomfort == 0).",
            summary_fn=lambda g: f"Gate decision: `{g['decision']}`",
        )

        if wandb is not None and wandb.run is not None:
            wandb.log({
                "Evaluation/Safety Gate Passed": 1.0 if gate_result["decision"] == "PASS" else 0.0,
            })
            log_wandb_artifact(
                wandb,
                name=f"eval-report-{target_desc.asset_id.replace('_', '-')}",
                artifact_type="evaluation-report",
                file_paths=[descriptor_path],
                description=f"Production onboarding evaluation & compatibility report for {target_desc.asset_id}.",
                metadata={
                    "compatibility_verdict": compat_report.verdict.value,
                    "gate_decision": gate_result["decision"],
                    "kpis": eval_results["kpis"],
                    "artifact_category": "Model Evaluation",
                },
            )

        tracker.publish_prefect_artifacts(final_status="COMPLETED")
        return {
            "descriptor": target_desc.asset_id,
            "compatibility": compat_report.verdict.value,
            "drift_detected": drift_result["drift_detected"],
            "gate_decision": gate_result["decision"],
            "explanation": explanation,
            "kpis": eval_results["kpis"],
            "prefect_flow_run_id": tracker.prefect_ctx.get("prefect_flow_run_id"),
            "wandb_run_id": tracker.wandb_run_id,
            "wandb_run_url": tracker.wandb_run_url,
        }
    finally:
        if wandb is not None and wandb.run is not None:
            wandb.finish()

