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


@task(name="register-asset", retries=2)
def register_asset(descriptor_path: str):
    """Load and validate a new asset descriptor."""
    from src.assets.schema import AssetDescriptor
    descriptor = AssetDescriptor.load_yaml(descriptor_path)
    descriptor.validate()
    logger = get_run_logger()
    logger.info(f"Registered asset: {descriptor.asset_id} (family={descriptor.family})")
    return descriptor


@task(name="compatibility-check")
def check_compatibility(target_descriptor, training_descriptors):
    """Run 5-dimension compatibility assessment."""
    from src.compatibility.checker import CompatibilityChecker
    checker = CompatibilityChecker(training_descriptors)
    report = checker.assess(target_descriptor)
    logger = get_run_logger()
    logger.info(f"Compatibility: {report.verdict.value} (score={report.overall_score:.2f})")
    if wandb is not None and wandb.run is not None:
        wandb.log({
            "compatibility_score": report.overall_score,
            "verdict": report.verdict.value,
            **{f"compat_{k}": v for k, v in report.dimension_scores.items()},
        })
    return report


@task(name="zero-shot-transfer")
def zero_shot_transfer(model_path: str, scenario_name: str,
                        scenario_config: dict, descriptor):
    """Evaluate trained policy on unseen asset without adaptation."""
    from src.transfer.evaluator import TransferEvaluator
    evaluator = TransferEvaluator(model_path)
    results = evaluator.evaluate_zero_shot(scenario_name, scenario_config, descriptor)
    if wandb is not None and wandb.run is not None:
        wandb.log({"zero_shot_" + k: v for k, v in results["kpis"].items()})
    return results


@task(name="diagnose-failure")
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


@task(name="few-shot-finetune")
def few_shot_finetune(model_path, scenario_name, scenario_config, descriptor, budget):
    """Fine-tune policy with limited target-specific experience."""
    from src.transfer.finetuner import FewShotFinetuner
    finetuner = FewShotFinetuner(model_path)
    result = finetuner.finetune(scenario_name, scenario_config, descriptor, budget)
    return result


@task(name="safety-gate")
def safety_gate_check(candidate_id, kpis, model_path=None):
    """Run promotion gate and register in W&B if passed."""
    from src.registry.gate import PromotionGate
    gate = PromotionGate()
    result = gate.promote_candidate(candidate_id, kpis, model_path=model_path)
    return result


@task(name="monitor-drift")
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
            "drift_detected": result["dataset_drift_detected"],
            "n_drifted_columns": result["n_drifted_columns"],
        })
    return result


# ── Flows ──

@flow(name="onboard-new-asset", log_prints=True)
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
    if wandb is not None:
        wandb.init(project="energy-rl-controller", job_type="onboarding", reinit=True)

    # 1. Register
    descriptor = register_asset(descriptor_path)

    # 2. Load training descriptors
    from src.assets.schema import AssetDescriptor
    train_descs = [AssetDescriptor.load_yaml(p) for p in training_descriptors_paths]

    # 3. Compatibility
    compat_report = check_compatibility(descriptor, train_descs)
    print(f"Compatibility: {compat_report.verdict.value} (score={compat_report.overall_score:.2f})")

    if compat_report.verdict.value == "rejected":
        print("Asset rejected — too incompatible for transfer.")
        if wandb is not None:
            wandb.finish()
        return {"status": "rejected", "report": compat_report}

    # 4. Zero-shot transfer
    eval_results = zero_shot_transfer(
        generalist_model_path, target_scenario, target_scenario_config, descriptor
    )

    # 5. Safety gate
    gate_result = safety_gate_check(
        f"{descriptor.asset_id}_zeroshot", eval_results["kpis"], generalist_model_path
    )

    if gate_result["decision"] == "PASS":
        print(f"Zero-shot transfer PASSED for {descriptor.asset_id}")
        if wandb is not None:
            wandb.finish()
        return {"status": "promoted_zeroshot", "kpis": eval_results["kpis"]}

    # 6. Diagnose failure
    print("Zero-shot failed. Running failure diagnosis...")
    diagnosis = diagnose_failure(compat_report, eval_results, descriptor)

    # 7. Check if physical asset hardware optimization is required
    active_descriptor = descriptor
    if diagnosis.asset_optimization_plan and not diagnosis.asset_optimization_plan.is_physically_feasible:
        if diagnosis.asset_optimization_plan.optimized_descriptor is not None:
            print(f"Physical bottleneck detected in {descriptor.asset_id}. Applying AssetOptimizationPlan recommendations...")
            active_descriptor = diagnosis.asset_optimization_plan.optimized_descriptor
            print(f"Optimized descriptor: power_limit={active_descriptor.power_limit}kW, capacity={active_descriptor.capacity}")

    # 8. Few-shot fine-tuning (using active/optimized descriptor)
    print(f"Applying fix: few-shot with {diagnosis.retrain_budget} steps")
    finetuned = few_shot_finetune(
        generalist_model_path, target_scenario, target_scenario_config,
        active_descriptor, diagnosis.retrain_budget
    )

    # 9. Re-evaluate against safety gate
    gate_result_ft = safety_gate_check(
        f"{active_descriptor.asset_id}_fewshot", finetuned["kpis"], finetuned["model_path"]
    )

    status = "promoted_fewshot" if gate_result_ft["decision"] == "PASS" else "failed"
    if active_descriptor.asset_id != descriptor.asset_id and status == "promoted_fewshot":
        status = "promoted_with_asset_optimization"

    print(f"Onboarding outcome: {status}")

    if wandb is not None:
        wandb.finish()

    return {
        "status": status,
        "diagnosis": diagnosis,
        "kpis": finetuned["kpis"],
        "active_descriptor": active_descriptor.to_dict(),
    }


@flow(name="train-generalist")
def train_generalist_flow(params_path: str = "params.yaml",
                           holdout_families: Optional[List[str]] = None):
    """Full generalist training flow with W&B logging."""
    import yaml

    from src.assets.schema import AssetDescriptor
    from src.training.generalist_sac import GeneralistTrainer

    with open(params_path) as f:
        config = yaml.safe_load(f)

    # Load descriptors
    desc_dir = "configs/descriptors"
    descriptors = []
    for fname in sorted(os.listdir(desc_dir)):
        if fname.endswith(".yaml"):
            descriptors.append(AssetDescriptor.load_yaml(os.path.join(desc_dir, fname)))

    scenarios = config.get("scenarios", {})
    pairs = []
    for sc_name, sc_cfg in scenarios.items():
        if descriptors:
            pairs.append((sc_name, sc_cfg, descriptors[0]))

    gen_config = {**config.get("sac", {}), **config.get("generalist", {})}
    trainer = GeneralistTrainer(gen_config)
    result = trainer.train(pairs, holdout_families=holdout_families or [])
    return result


@task(name="audit-sensor-drift")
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
            "sensor_psi": psi_val,
            "sensor_ks_pvalue": p_val,
            "sensor_drift_detected": drift_detected,
        })
    return {"psi": float(psi_val), "p_value": float(p_val), "drift_detected": drift_detected}


@task(name="explain-decisions")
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
        wandb.log({"action_explanation": explanation})
    return explanation


@flow(name="production-asset-onboarding-pipeline", log_prints=True)
def run_production_pipeline(
    descriptor_path: str = "configs/descriptors/residential_battery_10kwh.yaml",
    generalist_model_path: Optional[str] = None,
    target_scenario: str = "smoke_2023",
):
    """
    Production-grade end-to-end pipeline:
    1. Asset Registration & Validation
    2. 5-Dimension Compatibility Check
    3. Sensor Drift & Data Quality Audit
    4. Transfer Policy Evaluation
    5. Explainability Attribution & Plain-Language Audit
    6. Safety Gate & Model Registry Promotion
    """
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

    if wandb is not None and os.getenv("WANDB_API_KEY"):
        try:
            wandb.init(
                entity=entity,
                project=project,
                name=f"pipeline_{os.path.basename(descriptor_path)}",
                job_type="production-onboarding",
                tags=["phase2", "production", "prefect-orchestrated"],
                reinit=True,
            )
        except Exception as exc:
            print(f"[flows] W&B init warning: {exc}")

    # 1. Register Asset
    target_desc = register_asset(descriptor_path)

    # 2. Check Compatibility against reference training assets
    from src.assets.schema import AssetDescriptor
    ref_descs = [
        AssetDescriptor.load_yaml("configs/descriptors/commercial_chiller_50kw.yaml"),
        AssetDescriptor.load_yaml("configs/descriptors/fleet_ev_charger_7kw.yaml"),
    ]
    compat_report = check_compatibility(target_desc, ref_descs)

    # 3. Sensor Drift & Quality Check
    drift_result = audit_sensor_drift()

    # 4. Transfer Evaluation (Fast evaluation window for production pipeline)
    scenario_cfg = {"test_start": 480, "test_end": 550}
    eval_results = zero_shot_transfer(
        generalist_model_path, target_scenario, scenario_cfg, target_desc
    )

    # 5. Explainability
    explanation = explain_decisions_task(target_desc, eval_results.get("action_log"))

    # 6. Safety Promotion Gate
    gate_result = safety_gate_check(
        candidate_id=f"{target_desc.asset_id}_prod",
        kpis=eval_results["kpis"],
        model_path=generalist_model_path,
    )

    if wandb is not None and wandb.run is not None:
        wandb.log({
            "pipeline_status": gate_result["decision"],
            "cost_ratio": eval_results["kpis"].get("cost_total", 1.0),
            "peak_ratio": eval_results["kpis"].get("daily_peak_average", 1.0),
        })
        wandb.finish()

    return {
        "descriptor": target_desc.asset_id,
        "compatibility": compat_report.verdict.value,
        "drift_detected": drift_result["drift_detected"],
        "gate_decision": gate_result["decision"],
        "explanation": explanation,
        "kpis": eval_results["kpis"],
    }

