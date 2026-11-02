"""
Experiment runner for E1-E7 research experiments.
"""
import os
from typing import Any, Dict, List

import yaml
import pandas as pd

try:
    import wandb
except ImportError:
    wandb = None

from src.assets.schema import AssetDescriptor
from src.compatibility.checker import CompatibilityChecker
from src.transfer.evaluator import TransferEvaluator
from src.transfer.diagnosis import TransferFailureDiagnoser
from src.transfer.finetuner import FewShotFinetuner
from src.training.generalist_sac import GeneralistTrainer
from src.training.specialist_sac import SpecialistTrainer


def load_experiment_config(params_path: str = "params.yaml") -> dict:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_experiment_e1_specialist_vs_generalist(config: dict,
                                                descriptors: List[AssetDescriptor]) -> pd.DataFrame:
    """E1: Compare specialist vs generalist performance across scenarios."""
    results = []
    scenarios = config.get("scenarios", {})

    # Train generalist
    gen_config = {**config.get("sac", {}), **config.get("generalist", {})}
    gen_trainer = GeneralistTrainer(gen_config)
    pairs = [(sc, cfg, descriptors[0]) for sc, cfg in scenarios.items()]
    gen_result = gen_trainer.train(pairs, run_name="E1_generalist")

    # Train specialists
    spec_config = {**config.get("sac", {}), **config.get("specialist", {})}
    for sc_name, sc_cfg in scenarios.items():
        spec_trainer = SpecialistTrainer(spec_config)
        spec_result = spec_trainer.train(sc_name, sc_cfg, descriptors[0],
                                          run_name=f"E1_specialist_{sc_name}")
        results.append({
            "experiment": "E1",
            "scenario": sc_name,
            "agent": "specialist",
            **spec_result["kpis"],
        })

    return pd.DataFrame(results)


def run_experiment_e5_compatibility_accuracy(config: dict,
                                              descriptors: List[AssetDescriptor]) -> pd.DataFrame:
    """E5: Does compatibility score predict transfer success?"""
    results = []
    train_descs = descriptors[:3]
    checker = CompatibilityChecker(train_descs)

    for desc in descriptors:
        report = checker.assess(desc)
        results.append({
            "experiment": "E5",
            "asset_id": desc.asset_id,
            "family": desc.family,
            "compatibility_score": report.overall_score,
            "verdict": report.verdict.value,
            **report.dimension_scores,
        })

    return pd.DataFrame(results)


def run_all_experiments(params_path: str = "params.yaml"):
    """Run all experiments and save results."""
    config = load_experiment_config(params_path)

    # Load descriptors
    desc_dir = "configs/descriptors"
    descriptors = []
    if os.path.exists(desc_dir):
        for fname in sorted(os.listdir(desc_dir)):
            if fname.endswith(".yaml"):
                descriptors.append(AssetDescriptor.load_yaml(os.path.join(desc_dir, fname)))

    if not descriptors:
        print("No descriptors found. Skipping experiments.")
        return

    print(f"Running experiments with {len(descriptors)} descriptors...")

    # Run E5 (compatibility — doesn't need trained models)
    e5_df = run_experiment_e5_compatibility_accuracy(config, descriptors)
    os.makedirs("reports/experiments", exist_ok=True)
    e5_df.to_csv("reports/experiments/E5_compatibility.csv", index=False)
    print("E5 saved to reports/experiments/E5_compatibility.csv")


if __name__ == "__main__":
    run_all_experiments()

