"""
Publish Interactive Model Comparison Charts & Tables to Weights & Biases.

Reads real, persisted evaluation outputs from:
- models/generalist_v2_s*_eval.json & generalist_v3_s*_eval.json (5-seed evaluations)
- reports/baseline_kpis.csv (NoControl, BasicRBC, TimeOfUseRBC, Specialist SAC)
- reports/zero_shot_transfer_kpis.csv (Cross-family zero-shot transfer)
- reports/few_shot_adaptation_kpis.csv (500-step adaptation curve)
- reports/forecast_metrics.csv (24h load forecasters)

Logs native W&B interactive charts (wandb.plot.bar, wandb.plot.line, wandb.Table)
so model comparisons, cost ratios, peak demand, and safety metrics are immediately
readable instead of flat single-point horizontal bars.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.abspath("."))

try:
    import wandb
except ImportError as exc:
    raise ImportError("wandb is required: pip install wandb") from exc

from src.pipeline.telemetry import init_wandb_run  # noqa: E402


def _read_csv_rows(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _load_seed_evals(pattern: str, model_label: str) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for path in sorted(glob.glob(pattern)):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        kpis = data.get("kpis", data)
        seed = str(data.get("seed", os.path.basename(path)))
        cost = round(float(kpis.get("cost_total", 1.0)), 4)
        peak = round(float(kpis.get("daily_peak_average", 1.0)), 4)
        disc = round(float(kpis.get("discomfort_cold", 0.0)) + float(kpis.get("discomfort_hot", 0.0)), 4)
        unserved = round(float(kpis.get("unserved_energy", 0.0)), 4)
        gate = "PASS" if (cost <= 1.05 and peak <= 1.05 and disc == 0.0 and unserved == 0.0) else "FAIL"
        rows.append([model_label, os.path.basename(path).replace("_eval.json", ""), seed, cost, peak, disc, unserved, gate])
    return rows


def main() -> None:
    if not os.getenv("WANDB_API_KEY"):
        print("WANDB_API_KEY is not set; cannot publish to W&B.")
        return

    entity = os.getenv("WANDB_ENTITY", "dilraj07-r-v-c-e")
    project = os.getenv("WANDB_PROJECT", "energy-rl-controller")

    run = init_wandb_run(
        wandb,
        entity=entity,
        project=project,
        name="model-comparison-dashboard",
        group="model-comparisons",
        job_type="comparison-report",
        tags=["model-comparison", "dashboard", "phase2"],
        config={"report_type": "Model & Baseline Comparison"},
    )

    # 1. Generalist v2 vs v3 (5-seed comparison)
    seed_rows = (
        _load_seed_evals("models/generalist_v2_s*_eval.json", "Generalist SAC v2")
        + _load_seed_evals("models/generalist_v3_s*_eval.json", "Generalist SAC v3")
    )
    if seed_rows:
        t_seeds = wandb.Table(
            columns=["Model", "Run", "Seed", "Electricity Cost Ratio", "Daily Peak Ratio",
                     "Thermal Discomfort (deg-h)", "Unserved Energy (kWh)", "Safety Gate"],
            data=seed_rows,
        )
        grouped: Dict[str, List[List[Any]]] = defaultdict(list)
        for r in seed_rows:
            grouped[r[0]].append(r)
        agg_rows = []
        for model_name, grp in grouped.items():
            n = len(grp)
            agg_rows.append([
                model_name,
                round(sum(x[3] for x in grp) / n, 4),
                round(sum(x[4] for x in grp) / n, 4),
                round(sum(x[5] for x in grp) / n, 4),
                round(sum(x[6] for x in grp) / n, 4),
            ])
        t_agg = wandb.Table(
            columns=["Model", "Electricity Cost Ratio", "Daily Peak Ratio",
                     "Thermal Discomfort (deg-h)", "Unserved Energy (kWh)"],
            data=agg_rows,
        )
        wandb.log({
            "Comparison/Seed-by-Seed Evaluation Table": t_seeds,
            "Comparison/Model Cost Ratio (Lower is Better)": wandb.plot.bar(
                t_agg, "Model", "Electricity Cost Ratio", title="Mean Electricity Cost Ratio by Model (<= 1.05 Target)"
            ),
            "Comparison/Model Daily Peak Ratio (Lower is Better)": wandb.plot.bar(
                t_agg, "Model", "Daily Peak Ratio", title="Mean Daily Peak Demand Ratio by Model (<= 1.05 Target)"
            ),
        })

    # 2. Baseline Controllers vs RL
    if os.path.exists("reports/baseline_kpis.csv"):
        raw = _read_csv_rows("reports/baseline_kpis.csv")
        by_agent: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for r in raw:
            by_agent[r["agent"]].append(r)
        base_rows = []
        for agent, grp in by_agent.items():
            n = len(grp)
            base_rows.append([
                agent,
                round(sum(float(x["cost_total"]) for x in grp) / n, 4),
                round(sum(float(x["daily_peak_average"]) for x in grp) / n, 4),
                round(sum(float(x["carbon_emissions_total"]) for x in grp) / n, 4),
            ])
        t_base = wandb.Table(
            columns=["Controller", "Electricity Cost Ratio", "Daily Peak Ratio", "Carbon Emissions Ratio"],
            data=base_rows,
        )
        wandb.log({
            "Comparison/Baseline Controllers Table": t_base,
            "Comparison/Baseline Cost Comparison": wandb.plot.bar(
                t_base, "Controller", "Electricity Cost Ratio", title="Baseline Controllers: Mean Electricity Cost Ratio"
            ),
        })

    # 3. Zero-Shot Cross-Family Transfer
    if os.path.exists("reports/zero_shot_transfer_kpis.csv"):
        zs_raw = _read_csv_rows("reports/zero_shot_transfer_kpis.csv")
        if zs_raw:
            cols = list(zs_raw[0].keys())
            zs_data = [[
                float(r[c]) if c in ("cost_ratio", "unserved_energy_kwh", "discomfort_deg_h") else r[c]
                for c in cols
            ] for r in zs_raw]
            t_zs = wandb.Table(columns=cols, data=zs_data)
            wandb.log({
                "Comparison/Zero-Shot Transfer Table": t_zs,
                "Comparison/Zero-Shot Cost by Asset Family": wandb.plot.bar(
                    t_zs, "asset_id", "cost_ratio", title="Zero-Shot Cost Ratio Across Unseen Asset Families"
                ),
            })

    # 4. Few-Shot 500-Step Adaptation Curve
    if os.path.exists("reports/few_shot_adaptation_kpis.csv"):
        fs_raw = _read_csv_rows("reports/few_shot_adaptation_kpis.csv")
        if fs_raw:
            t_fs = wandb.Table(
                columns=["step_budget", "cost", "gap_closure"],
                data=[[int(r["step_budget"]), float(r["cost"]), float(r["gap_closure"])] for r in fs_raw],
            )
            wandb.log({
                "Comparison/Few-Shot Adaptation Curve": wandb.plot.line(
                    t_fs, "step_budget", "cost", title="Few-Shot Adaptation: Cost Ratio vs. Interaction Steps"
                ),
                "Comparison/Few-Shot Adaptation Table": t_fs,
            })

    # 5. Forecaster Comparison
    if os.path.exists("reports/forecast_metrics.csv"):
        fc_raw = _read_csv_rows("reports/forecast_metrics.csv")
        by_model: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for r in fc_raw:
            by_model[r["model"]].append(r)
        fc_rows = []
        for m, grp in by_model.items():
            n = len(grp)
            fc_rows.append([
                m,
                round(sum(float(x["MAE"]) for x in grp) / n, 4),
                round(sum(float(x["RMSE"]) for x in grp) / n, 4),
                round(sum(float(x["nMAE"]) for x in grp) / n, 4),
            ])
        t_fc = wandb.Table(columns=["Forecaster", "MAE", "RMSE", "nMAE"], data=fc_rows)
        wandb.log({
            "Comparison/Load Forecaster Table": t_fc,
            "Comparison/Forecaster nMAE": wandb.plot.bar(
                t_fc, "Forecaster", "nMAE", title="24h Load Forecaster Comparison (Normalized MAE)"
            ),
        })

    run_url = run.get_url() if hasattr(run, "get_url") else f"https://wandb.ai/{entity}/{project}/runs/{run.id}"
    wandb.finish()
    print(f"Published interactive comparison dashboard to: {run_url}")


if __name__ == "__main__":
    main()
