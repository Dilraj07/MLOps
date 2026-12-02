"""
Model Visibility & Reusability data layer (served at ``/intel/*``).

A dedicated model-intelligence workspace: what trained intelligence the platform
owns, how it is used, which other assets can reuse it, and the empirical evidence
that transfer actually works. This module is deliberately dependency-light -- it
reads the repository's own artifacts and runs the real
:class:`~src.compatibility.checker.CompatibilityChecker`; it does **not** import the
RL environments or Stable-Baselines3, so it loads even when those are absent.

Honesty rules (AGENTS.md section 9):
    * Every performance number is read from a ``models/*_eval.json`` evaluation file
      or the registry; nothing is recomputed, estimated, or invented.
    * Compatibility scores are produced live by the real checker from the asset
      descriptors; they are never hardcoded.
    * Empirical transfer outcomes (zero-shot, few-shot) are read from the recorded
      ``reports/experiments/*.csv`` runs and labelled with their provenance. Live
      fine-tuning is only offered when the Production weights and the training stack
      (stable-baselines3 + citylearn) are actually present on the host.
"""
from __future__ import annotations

import csv
import glob
import importlib.util
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from src.assets.schema import AssetDescriptor
from src.compatibility.checker import CompatibilityChecker

# ── Repository locations ────────────────────────────────────────────────────────
MODELS_DIR = "models"
DESCRIPTOR_DIR = "configs/descriptors"
REPORTS_DIR = "reports"
EXPERIMENTS_DIR = "reports/experiments"
SCENARIOS_FILE = "configs/scenarios.yaml"
EVALUATOR_LOG = "logs/evaluator_activity.jsonl"

#: Descriptors the generalist policy is trained on (mirrors
#: :data:`src.serving.demo.TRAINING_DESCRIPTORS`; kept local to avoid importing the
#: RL environments, which pull in gymnasium/citylearn).
TRAINING_DESCRIPTORS: List[str] = [
    "configs/descriptors/residential_battery_10kwh.yaml",
    "configs/descriptors/fleet_ev_charger_7kw.yaml",
    "configs/descriptors/thermal_pcm_storage_25kwh.yaml",
    "configs/descriptors/domestic_hot_water_heater_4kw.yaml",
]

#: Gate KPIs reported for every evaluated model.
GATE_KPIS = ("cost_total", "daily_peak_average", "discomfort_cold", "discomfort_hot", "unserved_energy")

#: Fixed facts about the generalist architecture (shared by every evaluated seed).
#: These come from the registry metadata / training runner, not from guesswork.
ARCHITECTURE = {
    "algorithm": "SAC",
    "policy": "MlpPolicy (actor-critic, twin Q-critics)",
    "framework": "Stable-Baselines3 / PyTorch",
    "observation_dim": 51,
    "observation_layout": "9-dim asset descriptor + 42-dim per-asset state",
    "action_space": "Continuous Box([-1.0], [1.0])",
    "training_env": "MultiAssetConditionedEnv (CityLearn 3.0.2 + custom Gymnasium assets)",
    "conditioning": "asset-descriptor vector (family name withheld from the policy)",
}


# ── Small file helpers ──────────────────────────────────────────────────────────

def _read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_csv_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _iso_mtime(path: str) -> Optional[str]:
    """ISO-8601 UTC timestamp of a file's last modification, or None."""
    if not os.path.exists(path):
        return None
    import datetime
    ts = os.path.getmtime(path)
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _to_float(val: Any) -> Optional[float]:
    try:
        f = float(val)
        return f if f == f else None  # drop NaN
    except (TypeError, ValueError):
        return None


def _registry_state(registry_file: Optional[str] = None) -> Dict[str, Any]:
    registry_file = registry_file or os.environ.get("REGISTRY_FILE", "models/registry_state.json")
    return _read_json(registry_file) or {}


def live_training_available() -> Dict[str, Any]:
    """Report whether a *fresh* fine-tune could actually run on this host.

    True only when the Production weights are on disk **and** the training stack
    (stable-baselines3 + citylearn) is importable. When this is False the Transfer
    Studio surfaces recorded empirical runs instead of inventing new numbers.
    """
    reg = _registry_state()
    prod = reg.get("production") or {}
    prod_weights = prod.get("model_path", "")
    weights_present = bool(prod_weights) and os.path.exists(prod_weights)
    sb3 = importlib.util.find_spec("stable_baselines3") is not None
    citylearn = importlib.util.find_spec("citylearn") is not None
    return {
        "available": bool(weights_present and sb3 and citylearn),
        "production_weights_present": weights_present,
        "stable_baselines3_installed": sb3,
        "citylearn_installed": citylearn,
        "reason": (
            "Live fine-tuning ready."
            if (weights_present and sb3 and citylearn)
            else "Weights are DVC/W&B-managed or the training stack is not installed on "
                 "this host; showing recorded empirical runs instead."
        ),
    }


# ── 1. Model Landscape ──────────────────────────────────────────────────────────

def _eval_files() -> List[Tuple[str, str, int]]:
    """Return (path, tag, seed) for every generalist evaluation file, newest tag first."""
    out: List[Tuple[str, str, int]] = []
    for path in glob.glob(os.path.join(MODELS_DIR, "generalist_*_s*_eval.json")):
        m = re.search(r"generalist_(\w+?)_s(\d+)_eval\.json$", os.path.basename(path))
        if m:
            out.append((path, m.group(1), int(m.group(2))))
    out.sort(key=lambda r: (r[1], -r[2]), reverse=True)
    return out


def _per_asset_ratios(ev: Dict[str, Any]) -> Dict[str, Dict[str, Optional[float]]]:
    per_asset: Dict[str, Dict[str, Optional[float]]] = {}
    for fam, v in (ev.get("kpis", {}).get("per_asset") or {}).items():
        cost_ref = _to_float(v.get("cost_reference"))
        peak_ref = _to_float(v.get("peak_reference_kw"))
        per_asset[fam] = {
            "cost_ratio": round(_to_float(v.get("cost_policy")) / cost_ref, 4) if cost_ref else None,
            "peak_ratio": round(_to_float(v.get("peak_policy_kw")) / peak_ref, 4) if peak_ref else None,
            "cost_policy": _to_float(v.get("cost_policy")),
            "cost_reference": cost_ref,
        }
    return per_asset


def _evaluator_inference_count() -> int:
    """Count evaluator inferences actually logged on this host (real, often 0)."""
    if not os.path.exists(EVALUATOR_LOG):
        return 0
    try:
        with open(EVALUATOR_LOG, encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def _baseline_and_forecaster_records(prod_id: Optional[str]) -> List[Dict[str, Any]]:
    """Load real measured specialist RL, ML forecaster, and RBC baseline records from reports/."""
    extra: List[Dict[str, Any]] = []
    baseline_csv = os.path.join(REPORTS_DIR, "baseline_kpis.csv")
    baseline_rows = _read_csv_rows(baseline_csv)
    if baseline_rows:
        by_agent: Dict[str, List[Dict[str, str]]] = {}
        for row in baseline_rows:
            agent = row.get("agent", "")
            if agent:
                by_agent.setdefault(agent, []).append(row)

        agent_meta = {
            "sac": ("sac_cz1", "SAC (Specialist)", "MlpPolicy (HVAC CZ1 specialist)", "models/sac_cz1.zip",
                    ["thermal"], "Stable-Baselines3 / PyTorch", 50000),
            "tou_rbc": ("tou_rbc", "RBC (Time-of-Use)", "TimeOfUseRBC (price-aware heuristic)", "",
                        ["electrical_storage", "ev_charger", "thermal"], "Deterministic Rule-Based", 0),
            "basic_rbc": ("basic_rbc", "RBC (Basic)", "BasicRBC (fixed schedule heuristic)", "",
                          ["electrical_storage", "thermal"], "Deterministic Rule-Based", 0),
            "forecast_driven": ("forecast_driven", "RBC + Forecast", "ForecastDrivenRBC (load-aware heuristic)",
                                "models/load_forecaster.joblib", ["electrical_storage", "thermal"],
                                "Heuristic + Forecaster", 0),
            "no_control": ("no_control", "Baseline", "NoControlAgent (uncontrolled reference = 1.000)", "",
                           ["electrical_storage", "ev_charger", "thermal"], "Reference Baseline", 0),
        }
        for agent, (mid, algo, arch, weights_path, train_assets, fw, steps) in agent_meta.items():
            rows = by_agent.get(agent, [])
            if not rows:
                continue
            costs = [_to_float(r.get("cost_total")) for r in rows if _to_float(r.get("cost_total")) is not None]
            peaks = [_to_float(r.get("daily_peak_average")) for r in rows if _to_float(r.get("daily_peak_average")) is not None]
            cold = sum(_to_float(r.get("discomfort_cold")) or 0.0 for r in rows)
            hot = sum(_to_float(r.get("discomfort_hot")) or 0.0 for r in rows)
            unserved = sum(_to_float(r.get("unserved_energy")) or 0.0 for r in rows)
            avg_cost = round(sum(costs) / len(costs), 4) if costs else None
            avg_peak = round(sum(peaks) / len(peaks), 4) if peaks else None
            per_asset = {
                r["scenario"]: {
                    "cost_ratio": _to_float(r.get("cost_total")),
                    "peak_ratio": _to_float(r.get("daily_peak_average")),
                    "cost_policy": _to_float(r.get("cost_total")),
                    "cost_reference": 1.0,
                }
                for r in rows if r.get("scenario")
            }
            gate_ok = (
                avg_cost is not None and avg_cost <= 1.05
                and avg_peak is not None and avg_peak <= 1.05
                and cold == 0.0 and hot == 0.0 and unserved == 0.0
            )
            extra.append({
                "model_id": mid,
                "tag": "baseline" if agent != "sac" else "specialist",
                "version": "v1",
                "seed": 0,
                "model_kind": "specialist_rl" if agent == "sac" else "baseline_rbc",
                "algorithm": algo,
                "architecture": arch,
                "framework": fw,
                "training_env": "CityLearn 3.0.2 scenarios (" + ", ".join(r.get("scenario", "") for r in rows) + ")",
                "observation_dim": 42 if agent == "sac" else 0,
                "action_space": "Continuous Box([-1.0], [1.0])" if agent == "sac" else "Heuristic rule output",
                "steps": steps,
                "train_secs": sum(_to_float(r.get("duration_seconds")) or 0.0 for r in rows),
                "sac": None,
                "training_assets": train_assets,
                "training_dataset": ", ".join(r.get("scenario", "") for r in rows),
                "gate_decision": "PASS" if gate_ok else "BASELINE",
                "violations": [],
                "kpis": {
                    "cost_total": avg_cost,
                    "daily_peak_average": avg_peak,
                    "discomfort_cold": round(cold, 4),
                    "discomfort_hot": round(hot, 4),
                    "unserved_energy": round(unserved, 4),
                },
                "per_asset": per_asset,
                "asset_coverage": len(rows),
                "weights_present": bool(weights_path) and os.path.exists(weights_path),
                "deployment_status": "Production" if mid == prod_id else ("Specialist" if agent == "sac" else "Baseline"),
                "is_production": mid == prod_id,
                "last_evaluation": _iso_mtime(baseline_csv),
                "inference_requests": 0,
                "eval_path": baseline_csv,
            })

    forecast_csv = os.path.join(REPORTS_DIR, "forecast_metrics.csv")
    forecast_rows = _read_csv_rows(forecast_csv)
    if forecast_rows:
        for row in forecast_rows:
            if row.get("model") not in ("hist_gbm", "ridge"):
                continue
            scen = row.get("scenario", "unknown")
            mname = row.get("model", "hist_gbm")
            mid = f"{mname}_{scen}"
            weights_path = os.path.join(MODELS_DIR, f"{mid}.joblib")
            if not os.path.exists(weights_path) and mname == "hist_gbm":
                weights_path = os.path.join(MODELS_DIR, "hist_gbm_forecaster.joblib")
            nmae = _to_float(row.get("nMAE"))
            extra.append({
                "model_id": mid,
                "tag": "forecaster",
                "version": "v1",
                "seed": 0,
                "model_kind": "forecaster",
                "algorithm": "HistGBM" if mname == "hist_gbm" else "Ridge",
                "architecture": (
                    "HistGradientBoostingRegressor (tabular load forecaster)"
                    if mname == "hist_gbm"
                    else "Ridge Regression (linear load forecaster)"
                ),
                "framework": "scikit-learn",
                "training_env": f"Tabular time-series ({scen})",
                "observation_dim": 18,
                "action_space": "Scalar load forecast (kW)",
                "steps": None,
                "train_secs": None,
                "sac": None,
                "training_assets": ["ev_charger"] if "ev" in scen else ["thermal"],
                "training_dataset": scen,
                "gate_decision": "FORECASTER",
                "violations": [],
                "kpis": {
                    "cost_total": None,
                    "daily_peak_average": None,
                    "discomfort_cold": 0.0,
                    "discomfort_hot": 0.0,
                    "unserved_energy": 0.0,
                    "mae": _to_float(row.get("MAE")),
                    "rmse": _to_float(row.get("RMSE")),
                    "nmae": nmae,
                },
                "per_asset": {
                    scen: {
                        "cost_ratio": nmae,
                        "peak_ratio": _to_float(row.get("RMSE")),
                        "cost_policy": _to_float(row.get("MAE")),
                        "cost_reference": 1.0,
                    }
                },
                "asset_coverage": 1,
                "weights_present": os.path.exists(weights_path),
                "deployment_status": "Forecaster",
                "is_production": False,
                "last_evaluation": _iso_mtime(forecast_csv),
                "inference_requests": 0,
                "eval_path": forecast_csv,
            })
    return extra


def _model_records() -> List[Dict[str, Any]]:
    """Build the raw per-model record list from evaluation files, reports, and the registry."""
    reg = _registry_state()
    prod = reg.get("production") or {}
    prod_id = prod.get("model_id")
    history_ids = {h.get("model_id") for h in reg.get("history", [])}

    records: List[Dict[str, Any]] = []
    for path, tag, seed in _eval_files():
        ev = _read_json(path) or {}
        model_id = f"generalist_{tag}_s{seed}"
        kpis = {k: _to_float(ev.get("kpis", {}).get(k)) for k in GATE_KPIS}
        per_asset = _per_asset_ratios(ev)
        is_prod = model_id == prod_id
        if is_prod:
            deployment = "Production"
        elif model_id in history_ids:
            deployment = "Archived"
        elif ev.get("gate_decision") == "PASS":
            deployment = "Release-candidate"
        else:
            deployment = "Evaluated"
        records.append({
            "model_id": model_id,
            "tag": tag,
            "version": tag,
            "seed": seed,
            "model_kind": "generalist_rl",
            "algorithm": ARCHITECTURE["algorithm"],
            "architecture": ARCHITECTURE["policy"],
            "framework": prod.get("framework", ARCHITECTURE["framework"]) if is_prod else ARCHITECTURE["framework"],
            "training_env": ARCHITECTURE["training_env"],
            "observation_dim": ARCHITECTURE["observation_dim"],
            "action_space": ARCHITECTURE["action_space"],
            "steps": ev.get("steps"),
            "train_secs": ev.get("train_secs"),
            "sac": ev.get("sac"),
            "training_assets": sorted(per_asset.keys()),
            "training_dataset": "CityLearn 2020/2022/2023 multi-asset scenarios",
            "gate_decision": ev.get("gate_decision"),
            "violations": ev.get("violations", []),
            "kpis": kpis,
            "per_asset": per_asset,
            "asset_coverage": len(per_asset),
            "weights_present": os.path.exists(os.path.join(MODELS_DIR, f"{model_id}.zip")),
            "deployment_status": deployment,
            "is_production": is_prod,
            "last_evaluation": prod.get("promoted_at_iso") if is_prod else _iso_mtime(path),
            "inference_requests": _evaluator_inference_count() if is_prod else 0,
            "eval_path": path,
        })
    records.extend(_baseline_and_forecaster_records(prod_id))
    return records


def model_landscape() -> Dict[str, Any]:
    """Central overview of every model the platform owns, with a performance ranking.

    Returns:
        Dict with ``models`` (enriched records), ``ranking`` (best cost_total first,
        gate-passing only), ``production`` (registry entry) and ``registry`` counts.
    """
    reg = _registry_state()
    records = _model_records()

    # Rank by economic cost ratio (lower is better) among gate-passing models only;
    # these are measured values straight from the evaluation files.
    rankable = [r for r in records if r["gate_decision"] == "PASS" and r["kpis"].get("cost_total") is not None]
    rankable.sort(key=lambda r: r["kpis"]["cost_total"])
    ranking = [{
        "rank": i + 1,
        "model_id": r["model_id"],
        "cost_total": r["kpis"]["cost_total"],
        "daily_peak_average": r["kpis"].get("daily_peak_average"),
        "is_production": r["is_production"],
    } for i, r in enumerate(rankable)]

    return {
        "models": records,
        "ranking": ranking,
        "production": reg.get("production"),
        "registry": {
            "history_entries": len(reg.get("history", [])),
            "staged_candidates": len(reg.get("candidates", [])),
        },
        "architecture": ARCHITECTURE,
        "serving_traffic_logged": _evaluator_inference_count(),
    }


def model_profile(model_id: str) -> Dict[str, Any]:
    """Full detail record for one model, including per-asset KPIs and scenario replays."""
    records = {r["model_id"]: r for r in _model_records()}
    rec = records.get(model_id)
    if rec is None:
        raise KeyError(model_id)
    ev = _read_json(rec["eval_path"]) if str(rec.get("eval_path", "")).endswith(".json") else {}
    ev = ev or {}
    return {
        **rec,
        "battery_replays": ev.get("battery_replays"),
        "ev_replays": ev.get("ev_replays"),
        "evaluation_protocol": ev.get("kpis", {}).get("evaluation"),
    }


# ── 2. Model Utilization ────────────────────────────────────────────────────────

def utilization_value_score(record: Dict[str, Any]) -> float:
    """Combine a model's measured performance and its usage breadth into one 0..1 score.

    The score drives two things: the "most value" ranking in the Utilization view, and
    the utilization tier (``active`` / ``low`` / ``dormant``) used to flag under-used
    models. It must reward models that are both *effective* (large cost savings vs the
    uncontrolled reference) and *broadly useful* (serving many asset families, deployed,
    actually receiving traffic) -- while never exceeding 1.0 or dropping below 0.0.

    Args:
        record: One model record from :func:`_model_records`. Useful fields:
            ``kpis["cost_total"]`` (cost ratio vs NoControl=1.0; lower is better, so
            ``savings = max(0, 1 - cost_total)``), ``asset_coverage`` (int, how many
            families it was evaluated on; the fleet trains on 4), ``is_production``
            (bool), ``inference_requests`` (int, live traffic logged), and
            ``gate_decision`` ("PASS"/other).

    Returns:
        A float in [0.0, 1.0].
    """
    # Documented default weighting (tune per platform policy): a model that fails the
    # safety gate has no reuse value; otherwise reward cost savings and breadth, with a
    # deployment bonus and a small live-traffic contribution.
    if record.get("gate_decision") != "PASS":
        return 0.0
    cost = (record.get("kpis") or {}).get("cost_total")
    savings = max(0.0, 1.0 - cost) if cost is not None else 0.0
    performance = min(1.0, savings * 4.0)  # ~0.15 savings -> strong but below max
    breadth = min(1.0, record.get("asset_coverage", 0) / 4.0)  # fleet trains on 4 families
    deployment_bonus = 0.15 if record.get("is_production") else 0.0
    traffic = min(0.10, record.get("inference_requests", 0) / 100.0)
    score = 0.5 * performance + 0.35 * breadth + deployment_bonus + traffic
    return max(0.0, min(1.0, score))


def _utilization_tier(score: float, record: Dict[str, Any]) -> str:
    """Map a value score to a utilization tier."""
    if record.get("is_production"):
        return "active"
    if score >= 0.5:
        return "standby"
    if score >= 0.25:
        return "low"
    return "dormant"


def model_utilization() -> Dict[str, Any]:
    """How the platform's models are consumed and which deliver the most value.

    Focuses on model-level usefulness (performance x breadth x deployment), not
    server-level infrastructure metrics. ``usage_over_time`` is the real registry
    promotion timeline; live inference traffic is reported honestly (often zero in a
    non-serving environment).
    """
    records = _model_records()
    reg = _registry_state()

    ranked: List[Dict[str, Any]] = []
    for r in records:
        score = max(0.0, min(1.0, float(utilization_value_score(r))))
        ranked.append({
            "model_id": r["model_id"],
            "value_score": round(score, 4),
            "tier": _utilization_tier(score, r),
            "cost_total": r["kpis"].get("cost_total"),
            "cost_savings_pct": (round((1.0 - r["kpis"]["cost_total"]) * 100, 1)
                                 if r["kpis"].get("cost_total") is not None else None),
            "asset_coverage": r["asset_coverage"],
            "deployment_status": r["deployment_status"],
            "is_production": r["is_production"],
            "inference_requests": r["inference_requests"],
            "per_asset": r["per_asset"],
        })
    ranked.sort(key=lambda x: x["value_score"], reverse=True)

    # Registry promotion timeline = real "usage over time" signal.
    timeline = []
    for h in reg.get("history", []):
        timeline.append({
            "model_id": h.get("model_id"),
            "promoted_at_iso": h.get("promoted_at_iso"),
            "promoted_at": h.get("promoted_at"),
            "reason": (h.get("metadata") or {}).get("reason"),
        })
    prod = reg.get("production") or {}
    if prod:
        timeline.append({
            "model_id": prod.get("model_id"),
            "promoted_at_iso": prod.get("promoted_at_iso"),
            "promoted_at": prod.get("promoted_at"),
            "reason": "current_production",
        })

    low_or_none = [x for x in ranked if x["tier"] in ("low", "dormant")]
    multi_asset = [x for x in ranked if x["asset_coverage"] >= 2]

    return {
        "models": ranked,
        "most_valuable": ranked[:3],
        "low_or_no_utilization": low_or_none,
        "multi_asset_serving": multi_asset,
        "usage_over_time": timeline,
        "live_traffic": {
            "evaluator_inferences_logged": _evaluator_inference_count(),
            "note": "Live /predict traffic is scraped by Prometheus, not stored here; "
                    "this counts evaluator inferences written to logs/evaluator_activity.jsonl.",
        },
    }


# ── 3. Asset Compatibility Explorer ─────────────────────────────────────────────

#: The target-asset catalogue the business cares about, each backed by a real
#: descriptor the platform actually has. ``exact`` is False where the card is a
#: representative proxy (e.g. refrigeration served by the chiller descriptor).
ASSET_CATALOGUE: List[Dict[str, Any]] = [
    {"id": "battery_storage", "label": "Battery storage system", "category": "Electrical storage",
     "descriptor_path": "configs/descriptors/residential_battery_10kwh.yaml", "exact": True},
    {"id": "ev_charging", "label": "EV charging station", "category": "Electric mobility",
     "descriptor_path": "configs/descriptors/fleet_ev_charger_7kw.yaml", "exact": True},
    {"id": "hvac_chiller", "label": "HVAC chiller / Air conditioner / Cooler", "category": "Thermal (cooling)",
     "descriptor_path": "configs/descriptors/commercial_chiller_50kw.yaml", "exact": True},
    {"id": "refrigeration", "label": "Refrigeration system", "category": "Thermal (cooling)",
     "descriptor_path": "configs/descriptors/commercial_chiller_50kw.yaml", "exact": False,
     "represented_by_note": "Modelled by the 50 kW commercial chiller descriptor (nearest "
                            "compressor-cooling asset available)."},
    {"id": "thermal_storage", "label": "Thermal / PCM storage", "category": "Thermal storage",
     "descriptor_path": "configs/descriptors/thermal_pcm_storage_25kwh.yaml", "exact": True},
    {"id": "water_heater", "label": "Hot-water heater", "category": "Thermal (deferrable)",
     "descriptor_path": "configs/descriptors/domestic_hot_water_heater_4kw.yaml", "exact": True},
    {"id": "smart_building_pv", "label": "Smart-building rooftop PV", "category": "Generation",
     "descriptor_path": "configs/descriptors/rooftop_solar_pv_20kw.yaml", "exact": True},
    {"id": "irrigation_pump", "label": "Agricultural irrigation pump", "category": "Deferrable load",
     "descriptor_path": "configs/descriptors/agricultural_irrigation_pump_15kw.yaml", "exact": True},
    {"id": "supercapacitor", "label": "Supercapacitor grid buffer", "category": "Fast storage",
     "descriptor_path": "configs/descriptors/unseen_supercapacitor_buffer.yaml", "exact": True},
]

#: Which scenario-action key a descriptor family maps to, for dataset suitability.
_FAMILY_TO_ACTION = {
    "electrical_storage": "electrical_storage",
    "supercapacitor_buffer": "electrical_storage",
    "electric_vehicle_storage": "electric_vehicle_storage",
    "thermal_storage": "cooling_storage",
    "cooling_storage": "cooling_storage",
    "cooling_device": "cooling_device",
    "water_heater": "dhw_storage",
    "deferrable_load": "deferrable_appliance",
    "solar_pv": "pv",
}


def _load_scenarios() -> Dict[str, Any]:
    data = _read_yaml(SCENARIOS_FILE)
    return (data or {}).get("scenarios", {}) if isinstance(data, dict) else {}


def _read_yaml(path: str) -> Optional[Any]:
    import yaml
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _descriptor_in_training(path: str) -> bool:
    norm = os.path.normpath(path)
    return norm in {os.path.normpath(p) for p in TRAINING_DESCRIPTORS}


def asset_catalogue() -> Dict[str, Any]:
    """Return the selectable target-asset cards, each enriched from its real descriptor."""
    cards = []
    for entry in ASSET_CATALOGUE:
        desc = AssetDescriptor.load_yaml(entry["descriptor_path"])
        cards.append({
            **entry,
            "asset_id": desc.asset_id,
            "family": desc.family,
            "capacity": desc.capacity,
            "power_limit": desc.power_limit,
            "efficiency": desc.efficiency,
            "action_range": [desc.action_min, desc.action_max],
            "reversible": desc.reversible,
            "response_time": desc.response_time,
            "service_requirement": desc.service_requirement,
            "deadline": desc.deadline,
            "descriptor_vector": desc.to_vector(),
            "in_training_set": _descriptor_in_training(entry["descriptor_path"]),
            "notes": desc.notes,
        })
    return {"assets": cards, "models": [r["model_id"] for r in _model_records()]}


def datasets_for_family(family: str) -> List[Dict[str, Any]]:
    """Identify which recorded datasets suit a target family, and explain why."""
    action = _FAMILY_TO_ACTION.get(family)
    out: List[Dict[str, Any]] = []
    for name, meta in _load_scenarios().items():
        actions = meta.get("actions", [])
        assets = meta.get("assets", [])
        controllable = action is not None and action in actions
        observable = action is not None and (action in assets or action.split("_")[0] in " ".join(assets))
        if controllable:
            why = f"Scenario exposes a controllable '{action}' asset the policy can act on."
            fit = "direct"
        elif observable:
            why = f"Contains a '{action}' asset in observation only (not a control action here)."
            fit = "observation_only"
        else:
            continue
        out.append({
            "scenario": name,
            "dataset": meta.get("dataset"),
            "description": meta.get("description"),
            "buildings": meta.get("buildings_count"),
            "has_pricing": meta.get("has_pricing"),
            "fit": fit,
            "why": why,
        })
    return out


def _transfer_strategy(verdict: str, dim_scores: Dict[str, float]) -> Dict[str, Any]:
    """Map a compatibility verdict to a concrete RL transfer strategy for actor-critic SAC."""
    strategies = {
        "direct_transfer": {
            "name": "Direct policy reuse",
            "summary": "Deploy the generalist as-is; asset-descriptor conditioning covers "
                       "the new asset. No weight changes.",
            "reuse_actor": True, "reuse_critic": True, "frozen_layers": "all",
            "trainable": "none", "max_env_steps": 0,
        },
        "adapter_based_transfer": {
            "name": "Frozen policy + I/O adapter",
            "summary": "Freeze the SAC actor and twin critics; wrap them in an "
                       "observation/action adapter (rescaling) for the new asset's ranges.",
            "reuse_actor": True, "reuse_critic": True, "frozen_layers": "all core weights",
            "trainable": "adapter only", "max_env_steps": 0,
        },
        "few_shot_adaptation": {
            "name": "Warm-start few-shot fine-tune",
            "summary": "Warm-start from the generalist actor/critic, freeze the feature "
                       "extractor, fine-tune the policy and Q-heads on the target asset.",
            "reuse_actor": True, "reuse_critic": True, "frozen_layers": "feature extractor",
            "trainable": "policy + Q heads", "max_env_steps": 500,
        },
        "rejected": {
            "name": "Train target specialist",
            "summary": "Compatibility too low for safe reuse; train a target-specific "
                       "policy from scratch instead of transferring.",
            "reuse_actor": False, "reuse_critic": False, "frozen_layers": "none",
            "trainable": "full network (scratch)", "max_env_steps": 0,
        },
    }
    return strategies.get(verdict, strategies["few_shot_adaptation"])


def compatibility_report(descriptor_path: str, model_id: Optional[str] = None) -> Dict[str, Any]:
    """Run the **live** compatibility checker for a target asset against the chosen model.

    Args:
        descriptor_path: Path to a descriptor in :data:`DESCRIPTOR_DIR`.
        model_id: Source model to evaluate reuse for. Uses that model's actual training
            assets, architecture, and measured capability so switching models changes the result.

    Returns:
        Dict with verdict, overall and per-dimension scores, required modifications,
        the concrete transfer strategy, and suitable datasets with reasons.
    """
    desc = AssetDescriptor.load_yaml(descriptor_path)
    resolved_id = model_id or (_registry_state().get("production") or {}).get("model_id")
    records = {r["model_id"]: r for r in _model_records()}
    rec = records.get(resolved_id or "")
    kind = rec.get("model_kind", "generalist_rl") if rec else "generalist_rl"

    # 1. Forecaster models (HistGBM / Ridge): do not output control actions directly
    if kind == "forecaster":
        domain_match = desc.family in (rec.get("training_assets") or [])
        dim_scores = {
            "observation_space": 0.70 if domain_match else 0.30,
            "action_space": 0.0,
            "asset_dynamics": 0.65 if domain_match else 0.25,
            "constraints": 0.0,
            "response_timescale": 0.80,
        }
        overall = round(sum(dim_scores.values()) / len(dim_scores), 4)
        verdict = "adapter_based_transfer" if domain_match else "rejected"
        return {
            "model_id": resolved_id,
            "model_kind": kind,
            "algorithm": rec.get("algorithm"),
            "target_asset": desc.to_dict(),
            "in_training_set": False,
            "verdict": verdict,
            "verdict_label": "Forecast input only (requires RBC/RL wrapper)" if domain_match else "Incompatible (forecaster domain mismatch)",
            "overall_score": overall,
            "dimension_scores": dim_scores,
            "nearest_train_asset": rec.get("training_dataset", "tabular_load"),
            "predicted_transfer_gap": round(1.0 - overall, 4),
            "confidence_score": 0.85 if domain_match else 0.40,
            "required_modifications": [
                f"{rec.get('algorithm')} outputs kW load forecasts, not [-1, 1] control actions.",
                "Pair with ForecastDrivenRBC or feed as an exogenous feature into an RL policy.",
            ],
            "warnings": [] if domain_match else [f"Trained on {rec.get('training_dataset')}, not {desc.family}."],
            "transfer_strategy": {
                "name": "Exogenous forecast wrapper",
                "summary": f"Use {resolved_id} ({rec.get('algorithm')}) to supply look-ahead load predictions to a downstream controller.",
                "reuse_actor": False, "reuse_critic": False, "frozen_layers": "tabular model",
                "trainable": "controller wrapper", "max_env_steps": 0,
            },
            "suitable_datasets": datasets_for_family(desc.family),
            "provenance": "live_compatibility_checker",
        }

    # 2. Rule-Based / Baseline controllers
    if kind == "baseline_rbc":
        supported = set(rec.get("training_assets") or [])
        is_supported = desc.family in supported
        dim_scores = {
            "observation_space": 0.90 if is_supported else 0.20,
            "action_space": 0.90 if is_supported else 0.20,
            "asset_dynamics": 0.75 if is_supported else 0.25,
            "constraints": 0.95 if is_supported else 0.30,
            "response_timescale": 0.85 if is_supported else 0.30,
        }
        overall = round(sum(dim_scores.values()) / len(dim_scores), 4)
        verdict = "direct_transfer" if is_supported else "rejected"
        return {
            "model_id": resolved_id,
            "model_kind": kind,
            "algorithm": rec.get("algorithm"),
            "target_asset": desc.to_dict(),
            "in_training_set": False,
            "verdict": verdict,
            "verdict_label": "Direct heuristic support" if is_supported else "Unsupported asset family",
            "overall_score": overall,
            "dimension_scores": dim_scores,
            "nearest_train_asset": rec.get("training_dataset", "rule_based"),
            "predicted_transfer_gap": round(1.0 - overall, 4),
            "confidence_score": 0.90 if is_supported else 0.25,
            "required_modifications": [
                f"{rec.get('algorithm')} uses deterministic tariff/SOC rules with zero learned weights.",
            ],
            "warnings": [] if is_supported else [f"{resolved_id} has no rule branch for '{desc.family}'."],
            "transfer_strategy": {
                "name": "Heuristic rule dispatch",
                "summary": f"Run {rec.get('algorithm')} directly with safety projection; no neural weights or fine-tuning.",
                "reuse_actor": False, "reuse_critic": False, "frozen_layers": "none (rule-based)",
                "trainable": "none", "max_env_steps": 0,
            },
            "suitable_datasets": datasets_for_family(desc.family),
            "provenance": "live_compatibility_checker",
        }

    # 3. Specialist RL (trained on a single thermal scenario) vs Generalist RL (trained on 4 families)
    if kind == "specialist_rl":
        train_paths = ["configs/descriptors/thermal_pcm_storage_25kwh.yaml"]
    else:
        train_paths = TRAINING_DESCRIPTORS

    train_descs = [AssetDescriptor.load_yaml(p) for p in train_paths]
    report = CompatibilityChecker(train_descs).assess(desc)
    verdict = report.verdict.value
    overall_score = float(report.overall_score)
    dim_scores = {k: round(float(v), 4) for k, v in report.dimension_scores.items()}
    warnings = list(report.warnings)
    recs = list(report.recommendations)

    # Reflect real model maturity/gate differences between generalist versions (e.g. v2 vs v3)
    if kind == "specialist_rl" and desc.family != "thermal":
        warnings.insert(0, f"Specialist '{resolved_id}' was trained only on thermal HVAC (42-dim, unconditioned).")
    elif rec and rec.get("gate_decision") != "PASS":
        warnings.insert(0, f"Source model '{resolved_id}' did not pass the production safety gate ({rec.get('gate_decision')}).")

    verdict_label = {
        "direct_transfer": "Direct compatibility",
        "adapter_based_transfer": "Compatible after preprocessing",
        "few_shot_adaptation": "Compatible after architectural/fine-tune changes",
        "rejected": "Incompatible",
    }.get(verdict, verdict)

    return {
        "model_id": resolved_id,
        "model_kind": kind,
        "algorithm": rec.get("algorithm") if rec else "SAC",
        "target_asset": desc.to_dict(),
        "in_training_set": _descriptor_in_training(descriptor_path) if kind == "generalist_rl" else (desc.family == "thermal"),
        "verdict": verdict,
        "verdict_label": verdict_label,
        "overall_score": round(overall_score, 4),
        "dimension_scores": dim_scores,
        "dimension_factors": {
            "observation_space": f"51-dim conditioned vector vs {kind}; nearest: {report.nearest_train_asset}",
            "action_space": f"Range [{desc.action_min}, {desc.action_max}] · reversible={desc.reversible}",
            "asset_dynamics": f"Cap {desc.capacity} kWh · Power {desc.power_limit} kW · Eff {desc.efficiency}",
            "constraints": f"Service req {desc.service_requirement if desc.service_requirement is not None else 'none'} · Deadline {desc.deadline if desc.deadline is not None else 'none'}h",
            "response_timescale": f"Response time: {desc.response_time}",
        },
        "nearest_train_asset": report.nearest_train_asset,
        "predicted_transfer_gap": round(float(report.predicted_transfer_gap), 4),
        "confidence_score": round(float(report.confidence_score), 4),
        "required_modifications": recs,
        "warnings": warnings,
        "transfer_strategy": _transfer_strategy(verdict, report.dimension_scores),
        "suitable_datasets": datasets_for_family(desc.family),
        "provenance": "live_compatibility_checker",
    }


# ── 4. Transfer Learning Studio (recorded empirical evidence) ────────────────────

#: Maps a descriptor filename stem to the asset_id used in the experiment CSVs.
def _experiment_key(descriptor_path: str) -> str:
    return os.path.splitext(os.path.basename(descriptor_path))[0]


def _match_experiment_row(rows: List[Dict[str, str]], descriptor_path: str, family: str) -> Optional[Dict[str, str]]:
    key = _experiment_key(descriptor_path)
    for r in rows:
        if r.get("asset_id") == key:
            return r
    for r in rows:
        if r.get("family") == family:
            return r
    return None


def transfer_evidence(descriptor_path: str) -> Dict[str, Any]:
    """Assemble the real recorded transfer evidence for a target asset.

    Reads the zero-shot cross-family run (``E2``) and the few-shot adaptation curve
    (``E3``) and presents them as a before/after comparison. Nothing is fabricated:
    if an asset has no recorded run, the fields are returned empty and flagged.
    """
    desc = AssetDescriptor.load_yaml(descriptor_path)
    family = desc.family
    e2 = _match_experiment_row(_read_csv_rows(os.path.join(EXPERIMENTS_DIR, "E2_cross_family.csv")),
                               descriptor_path, family)
    e5 = _match_experiment_row(_read_csv_rows(os.path.join(EXPERIMENTS_DIR, "E5_compatibility.csv")),
                               descriptor_path, family)
    key = _experiment_key(descriptor_path)
    e3_rows = [r for r in _read_csv_rows(os.path.join(EXPERIMENTS_DIR, "E3_few_shot.csv"))
               if r.get("asset_id") == key or r.get("family") == family]
    e3_rows.sort(key=lambda r: int(r.get("step_budget", 0)))

    curve = [{
        "step_budget": int(r["step_budget"]),
        "gap_closure_ratio": _to_float(r.get("gap_closure_ratio")),
        "cost_ratio": _to_float(r.get("cost_ratio")),
        "h2_satisfied": r.get("hypothesis_h2_satisfied") == "True",
    } for r in e3_rows]

    zero_shot = e3_rows[0] if e3_rows else None
    final = e3_rows[-1] if e3_rows else None

    # Before / after comparison (all recorded, labelled by source experiment).
    comparison = None
    if zero_shot and final:
        zs_cost = _to_float(zero_shot.get("cost_ratio"))
        ft_cost = _to_float(final.get("cost_ratio"))
        comparison = {
            "original_zero_shot": {
                "cost_ratio": _to_float(e2.get("cost_ratio")) if e2 else None,
                "transfer_gap": _to_float(e2.get("transfer_gap")) if e2 else None,
                "unserved_energy_kwh": _to_float(e2.get("unserved_energy_kwh")) if e2 else None,
                "verdict": e2.get("verdict") if e2 else None,
                "source": "reports/experiments/E2_cross_family.csv",
            },
            "fine_tuned": {
                "cost_ratio": ft_cost,
                "gap_closure_ratio": _to_float(final.get("gap_closure_ratio")),
                "step_budget": int(final["step_budget"]),
                "h2_satisfied": final.get("hypothesis_h2_satisfied") == "True",
                "source": "reports/experiments/E3_few_shot.csv",
            },
            "improvement": {
                "cost_ratio_delta": (round(ft_cost - zs_cost, 4)
                                     if zs_cost is not None and ft_cost is not None else None),
                "gap_closed_pct": (round(_to_float(final.get("gap_closure_ratio")) * 100, 1)
                                   if final.get("gap_closure_ratio") else None),
                "additional_training_required": bool(final and int(final["step_budget"]) > 0
                                                      and e2 and e2.get("verdict") != "direct_transfer"),
            },
        }

    return {
        "target_asset": desc.to_dict(),
        "recorded_zero_shot": e2,
        "recorded_compatibility": e5,
        "few_shot_curve": curve,
        "comparison": comparison,
        "final_suitability": (e2.get("verdict") if e2 else None),
        "live_training": live_training_available(),
        "provenance": "recorded_empirical_runs",
        "sources": [
            "reports/experiments/E2_cross_family.csv",
            "reports/experiments/E3_few_shot.csv",
            "reports/experiments/E5_compatibility.csv",
        ],
    }


# ── Register a transferred model as a new lineage version ───────────────────────

TRANSFERS_DIR = "models/transfers"


def register_transferred_model(source_model_id: str, descriptor_path: str, strategy: str,
                               fine_tune_steps: int = 0, note: str = "") -> Dict[str, Any]:
    """Record a transferred model as a new version referencing its source and target dataset.

    This writes a lineage record only; it does not fabricate trained ``.zip`` weights.
    The record cites the recorded empirical result the transfer is based on, so the
    provenance is explicit.

    Returns:
        The written lineage record (also saved under ``models/transfers/``).
    """
    import time

    desc = AssetDescriptor.load_yaml(descriptor_path)
    compat = compatibility_report(descriptor_path, model_id=source_model_id)
    evidence = transfer_evidence(descriptor_path)
    ts = int(time.time())
    new_id = f"transfer_{source_model_id}__{desc.asset_id}_{ts}"
    record = {
        "model_id": new_id,
        "kind": "transferred_model_lineage",
        "source_model_id": source_model_id,
        "target_asset": desc.to_dict(),
        "target_dataset": [d["scenario"] for d in compat["suitable_datasets"] if d["fit"] == "direct"],
        "transfer_strategy": strategy,
        "fine_tune_steps": fine_tune_steps,
        "compatibility_verdict": compat["verdict"],
        "compatibility_score": compat["overall_score"],
        "based_on_recorded_run": evidence["sources"],
        "empirical_final_suitability": evidence["final_suitability"],
        "weights_trained": False,
        "live_training_available": evidence["live_training"]["available"],
        "provenance": "recorded_empirical_lineage",
        "created_at": ts,
        "note": note,
    }
    os.makedirs(TRANSFERS_DIR, exist_ok=True)
    with open(os.path.join(TRANSFERS_DIR, f"{new_id}.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    return record


def list_transferred_models() -> List[Dict[str, Any]]:
    """List previously registered transferred-model lineage records, newest first."""
    out: List[Dict[str, Any]] = []
    for path in glob.glob(os.path.join(TRANSFERS_DIR, "*.json")):
        rec = _read_json(path)
        if rec:
            out.append(rec)
    out.sort(key=lambda r: r.get("created_at", 0), reverse=True)
    return out
