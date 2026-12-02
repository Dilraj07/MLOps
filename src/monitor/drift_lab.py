"""
Drift lab: induce a named drift into a monitoring window of site telemetry, then detect it
without being told which drift was injected.

Telemetry (one row per hour, six features) comes from the same generators the training
simulators use (src/envs/custom_assets.py): outdoor temperature and cooling demand
(ThermalStorageEnv), building load and the time-of-use tariff (BatteryStorageEnv), rooftop
solar (demo scenarios) and EV arrival state of charge (EVChargingEnv).

Flow:
    reference window (14 days, fixed seed)  vs  monitoring window (7 days, chosen seed)
    a share ``severity`` of the monitoring rows is replaced by drifted rows of ``mode``
    detect(reference, window) -> per-feature KS + PSI, data-quality checks,
        reference-vs-window classifier AUC, and the Production policy's cost on the
        window's conditions -> status (stable / warning / drift) + recommended action

detect() receives only the two data windows (and an optional policy). The mode name is
used afterwards, only to explain what was injected.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from prometheus_client import Counter, Gauge
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

HISTORY_FILE = os.getenv("DRIFT_LAB_HISTORY", "logs/drift_lab.jsonl")
EVIDENTLY_REPORT = os.getenv("DRIFT_LAB_EVIDENTLY_REPORT", "reports/drift/evidently_latest.html")
EVIDENTLY_DATASET_SHARE = 0.5   # Evidently's default: dataset drift when ≥ 50% of columns drift
REFERENCE_DAYS = 14
WINDOW_DAYS = 7

FEATURES: List[Dict[str, Any]] = [
    {"name": "outdoor_temp_c", "label": "Outdoor temperature", "unit": "°C", "bounds": (-30.0, 50.0),
     "group": "weather", "source": "ThermalStorageEnv ambient profile 22 + 8·sin(π(h−8)/12) + noise"},
    {"name": "cooling_demand_kw", "label": "Cooling demand", "unit": "kW thermal", "bounds": (0.0, 60.0),
     "group": "weather", "source": "ThermalStorageEnv: 1.8 kW per °C above 22 °C"},
    {"name": "building_load_kw", "label": "Building load", "unit": "kW", "bounds": (0.0, 50.0),
     "group": "weather", "source": "BatteryStorageEnv load 2.5 + 1.5·sin(πh/12) plus cooling/heating share"},
    {"name": "solar_kw", "label": "Rooftop solar", "unit": "kW", "bounds": (0.0, 20.0),
     "group": "weather", "source": "6 kW array, clear-sky bell 06:00–18:00 × cloud factor"},
    {"name": "price_usd_kwh", "label": "Electricity price", "unit": "$/kWh", "bounds": (0.0, 1.0),
     "group": "tariff", "source": "BatteryStorageEnv time-of-use tariff 0.07 / 0.14 / 0.28"},
    {"name": "ev_arrival_soc", "label": "EV state of charge on arrival", "unit": "fraction", "bounds": (0.0, 1.0),
     "group": "fleet", "source": "EVChargingEnv arrival SOC uniform 0.20–0.40"},
]
NAMES = [f["name"] for f in FEATURES]

# What each mode injects. Shown to people after detection; never passed to detect().
MODES: Dict[str, Dict[str, Any]] = {
    "none": {
        "label": "No drift",
        "simulates": "Normal operation. The window is drawn from the same generators as the reference.",
        "changes": [],
        "real_cause": "Nothing has changed on site.",
        "expected": "Stable. Small random differences only.",
    },
    "heatwave": {
        "label": "Heatwave",
        "simulates": "A run of unusually hot days.",
        "changes": ["outdoor temperature +8 °C", "cooling demand recomputed from the hotter air (+14 kW thermal at the same hour)",
                    "building load gets the extra air-conditioning share (0.15 kW per °C above 24 °C)"],
        "real_cause": "Seasonal heat, a climate anomaly, or a building in a hotter location.",
        "expected": "Weather features drift together; the policy faces conditions it rarely trained on.",
    },
    "winter": {
        "label": "Winter",
        "simulates": "Cold, short days.",
        "changes": ["outdoor temperature −12 °C", "solar output × 0.35", "cooling demand falls to near zero",
                    "building load gets electric heating (0.2 kW per °C below 16 °C)"],
        "real_cause": "Season change; the model was trained on summer-like conditions.",
        "expected": "Weather features drift in the opposite direction to a heatwave.",
    },
    "tariff_change": {
        "label": "Tariff change",
        "simulates": "The utility switches to a new time-of-use tariff.",
        "changes": ["peak price 0.28 → 0.42 $/kWh and moves to 14:00–19:00", "off-peak price 0.07 → 0.05 $/kWh",
                    "mid-day price 0.14 → 0.11 $/kWh"],
        "real_cause": "A new contract or regulator tariff. Site physics are unchanged.",
        "expected": "Only the price feature drifts; the policy's learned timing may stop paying off.",
    },
    "sensor_fault": {
        "label": "Sensor fault",
        "simulates": "A broken data pipeline, not a real change on site.",
        "changes": ["temperature reported in °F instead of °C", "solar sensor stuck at 0 kW"],
        "real_cause": "Firmware or unit-configuration change on a gateway; a failed pyranometer.",
        "expected": "Values outside physical ranges and stuck readings; retraining on this data would make things worse.",
    },
    "unseen_fleet": {
        "label": "Unseen EV fleet",
        "simulates": "A new EV fleet that arrives nearly empty.",
        "changes": ["EV arrival state of charge 0.20–0.40 → 0.02–0.12"],
        "real_cause": "A new customer (for example delivery vans) starts using the chargers.",
        "expected": "Only the EV feature drifts; the asset population is outside what the policy saw.",
    },
}

# Thresholds (also documented in docs/DRIFT_LAB.md)
KS_ALPHA = 0.05                 # family-wise; Bonferroni-divided by the number of features
PSI_MODERATE, PSI_MAJOR = 0.10, 0.25
DRIFT_SHARE_ALARM = 1 / 3       # alarm when at least 2 of 6 features drift
AUC_WARNING, AUC_ALARM = 0.60, 0.70
QUALITY_ALARM = 0.05            # share of rows outside physical bounds
STUCK_ALARM = 0.25              # increase in share of exact-zero daytime readings
POLICY_ALARM = 0.05             # policy cost ratio worse than on the reference by this much

# ── Prometheus (bounded labels: 6 features, 6 modes, 3 statuses) ────────────────────────
STATUS_CODE = {"stable": 0, "warning": 1, "drift": 2}
G_STATUS = Gauge("drift_lab_status", "Drift lab verdict of the latest run (0 stable, 1 warning, 2 drift)")
G_SHARE = Gauge("drift_lab_drift_share", "Share of telemetry features flagged as drifted in the latest run")
G_AUC = Gauge("drift_lab_domain_auc", "Reference-vs-window classifier ROC-AUC in the latest run")
G_EVID = Gauge("drift_lab_evidently_drift_share", "Share of columns Evidently's DataDriftPreset flags as drifted (latest run)")
G_SEVERITY = Gauge("drift_lab_severity", "Share of the monitoring window replaced by drifted rows (injected)")
G_PSI = Gauge("drift_lab_feature_psi", "Population Stability Index per feature (latest run)", ["feature"])
G_KS = Gauge("drift_lab_feature_ks_stat", "Two-sample KS statistic per feature (latest run)", ["feature"])
G_FLAG = Gauge("drift_lab_feature_drifted", "1 if the feature was flagged as drifted (latest run)", ["feature"])
G_COST = Gauge("drift_lab_policy_cost_ratio", "Production policy cost vs no control on the window's conditions", ["window"])
G_INJECTED = Gauge("drift_lab_injected", "1 for the mode injected in the latest run (ground truth, not used by detection)", ["mode"])
C_RUNS = Counter("drift_lab_runs_total", "Drift lab runs", ["mode", "status"])

_LOCK = threading.Lock()
_REFERENCE: Optional[np.ndarray] = None
_LATEST: Optional[Dict[str, Any]] = None


# ── Telemetry generation ────────────────────────────────────────────────────────────────

def _tou(hour: np.ndarray) -> np.ndarray:
    return np.where(((hour >= 6) & (hour <= 9)) | ((hour >= 17) & (hour <= 21)), 0.28,
                    np.where((hour >= 10) & (hour <= 16), 0.14, 0.07))


def _rows_from_temp(hour: np.ndarray, temp: np.ndarray, solar: np.ndarray, rng: np.random.RandomState,
                    heating: bool = False) -> Dict[str, np.ndarray]:
    """Derive cooling demand and building load from temperature, as the simulators do."""
    cooling = np.maximum(0.0, (temp - 22.0) * 1.8 + rng.normal(0, 0.3, hour.size))
    load = np.maximum(0.2, 2.5 + 1.5 * np.sin(np.pi * hour / 12) + rng.normal(0, 0.2, hour.size))
    load = load + 0.15 * np.maximum(0.0, temp - 24.0)
    if heating:
        load = load + 0.2 * np.maximum(0.0, 16.0 - temp)
    return {"cooling_demand_kw": cooling, "building_load_kw": load, "solar_kw": solar}


def generate(days: int, seed: int) -> np.ndarray:
    """Clean hourly telemetry (days*24 rows × 6 features) from the simulator generators."""
    rng = np.random.RandomState(seed)
    hour = np.tile(np.arange(24), days).astype(float)
    temp = 22.0 + 8.0 * np.sin(np.pi * (hour - 8) / 12) + rng.normal(0, 1.5, hour.size)
    cloud = np.repeat(rng.uniform(0.7, 1.0, days), 24)
    solar = np.where((hour >= 6) & (hour <= 18), np.maximum(0.0, 6.0 * np.sin(np.pi * (hour - 6) / 12)), 0.0) * cloud
    derived = _rows_from_temp(hour, temp, solar, rng)
    ev = rng.uniform(0.20, 0.40, hour.size)
    cols = {"outdoor_temp_c": temp, **derived, "price_usd_kwh": _tou(hour), "ev_arrival_soc": ev}
    return np.column_stack([cols[n] for n in NAMES] + [hour])  # last column = hour of day (not a feature)


def inject(clean: np.ndarray, mode: str, severity: float, seed: int) -> np.ndarray:
    """Replace a ``severity`` share of rows with rows drifted according to ``mode``."""
    if mode not in MODES:
        raise KeyError(f"Unknown drift mode '{mode}'")
    data = clean.copy()
    if mode == "none" or severity <= 0:
        return data
    rng = np.random.RandomState(seed + 7919)
    n = data.shape[0]
    idx = np.sort(rng.choice(n, size=int(round(n * min(1.0, severity))), replace=False))
    hour = data[idx, -1]
    col = {name: i for i, name in enumerate(NAMES)}
    temp = data[idx, col["outdoor_temp_c"]]
    solar = data[idx, col["solar_kw"]]

    if mode in ("heatwave", "winter"):
        if mode == "heatwave":
            temp = temp + 8.0
        else:
            temp, solar = temp - 12.0, solar * 0.35
        derived = _rows_from_temp(hour, temp, solar, rng, heating=(mode == "winter"))
        data[idx, col["outdoor_temp_c"]] = temp
        for k, v in derived.items():
            data[idx, col[k]] = v
    elif mode == "tariff_change":
        data[idx, col["price_usd_kwh"]] = np.where((hour >= 14) & (hour <= 19), 0.42,
                                                   np.where((hour >= 9) & (hour <= 13), 0.11, 0.05))
    elif mode == "sensor_fault":
        data[idx, col["outdoor_temp_c"]] = temp * 9.0 / 5.0 + 32.0
        data[idx, col["solar_kw"]] = 0.0
    elif mode == "unseen_fleet":
        data[idx, col["ev_arrival_soc"]] = rng.uniform(0.02, 0.12, idx.size)
    return data


def inject_many(clean: np.ndarray, injections: List[Dict[str, Any]], seed: int) -> np.ndarray:
    """Apply multiple drift injections sequentially to the same seeded window."""
    data = clean.copy()
    for i, item in enumerate(injections):
        m = str(item.get("mode", "none"))
        sev = float(min(1.0, max(0.0, item.get("severity", 0.6))))
        if m != "none" and sev > 0:
            data = inject(data, m, sev, seed + i * 31)
    return data


def reference() -> np.ndarray:
    """The fixed reference window (14 days, seed 0), built once."""
    global _REFERENCE
    if _REFERENCE is None:
        _REFERENCE = generate(REFERENCE_DAYS, seed=0)
    return _REFERENCE


# ── Detection (never sees the mode) ─────────────────────────────────────────────────────

def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index on reference-quantile bins."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:  # (near-)constant reference: compare on a fixed grid around it
        lo, hi = min(ref.min(), cur.min()), max(ref.max(), cur.max())
        edges = np.linspace(lo, hi + 1e-9, bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / ref.size
    c = np.histogram(cur, edges)[0] / cur.size
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _histogram(ref: np.ndarray, cur: np.ndarray, bins: int = 14) -> Dict[str, Any]:
    lo, hi = float(min(ref.min(), cur.min())), float(max(ref.max(), cur.max()))
    edges = np.linspace(lo, hi + 1e-9, bins + 1)
    return {"edges": [round(float(e), 4) for e in edges],
            "reference": [round(float(v), 4) for v in np.histogram(ref, edges)[0] / ref.size],
            "window": [round(float(v), 4) for v in np.histogram(cur, edges)[0] / cur.size]}


def _domain_auc(ref: np.ndarray, cur: np.ndarray, seed: int) -> float:
    x = np.vstack([ref, cur])
    y = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
    x = StandardScaler().fit_transform(x)
    proba = cross_val_predict(LogisticRegression(max_iter=500), x, y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba))


def _policy_cost_ratio(data: np.ndarray, policy_fn: Callable[[np.ndarray], float]) -> Optional[float]:
    """Production policy cost / no-control cost on the window's average day (10 kWh battery)."""
    from src.assets.schema import AssetDescriptor
    from src.serving import demo

    col = {name: i for i, name in enumerate(NAMES)}
    hour = data[:, -1].astype(int)
    prof = {k: [float(np.mean(data[hour == h, col[c]])) for h in range(24)]
            for k, c in (("price", "price_usd_kwh"), ("load_kw", "building_load_kw"), ("pv_kw", "solar_kw"))}
    desc = AssetDescriptor.load_yaml("configs/descriptors/residential_battery_10kwh.yaml")
    key = "_drift_window"
    demo.SCENARIOS[key] = {"label": "Drift window", **prof}
    try:
        res = demo.replay_storage(desc, key, policy_fn)
    finally:
        demo.SCENARIOS.pop(key, None)
    return res["controllers"]["rl_policy"]["summary"]["cost_ratio"]


def evidently_check(ref: np.ndarray, cur: np.ndarray, html_path: Optional[str] = None) -> Dict[str, Any]:
    """Run Evidently's DataDriftPreset on the same two windows (independent second opinion).

    Evidently picks the statistical test per column itself (K-S p-value for these sizes) and
    flags dataset drift when at least half of the columns drift.

    Returns:
        ``{"available": False, "error": ...}`` if Evidently is not installed, otherwise the
        drifted share, dataset verdict, per-column method/score/threshold and the HTML path.
    """
    try:
        import pandas as pd
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
    except Exception as exc:  # pragma: no cover - depends on the environment
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    n = len(NAMES)
    definition = DataDefinition(numerical_columns=NAMES)
    ref_ds = Dataset.from_pandas(pd.DataFrame(ref[:, :n], columns=NAMES), data_definition=definition)
    cur_ds = Dataset.from_pandas(pd.DataFrame(cur[:, :n], columns=NAMES), data_definition=definition)
    snapshot = Report([DataDriftPreset(drift_share=EVIDENTLY_DATASET_SHARE)]).run(cur_ds, ref_ds)
    columns, share = [], None
    for m in snapshot.dict()["metrics"]:
        cfg = m.get("config", {})
        if cfg.get("type", "").endswith("DriftedColumnsCount"):
            share = float(m["value"]["share"])
        elif cfg.get("type", "").endswith("ValueDrift"):
            method, score, thr = cfg.get("method", ""), float(m["value"]), float(cfg.get("threshold", 0.05))
            drifted = score < thr if "p_value" in method else score >= thr
            columns.append({"feature": cfg.get("column"), "method": method, "score": score,
                            "threshold": thr, "drifted": bool(drifted)})
    if html_path:
        os.makedirs(os.path.dirname(os.path.abspath(html_path)), exist_ok=True)
        snapshot.save_html(html_path)
    share = share if share is not None else (sum(c["drifted"] for c in columns) / max(1, len(columns)))
    return {"available": True, "drift_share": round(share, 4), "dataset_drift": share >= EVIDENTLY_DATASET_SHARE,
            "columns": columns, "report_path": html_path, "preset": "DataDriftPreset"}


def detect(ref: np.ndarray, cur: np.ndarray, seed: int = 0,
           policy_fn: Optional[Callable[[np.ndarray], float]] = None,
           evidently_html: Optional[str] = None) -> Dict[str, Any]:
    """Compare a monitoring window with the reference. Receives data only, never the mode."""
    n = len(NAMES)
    alpha = KS_ALPHA / n
    features = []
    for i, f in enumerate(FEATURES):
        r, c = ref[:, i], cur[:, i]
        ks = stats.ks_2samp(r, c)
        p = psi(r, c)
        lo, hi = f["bounds"]
        out_of_range = float(np.mean((c < lo) | (c > hi)))
        daylight = (cur[:, -1] >= 9) & (cur[:, -1] <= 15)
        ref_day = (ref[:, -1] >= 9) & (ref[:, -1] <= 15)
        stuck = float(np.mean(c[daylight] == 0.0) - np.mean(r[ref_day] == 0.0)) if f["name"] == "solar_kw" else 0.0
        features.append({
            "feature": f["name"], "label": f["label"], "unit": f["unit"], "group": f["group"],
            "ref_mean": round(float(r.mean()), 4), "cur_mean": round(float(c.mean()), 4),
            "ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue), "psi": round(p, 4),
            "psi_band": "major" if p >= PSI_MAJOR else "moderate" if p >= PSI_MODERATE else "none",
            "out_of_range": round(out_of_range, 4), "stuck_increase": round(stuck, 4),
            "drifted": bool(ks.pvalue < alpha and p >= PSI_MODERATE),
            "histogram": _histogram(r, c),
        })
    drifted = [f for f in features if f["drifted"]]
    share = len(drifted) / n
    auc = _domain_auc(ref[:, :n], cur[:, :n], seed)
    quality = any(f["out_of_range"] >= QUALITY_ALARM or f["stuck_increase"] >= STUCK_ALARM for f in features)

    policy = None
    if policy_fn is not None:
        base = _policy_cost_ratio(ref, policy_fn)
        now = _policy_cost_ratio(cur, policy_fn)
        if base is not None and now is not None:
            policy = {"reference_cost_ratio": round(base, 4), "window_cost_ratio": round(now, 4),
                      "change": round(now - base, 4), "alarm": bool(now - base > POLICY_ALARM)}

    evidently = evidently_check(ref, cur, evidently_html)
    ev_by = {c["feature"]: c for c in evidently.get("columns", [])}
    for f in features:
        f["evidently"] = ev_by.get(f["feature"])

    signals = {
        "evidently": bool(evidently.get("dataset_drift")),
        "feature_drift": share >= DRIFT_SHARE_ALARM,
        "domain_classifier": auc >= AUC_ALARM,
        "data_quality": quality,
        "policy_impact": bool(policy and policy["alarm"]),
    }
    if any(signals.values()):
        status = "drift"
    elif drifted or auc >= AUC_WARNING:
        status = "warning"
    else:
        status = "stable"
    return {
        "status": status, "signals": signals, "drift_share": round(share, 4), "domain_auc": round(auc, 4),
        "features": features, "policy": policy, "evidently": evidently,
        "thresholds": {"ks_alpha_per_feature": alpha, "psi_moderate": PSI_MODERATE, "psi_major": PSI_MAJOR,
                       "drift_share_alarm": DRIFT_SHARE_ALARM, "auc_warning": AUC_WARNING, "auc_alarm": AUC_ALARM,
                       "quality_alarm": QUALITY_ALARM, "stuck_alarm": STUCK_ALARM, "policy_alarm": POLICY_ALARM,
                       "evidently_dataset_share": EVIDENTLY_DATASET_SHARE},
        "recommendation": recommend(status, features, signals, policy),
    }


def recommend(status: str, features: List[Dict[str, Any]], signals: Dict[str, bool],
              policy: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Choose an action from the drift signature. Not every drift should trigger a retrain."""
    groups = {f["group"] for f in features if f["drifted"]}
    if status == "stable":
        return {"action": "none", "title": "Keep serving",
                "text": "The window matches the reference within normal random variation."}
    if signals["data_quality"]:
        bad = [f["label"] for f in features if f["out_of_range"] >= QUALITY_ALARM or f["stuck_increase"] >= STUCK_ALARM]
        return {"action": "fix_pipeline", "title": "Fix the data pipeline, do not retrain",
                "text": f"{', '.join(bad)} show physically impossible or stuck values. This points to a sensor or "
                        "unit fault upstream, not a change on site. Fix ingestion first; retraining on this data "
                        "would teach the policy wrong physics."}
    if groups == {"fleet"}:
        return {"action": "check_compatibility", "title": "New asset population: check before serving",
                "text": "Only the EV arrival state changed. The chargers now serve vehicles unlike the training "
                        "fleet. Run the compatibility check and a zero-shot replay for this fleet before trusting "
                        "the policy; fine-tune if unserved energy appears."}
    if groups == {"tariff"}:
        act = "retrain" if signals["policy_impact"] else "re_evaluate"
        return {"action": act, "title": "Tariff changed: re-evaluate the policy",
                "text": "Only prices changed; the site's physics did not. The policy's charge and discharge timing "
                        "was learned for the old tariff. " + (
                            "Its cost on the new conditions got worse, so retrain on the new tariff and send the "
                            "candidate through the gate." if signals["policy_impact"] else
                            "Its cost has not got worse yet; re-run the evaluation on the new tariff and watch.")}
    if "weather" in groups:
        act = "retrain" if signals["policy_impact"] else "watch"
        return {"action": act, "title": "Weather shift (covariate drift)",
                "text": "Temperature, cooling demand, load and solar moved together, consistent with a real "
                        "change in conditions. " + (
                            "The policy now costs more on these conditions; collect this period, retrain, and "
                            "promote only through the gate." if signals["policy_impact"] else
                            "The policy still performs as on the reference; keep serving and watch the next windows.")}
    return {"action": "investigate", "title": "Unrecognised pattern",
            "text": "The window differs from the reference but not in a known way. Inspect the drifted features "
                    "before choosing an action."}


# ── Orchestration, history and metrics ──────────────────────────────────────────────────

def _build_response_and_shadow(
    report: Dict[str, Any],
    window: np.ndarray,
    policy_fn: Optional[Callable[[np.ndarray], float]],
) -> Dict[str, Any]:
    """Construct the post-detection response timeline and shadow mode comparison."""
    signals = report.get("signals", {})
    features = report.get("features", [])
    rec = report.get("recommendation", {})
    policy = report.get("policy")
    flagged = [f["label"] for f in features if f.get("drifted")]
    timeline: List[Dict[str, str]] = []

    # 1. Input validation step
    if signals.get("data_quality"):
        bad = [f["label"] for f in features if f.get("out_of_range", 0) >= QUALITY_ALARM or f.get("stuck_increase", 0) >= STUCK_ALARM]
        timeline.append({
            "step": "1. Input Validation",
            "status": "FAIL",
            "detail": f"Out-of-bounds / stuck values on {', '.join(bad) or 'telemetry'}.",
        })
    else:
        timeline.append({
            "step": "1. Input Validation",
            "status": "PASS",
            "detail": f"All {len(features)} features within physical bounds ({report.get('window_rows', 0)} rows).",
        })

    # 2. Policy re-evaluation / shadow comparison
    col = {name: i for i, name in enumerate(NAMES)}
    peak_idx = int(np.argmax(window[:, col["price_usd_kwh"]])) if window.shape[0] else 0
    sample_row = window[peak_idx] if window.shape[0] else np.zeros(len(NAMES) + 1)
    sample_price = float(sample_row[col["price_usd_kwh"]])
    sample_load = float(sample_row[col["building_load_kw"]] - sample_row[col["solar_kw"]])
    soc = 0.50

    proposed_act = 0.0
    if policy_fn is not None:
        obs = np.zeros(51, dtype=np.float32)
        obs[0:9] = np.array([10.0, 5.0, 0.92, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0], dtype=np.float32)
        obs[9] = soc
        obs[10] = sample_price
        obs[11] = sample_load
        proposed_act = float(np.clip(policy_fn(obs), -1.0, 1.0))

    # Fallback / projected action
    rbc_fallback = -1.0 if sample_price >= 0.25 else (0.3 if sample_price <= 0.10 else 0.0)
    if signals.get("data_quality"):
        applied_act = rbc_fallback
        shadow_mode = "fail_closed_fallback"
        shadow_reason = "Sensor fault / out-of-range telemetry triggered fail-closed RBC fallback; RL action suppressed."
    elif policy_fn is None:
        applied_act = rbc_fallback
        shadow_mode = "no_model_fallback"
        shadow_reason = "No active 51-dim RL model loaded; serving deterministic TOU RBC fallback."
    else:
        max_chg = (0.95 - soc) * 10.0 / (0.92 * 5.0)
        max_dis = (soc - 0.10) * 10.0 * 0.92 / 5.0
        projected = float(np.clip(proposed_act, -max_dis, max_chg))
        applied_act = projected
        if abs(projected - proposed_act) > 1e-4:
            shadow_mode = "safety_projected"
            shadow_reason = f"Safety layer clamped proposed action {proposed_act:.2f} to {projected:.2f} for SOC bounds."
        else:
            shadow_mode = "shadow_verified"
            shadow_reason = "Proposed RL action passed safety bounds without clamping."

    if policy:
        delta = policy.get("change", 0.0)
        timeline.append({
            "step": "2. Policy Re-Evaluation",
            "status": "WARN" if signals.get("policy_impact") else "PASS",
            "detail": f"Ref cost ratio {policy.get('reference_cost_ratio', 0):.3f} → Window {policy.get('window_cost_ratio', 0):.3f} (Δ {delta:+.3f}).",
        })
    else:
        timeline.append({
            "step": "2. Shadow Fallback",
            "status": "FALLBACK" if signals.get("data_quality") else "INFO",
            "detail": shadow_reason,
        })

    # 3. Candidate / Governance outcome
    staged_cand = None
    reg_file = os.environ.get("REGISTRY_FILE", "models/registry_state.json")
    if os.path.exists(reg_file):
        try:
            with open(reg_file, encoding="utf-8") as fh:
                reg = json.load(fh)
            pending = [c for c in reg.get("candidates", []) if c.get("status") == "PENDING_APPROVAL"]
            if pending:
                staged_cand = pending[-1]
        except Exception:
            staged_cand = None

    if signals.get("data_quality"):
        timeline.append({
            "step": "3. Remediation",
            "status": "HOLD",
            "detail": "Retraining blocked by data quality gate. Fix upstream sensor/unit config before staging.",
        })
    elif rec.get("action") == "retrain" or staged_cand:
        cid = staged_cand.get("model_id") if staged_cand else "retrain_recommended"
        gate = staged_cand.get("gate_decision") if staged_cand else "PENDING"
        timeline.append({
            "step": "3. Candidate Staging",
            "status": "PENDING_APPROVAL",
            "detail": f"Candidate {cid} (Gate: {gate}) staged for Approver review.",
        })
    else:
        timeline.append({
            "step": "3. Serving Decision",
            "status": "OK" if report.get("status") == "stable" else "WATCH",
            "detail": f"{rec.get('title', 'Keep serving')} ({len(flagged)} flagged features).",
        })

    return {
        "response_timeline": timeline,
        "shadow_decision": {
            "mode": shadow_mode,
            "proposed_action": round(proposed_act, 4),
            "applied_action": round(applied_act, 4),
            "proposed_kw": round(proposed_act * 5.0, 2),
            "applied_kw": round(applied_act * 5.0, 2),
            "sample_price": round(sample_price, 3),
            "reason": shadow_reason,
        },
        "staged_candidate": {
            "model_id": staged_cand.get("model_id"),
            "gate_decision": staged_cand.get("gate_decision"),
            "status": staged_cand.get("status"),
        } if staged_cand else None,
    }


def run(mode: str = "none", severity: float = 0.6, seed: int = 42,
        policy_fn: Optional[Callable[[np.ndarray], float]] = None,
        injections: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Build a window, inject ``mode`` (or ``injections``), detect, export metrics and append to history."""
    severity = float(min(1.0, max(0.0, severity)))
    with _LOCK:
        ref = reference()
        clean_win = generate(WINDOW_DAYS, seed=seed + 1)
        if injections:
            active_inj = [
                {"mode": str(it.get("mode", "none")), "severity": float(min(1.0, max(0.0, it.get("severity", 0.6))))}
                for it in injections
                if str(it.get("mode", "none")) in MODES and str(it.get("mode", "none")) != "none"
            ]
            if not active_inj:
                active_inj = [{"mode": "none", "severity": 0.0}]
            window = inject_many(clean_win, active_inj, seed)
            primary_mode = active_inj[0]["mode"]
            avg_sev = sum(x["severity"] for x in active_inj) / len(active_inj)
            label = " + ".join(MODES[x["mode"]]["label"] for x in active_inj)
            simulates = " | ".join(MODES[x["mode"]]["simulates"] for x in active_inj)
            real_cause = " | ".join(MODES[x["mode"]]["real_cause"] for x in active_inj)
            injected_meta = {
                "mode": primary_mode,
                "modes": active_inj,
                "severity": round(avg_sev, 3),
                "seed": seed,
                "label": label,
                "simulates": simulates,
                "real_cause": real_cause,
            }
        else:
            window = inject(clean_win, mode, severity, seed)
            injected_meta = {"mode": mode, "modes": [{"mode": mode, "severity": severity}], "severity": severity, "seed": seed, **MODES[mode]}

        result = detect(ref, window, seed=seed, policy_fn=policy_fn, evidently_html=EVIDENTLY_REPORT)
        report = {
            "timestamp": time.time(),
            "injected": injected_meta,
            "reference_rows": int(ref.shape[0]), "window_rows": int(window.shape[0]),
            **result,
        }
        report.update(_build_response_and_shadow(report, window, policy_fn))
        _export_metrics(report)
        _append_history(report)
        global _LATEST
        _LATEST = report
    return report


def latest() -> Optional[Dict[str, Any]]:
    """Full report of the most recent run in this process, if any."""
    return _LATEST


def _export_metrics(report: Dict[str, Any]) -> None:
    G_STATUS.set(STATUS_CODE[report["status"]])
    G_SHARE.set(report["drift_share"])
    G_AUC.set(report["domain_auc"])
    if report["evidently"].get("available"):
        G_EVID.set(report["evidently"]["drift_share"])
    G_SEVERITY.set(report["injected"]["severity"])
    for f in report["features"]:
        G_PSI.labels(feature=f["feature"]).set(f["psi"])
        G_KS.labels(feature=f["feature"]).set(f["ks_stat"])
        G_FLAG.labels(feature=f["feature"]).set(1 if f["drifted"] else 0)
    if report["policy"]:
        G_COST.labels(window="reference").set(report["policy"]["reference_cost_ratio"])
        G_COST.labels(window="current").set(report["policy"]["window_cost_ratio"])
    for m in MODES:
        G_INJECTED.labels(mode=m).set(1 if m == report["injected"]["mode"] else 0)
    C_RUNS.labels(mode=report["injected"]["mode"], status=report["status"]).inc()


def _summary(report: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "timestamp": report["timestamp"], "mode": report["injected"]["mode"],
        "severity": report["injected"]["severity"], "seed": report["injected"]["seed"],
        "status": report["status"], "drift_share": report["drift_share"], "domain_auc": report["domain_auc"],
        "drifted": [f["feature"] for f in report["features"] if f["drifted"]],
        "action": report["recommendation"]["action"],
        "policy_change": (report["policy"] or {}).get("change"),
        "evidently_share": report["evidently"].get("drift_share"),
    }


def _append_history(report: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(HISTORY_FILE)), exist_ok=True)
    with open(HISTORY_FILE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(_summary(report)) + "\n")


def history(limit: int = 50) -> List[Dict[str, Any]]:
    """Most recent run summaries, newest first."""
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return rows[::-1][:limit]


def catalogue() -> Dict[str, Any]:
    """Modes, features and thresholds for the dashboard and docs."""
    return {
        "modes": [{"id": k, **v} for k, v in MODES.items()],
        "features": [{k: v for k, v in f.items() if k != "bounds"} | {"bounds": list(f["bounds"])} for f in FEATURES],
        "reference": {"days": REFERENCE_DAYS, "rows": REFERENCE_DAYS * 24, "seed": 0},
        "window": {"days": WINDOW_DAYS, "rows": WINDOW_DAYS * 24},
    }
