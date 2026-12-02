"""
Drift lab: clean windows stay stable, each injected drift is caught with the right action,
and detection only depends on the data (never on the mode name).
"""
import inspect

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.monitor import drift_lab as dl
from src.serving.api import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _history(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "HISTORY_FILE", str(tmp_path / "drift.jsonl"))


@pytest.mark.parametrize("seed", [1, 42, 99])
def test_no_drift_is_stable(seed):
    report = dl.run("none", 0.6, seed)
    assert report["status"] == "stable"
    assert report["recommendation"]["action"] == "none"
    assert not any(f["drifted"] for f in report["features"])


@pytest.mark.parametrize("mode, action, must_drift", [
    ("heatwave", "watch", {"outdoor_temp_c", "cooling_demand_kw"}),
    ("winter", "watch", {"outdoor_temp_c", "solar_kw"}),
    ("sensor_fault", "fix_pipeline", {"outdoor_temp_c", "solar_kw"}),
    ("unseen_fleet", "check_compatibility", {"ev_arrival_soc"}),
    ("tariff_change", "re_evaluate", {"price_usd_kwh"}),
])
def test_injected_drift_is_detected_with_the_right_action(mode, action, must_drift):
    report = dl.run(mode, 0.6, 42)  # no policy: actions that depend on policy impact fall back
    drifted = {f["feature"] for f in report["features"] if f["drifted"]}
    assert must_drift <= drifted
    assert report["status"] in ("warning", "drift")
    assert report["recommendation"]["action"] == action
    assert report["injected"]["mode"] == mode


def test_detect_never_receives_the_mode():
    params = inspect.signature(dl.detect).parameters
    assert "mode" not in params and "injected" not in params


def test_severity_zero_equals_clean_window():
    clean = dl.generate(dl.WINDOW_DAYS, seed=5)
    assert np.array_equal(dl.inject(clean, "heatwave", 0.0, 5), clean)


def test_runs_are_reproducible_and_logged():
    a = dl.run("heatwave", 0.5, 7)
    b = dl.run("heatwave", 0.5, 7)
    assert a["drift_share"] == b["drift_share"] and a["domain_auc"] == b["domain_auc"]
    hist = dl.history()
    assert len(hist) == 2 and hist[0]["mode"] == "heatwave"


def test_drift_routes_and_prometheus_metrics():
    assert {m["id"] for m in client.get("/demo/drift/catalogue").json()["modes"]} == set(dl.MODES)
    r = client.post("/demo/drift/run", json={"mode": "sensor_fault", "severity": 0.6, "seed": 3})
    assert r.status_code == 200 and r.json()["recommendation"]["action"] == "fix_pipeline"
    assert client.post("/demo/drift/run", json={"mode": "nope"}).status_code == 404
    assert client.get("/demo/drift/latest").json()["injected"]["mode"] == "sensor_fault"
    metrics = client.get("/metrics").text
    assert "drift_lab_status 2.0" in metrics
    assert 'drift_lab_injected{mode="sensor_fault"} 1.0' in metrics


def test_evidently_agrees_with_our_feature_flags(tmp_path):
    """Evidently's DataDriftPreset runs on the same windows and flags the same columns."""
    try:
        import evidently  # noqa: F401
    except Exception as exc:
        pytest.skip(f"evidently unavailable on this Python runtime: {exc}")
    html = tmp_path / "ev.html"
    ref = dl.reference()
    window = dl.inject(dl.generate(dl.WINDOW_DAYS, seed=43), "heatwave", 0.6, 42)
    report = dl.detect(ref, window, seed=42, evidently_html=str(html))
    ev = report["evidently"]
    assert ev["available"] and html.exists()
    ours = {f["feature"] for f in report["features"] if f["drifted"]}
    theirs = {c["feature"] for c in ev["columns"] if c["drifted"]}
    assert ours == theirs
    assert report["signals"]["evidently"] == ev["dataset_drift"]


def test_multi_drift_injection_and_shadow_timeline(tmp_path, monkeypatch):
    """Multiple drift injections produce response_timeline and shadow_decision."""
    from src.monitor import drift_lab
    monkeypatch.setattr(drift_lab, "HISTORY_FILE", str(tmp_path / "hist.jsonl"))
    monkeypatch.setattr(drift_lab, "EVIDENTLY_REPORT", str(tmp_path / "ev.html"))
    report = drift_lab.run(
        "sensor_fault",
        0.5,
        seed=7,
        injections=[{"mode": "sensor_fault", "severity": 0.5}, {"mode": "tariff_change", "severity": 0.4}],
    )
    assert report["signals"]["data_quality"] is True
    assert len(report["response_timeline"]) == 3
    assert report["shadow_decision"]["mode"] == "fail_closed_fallback"
    assert "sensor_fault" in [m["mode"] for m in report["injected"]["modes"]]
