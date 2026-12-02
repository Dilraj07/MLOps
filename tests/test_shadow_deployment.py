"""Tests for Champion-Challenger Shadow Deployment (mirroring /predict + promote to production)."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.serving import api
from src.serving.api import app
from src.serving.shadow_mode import ShadowDeploymentManager


class _DummyPolicy:
    """Lightweight SB3-compatible policy stub for testing shadow inference."""

    def __init__(self, obs_dim: int, fixed_action: float):
        self.observation_space = SimpleNamespace(shape=(obs_dim,))
        self.action_space = SimpleNamespace(shape=(1,))
        self._action = float(fixed_action)

    def predict(self, obs, deterministic=True):
        return np.array([self._action], dtype=np.float32), None


@pytest.fixture(autouse=True)
def _clean_shadow_manager():
    api._shadow_manager.stop()
    yield
    api._shadow_manager.stop()


def test_shadow_manager_lifecycle_and_metrics():
    mgr = ShadowDeploymentManager()
    assert mgr.is_active is False
    assert mgr.get_status()["active"] is False

    shadow = _DummyPolicy(obs_dim=51, fixed_action=0.4)
    status = mgr.deploy(shadow, model_id="cand_v2", model_path="models/cand_v2.zip", deployed_by="ops")
    assert status["active"] is True
    assert status["shadow_model_id"] == "cand_v2"

    obs = np.zeros(51, dtype=np.float32)
    # Production action 0.35 vs shadow 0.40 -> divergence 0.05 (agreed)
    res1 = mgr.evaluate_shadow(obs, [0.35], [0.35], -1.0, 1.0, asset_family="battery")
    assert res1["status"] == "ok"
    assert res1["agreed"] is True
    assert res1["action_divergence"] == pytest.approx(0.05, abs=1e-4)

    # Dimension mismatch should not raise and should increment dim_mismatches
    bad_obs = np.zeros(20, dtype=np.float32)
    res2 = mgr.evaluate_shadow(bad_obs, [0.0], [0.0], -1.0, 1.0)
    assert res2["status"] == "dimension_mismatch"

    snap = mgr.get_status()
    assert snap["metrics"]["total_predictions"] == 1
    assert snap["metrics"]["agreement_rate"] == 1.0
    assert snap["metrics"]["dim_mismatches"] == 1
    assert len(snap["recent_comparisons"]) == 1

    assert mgr.stop() == "cand_v2"
    assert mgr.is_active is False


def test_shadow_deploy_predict_mirror_and_promote(tmp_path, monkeypatch):
    reg_file = tmp_path / "registry_state.json"
    reg_file.write_text(
        json.dumps({"production": {"model_id": "prod_v1", "model_path": "models/prod_v1.zip"}, "history": [], "candidates": []}),
        encoding="utf-8",
    )
    monkeypatch.setenv("REGISTRY_FILE", str(reg_file))

    os.makedirs("models", exist_ok=True)
    shadow_id = f"test_shadow_challenger_{os.getpid()}"
    shadow_zip = os.path.join("models", f"{shadow_id}.zip")
    shadow_eval = os.path.join("models", f"{shadow_id}_eval.json")

    try:
        with open(shadow_zip, "wb") as fh:
            fh.write(b"dummy-weights")
        with open(shadow_eval, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "model_id": shadow_id,
                    "kpis": {
                        "cost_total": 0.92,
                        "daily_peak_average": 0.95,
                        "discomfort_cold": 0.0,
                        "discomfort_hot": 0.0,
                        "unserved_energy": 0.0,
                    },
                },
                fh,
            )

        prod_model = _DummyPolicy(obs_dim=14, fixed_action=0.25)
        shadow_model = _DummyPolicy(obs_dim=14, fixed_action=0.75)

        with api._model_lock:
            orig_model = api._loaded_model
            orig_info = dict(api._active_model_info)
            api._loaded_model = prod_model
            api._active_model_info.clear()
            api._active_model_info.update({"model_id": "prod_v1", "model_path": "models/prod_v1.zip", "observation_dim": 14})

        monkeypatch.setattr(api, "_load_sb3_model", lambda path, algorithm="SAC": shadow_model)
        monkeypatch.setattr(api, "load_model", lambda *a, **kw: shadow_model)

        client = TestClient(app)

        # 1. Deploy shadow challenger
        dep = client.post("/shadow/deploy", json={"model_id": shadow_id, "reason": "canary shadow test"})
        assert dep.status_code == 200
        assert dep.json()["status"] == "SHADOW_DEPLOYED"

        # 2. Live /predict returns production action (0.25) while mirroring to shadow (0.75)
        pred = client.post(
            "/predict",
            json={"asset_descriptor": [10.0, 5.0, 0.9, -1.0, 1.0], "observation": [0.0] * 9, "asset_family": "battery"},
        )
        assert pred.status_code == 200
        body = pred.json()
        assert body["action"] == [pytest.approx(0.25, abs=1e-4)]
        assert body["shadow"]["model_id"] == shadow_id
        assert body["shadow"]["action"] == [pytest.approx(0.75, abs=1e-4)]
        assert body["shadow"]["action_divergence"] == pytest.approx(0.50, abs=1e-4)

        # 3. /shadow/status reflects mirrored prediction & promotion eligibility
        st = client.get("/shadow/status")
        assert st.status_code == 200
        st_body = st.json()
        assert st_body["active"] is True
        assert st_body["can_promote"] is True
        assert st_body["metrics"]["total_predictions"] == 1
        assert st_body["metrics"]["mean_divergence"] == pytest.approx(0.50, abs=1e-4)

        # 4. Promote shadow to production
        prom = client.post("/shadow/promote", json={"approved_by": "ops_lead", "reason": "shadow verified"})
        assert prom.status_code == 200
        prom_body = prom.json()
        assert prom_body["status"] == "SHADOW_PROMOTED_TO_PRODUCTION"
        assert prom_body["promoted_model_id"] == shadow_id
        assert prom_body["shadow_metrics"]["total_predictions"] == 1

        # Shadow slot is cleared after promotion
        assert client.get("/shadow/status").json()["active"] is False
        reg_state = json.loads(reg_file.read_text(encoding="utf-8"))
        assert reg_state["production"]["model_id"] == shadow_id
    finally:
        with api._model_lock:
            api._loaded_model = orig_model
            api._active_model_info.clear()
            api._active_model_info.update(orig_info)
        for p in (shadow_zip, shadow_eval):
            if os.path.exists(p):
                os.remove(p)
