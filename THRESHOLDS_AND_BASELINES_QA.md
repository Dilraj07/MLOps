# Thresholds, Baselines & Governance — Viva Q&A Reference

> **Purpose:** Quick, plain-English answers for every question a teacher/evaluator might ask about **where thresholds come from**, **what each baseline does**, **how models get approved**, and **which exact file has the code**.

---

## 1. All Thresholds & Safety Limits (Where They Come From & Where They Live)

| Threshold / Limit | Exact Value | Why It Exists (Plain English) | Related Code |
|---|---|---|---|
| **Cost Gate** | `<= 1.05×` (`max_cost_ratio = 1.05`) | Model cannot be more than **5% costlier** than doing nothing (`No control = 1.000×`). | [AGENTS.md](file:///c:/Users/katha/Downloads/MLOps/AGENTS.md) §4.1, [src/registry/gate.py#L26](file:///c:/Users/katha/Downloads/MLOps/src/registry/gate.py#L26) |
| **Peak Gate** | `<= 1.05×` (`max_peak_ratio = 1.05`) | Model cannot spike grid peak power more than **5%** above `No control` (shown as `PASS / FAIL` in UI). | [src/registry/gate.py#L27](file:///c:/Users/katha/Downloads/MLOps/src/registry/gate.py#L27), [static/simulator/js/page_use.js#L329-L337](file:///c:/Users/katha/Downloads/MLOps/static/simulator/js/page_use.js#L329-L337) |
| **Discomfort Penalty Gate** | `= 0.0` (`max_discomfort = 0.0`) | Zero allowable thermal discomfort (building cannot get too hot or too cold). | [src/registry/gate.py#L28](file:///c:/Users/katha/Downloads/MLOps/src/registry/gate.py#L28) |
| **Unserved Energy Gate** | `= 0.0 kWh` (`max_unserved_energy = 0.0`) | Zero allowable EV charging shortfall by morning departure (`08:00`). | [src/registry/gate.py#L29](file:///c:/Users/katha/Downloads/MLOps/src/registry/gate.py#L29) |
| **Battery SOC Bounds** | `10%` Min – `95%` Max | Protects lithium-ion battery health from deep discharge (`<10%`) or overcharge (`>95%`). | `BatteryStorageEnv` in [src/envs/custom_assets.py](file:///c:/Users/katha/Downloads/MLOps/src/envs/custom_assets.py), [src/serving/demo.py#L139](file:///c:/Users/katha/Downloads/MLOps/src/serving/demo.py#L139) |
| **Policy Action Bounds** | `[-1.0, +1.0]` | Normalized command (`-1` = max discharge, `+1` = max charge), then clipped by SOC feasibility before reaching the asset. | [src/serving/api.py](file:///c:/Users/katha/Downloads/MLOps/src/serving/api.py), [src/serving/demo.py#L14](file:///c:/Users/katha/Downloads/MLOps/src/serving/demo.py#L14) |
| **Telemetry Staleness** | `> 300s` (5 minutes) | If sensor data is older than 5 min, `NaN`, or wrong schema, switch to fail-closed fallback RBC immediately. | [src/serving/shadow_mode.py#L43](file:///c:/Users/katha/Downloads/MLOps/src/serving/shadow_mode.py#L43) |
| **Inference Latency SLA** | `< 50 ms` | Real-time edge control budget (our SAC model runs in `~1–3 ms`). | [src/serving/shadow_mode.py#L3](file:///c:/Users/katha/Downloads/MLOps/src/serving/shadow_mode.py#L3) |
| **District Transformer** | Amber `> 85%`, Red `> 100%` of limit (default `55 kW`) | Prevents neighborhood transformer overload during evening demand surges (`17:00–21:00`). | [static/simulator/js/page_use.js#L875-L879](file:///c:/Users/katha/Downloads/MLOps/static/simulator/js/page_use.js#L875-L879) |

---

## 2. How Model Approval Works (`PromotionGate`)

1. A trained candidate model is evaluated on its KPIs (`cost_total`, `daily_peak_average`, `discomfort_cold + discomfort_hot`, `unserved_energy`).
2. `PromotionGate.evaluate_candidate()` in [src/registry/gate.py#L52-L65](file:///c:/Users/katha/Downloads/MLOps/src/registry/gate.py#L52-L65) checks all **4 gates** (`cost <= 1.05`, `peak <= 1.05`, `discomfort == 0`, `unserved == 0`).
3. If **any** threshold fails, a violation is recorded and the model is **blocked from Production** (only safe models are written to `models/registry_state.json` / W&B Model Registry).

---

## 3. All Baselines Explained (What They Actually Do)

| Baseline Name | What It Actually Does | Where It Is Coded |
|---|---|---|
| **No control** (`NoControlAgent`) | Does **nothing** (`action = 0.0` at every hour). Building buys/sells directly from the grid. Sets the **`1.000×`** reference so `Ratio = Controller ÷ NoControl`. | [src/serving/demo.py#L252](file:///c:/Users/katha/Downloads/MLOps/src/serving/demo.py#L252), [src/rle/agents.py#L21-L26](file:///c:/Users/katha/Downloads/MLOps/src/rle/agents.py#L21-L26) |
| **Price rule** (`TimeOfUseRBC` / `tou_rbc`) | Simple `if/else` rule: charge on solar surplus (`+1.0`) or lowest price (`+0.3`), discharge at highest price (`-1.0`). Blind to rebound peaks. | [src/serving/demo.py#L203-L211](file:///c:/Users/katha/Downloads/MLOps/src/serving/demo.py#L203-L211), [src/rle/agents.py#L28-L55](file:///c:/Users/katha/Downloads/MLOps/src/rle/agents.py#L28-L55) |
| **Basic RBC** (`BasicRBC`) | Fixed clock schedule without price awareness. | [src/rle/agents.py](file:///c:/Users/katha/Downloads/MLOps/src/rle/agents.py) |
| **Specialist SAC** (`sac_cz1`) | Default `SAC("MlpPolicy")` trained specifically for one building/environment (empirical upper bound). | [src/rle/run_baselines.py#L115](file:///c:/Users/katha/Downloads/MLOps/src/rle/run_baselines.py#L115), [src/serving/model_intelligence.py#L185](file:///c:/Users/katha/Downloads/MLOps/src/serving/model_intelligence.py#L185) |
| **Fail-Closed Fallback RBC** (`RuleBasedFallbackController`) | Emergency zero-risk controller triggered automatically if live sensors send `NaN` or go stale (`>300s`). | [src/serving/shadow_mode.py#L40-L60](file:///c:/Users/katha/Downloads/MLOps/src/serving/shadow_mode.py#L40-L60) |

---

## 4. Where 24h Scenario Inputs & Device Ratings Come From

- **Tariffs (`$/kWh`), Building Load & Solar PV:** Deterministic synthetic 24h curves defined in `_tou_price()`, `_solar_kw()`, `_env_load()`, and `_build_scenarios()` in [src/serving/demo.py#L58-L106](file:///c:/Users/katha/Downloads/MLOps/src/serving/demo.py#L58-L106).
- **Device Physical Specs (`10 kWh / 5 kW / 92%` efficiency, etc.):** Loaded from YAML files in `configs/descriptors/` (e.g. [residential_battery_10kwh.yaml](file:///c:/Users/katha/Downloads/MLOps/configs/descriptors/residential_battery_10kwh.yaml)) and validated by `AssetDescriptor` in [src/assets/schema.py](file:///c:/Users/katha/Downloads/MLOps/src/assets/schema.py).
- **5-Dimension Compatibility (`direct_transfer`, `adapter_based_transfer`, `few_shot_adaptation`, `rejected`):** Scored in [src/compatibility/checker.py#L15-L47](file:///c:/Users/katha/Downloads/MLOps/src/compatibility/checker.py#L15-L47) across observation space, action space, dynamics, constraints, and response timescale.

---

## 5. Likely Teacher Questions & Short Answers

- **Q: *"Why `1.05×` (5% tolerance) instead of `1.00×`?"***
  **A:** On unseen devices zero-shot, a model shouldn't be rejected for a tiny 1–4% variance as long as it has **0 safety/comfort violations**. Allowing `<= 1.05×` prevents false rejections while still blocking big cost or grid-peak spikes (like `Price rule`'s `1.188×` peak).
- **Q: *"What if your AI model outputs an unsafe action?"***
  **A:** It cannot reach the asset. Both `POST /predict` and `BatteryStorageEnv` pass every action through the `[-1, 1]` clamp and physical SOC feasibility projection (`10%–95%`), guaranteeing `0 Violations`.
- **Q: *"What happens if live sensor data breaks or lags?"***
  **A:** `ShadowMode` checks for `NaN` values and `> 300s` stale timestamps and immediately switches to `RuleBasedFallbackController` (fail-closed) so the asset stays safe.
- **Q: *"Why does `No control` equal `1.000`?"***
  **A:** It represents the building with no battery optimization (`action = 0.0`). Dividing every controller's cost and peak by `No control` normalizes results across different days and device sizes.
