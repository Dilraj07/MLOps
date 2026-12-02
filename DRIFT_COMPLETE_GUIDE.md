# Drift Detection & Closed-Loop Response — Complete Guide

> **In one sentence:** **Drift** happens when real-world weather, electricity prices, building loads, or sensor data shift away from what the AI model was trained on — our system **detects** this statistically, **alerts** operators, **retrains a candidate safely in the background**, and **never auto-promotes** without passing safety gates and human approval.

---

## 1. What Is Drift? (Plain English)

- **Data / Feature Drift (Covariate Shift):** Input distributions change over time (e.g., an unusual heatwave raises outdoor temperature `+8 °C` and cooling load, or a utility changes electricity tariffs).
- **Data Quality / Sensor Drift:** Missing values (`NaN`), stale timestamps (`> 300s`), or out-of-bounds readings from broken smart meters.
- **Why it matters:** An RL controller trained on normal weather/prices can make worse economic or peak decisions when site conditions shift — even though our **Safety Projection** still blocks physical violations.

---

## 2. How Drift Is Implemented in Our Project (3 Layers)

### Layer A — Statistical & Evidently Detectors ([src/monitor/detectors.py](file:///c:/Users/katha/Downloads/MLOps/src/monitor/detectors.py))
- **`DriftMonitor`** (uses **Evidently** `DataDriftPreset` & `DataQualityPreset`): compares a reference dataset against current data column-by-column and exports HTML reports.
- **KS Test (`compute_ks_test` / `scipy.stats.ks_2samp`):** Checks if the cumulative distribution of a feature shifted (`p-value < ks_alpha`, default **`0.05`**).
- **PSI (`compute_psi`, Population Stability Index):** Measures how much a feature's histogram shifted across bins:
  - `PSI < 0.10`: No significant shift
  - `0.10 <= PSI < 0.20`: Moderate shift (warning)
  - **`PSI >= 0.20`**: Significant drift (**triggers drift alert**)

### Layer B — Live Sliding-Window Traffic Monitor ([src/monitor/continuous_monitor.py](file:///c:/Users/katha/Downloads/MLOps/src/monitor/continuous_monitor.py))
- **`LiveTrafficDriftMonitor`** watches live `POST /predict` traffic in a thread-safe sliding window:
  - `window_size = 200` recent observations
  - `min_samples = 20` minimum samples before running tests
  - `psi_threshold = 0.20`
  - `ks_alpha = 0.05`
  - Exports live Prometheus metrics: `continuous_drift_detected` (`0` or `1`) and `drift_score_psi{feature=...}`.
  - Note: Does **not** self-poison the baseline (`auto_baseline_from_live = False` in production), so gradual drift cannot sneak past unnoticed.

### Layer C — Drift Lab & Interactive Simulator ([src/monitor/drift_lab.py](file:///c:/Users/katha/Downloads/MLOps/src/monitor/drift_lab.py))
- Compares a **14-day reference window** (`REFERENCE_DAYS = 14`) against a **7-day monitoring window** (`WINDOW_DAYS = 7`) across **6 real site telemetry features**:
  1. `outdoor_temp_c` (°C)
  2. `cooling_demand_kw` (kW thermal)
  3. `building_load_kw` (kW)
  4. `solar_kw` (kW)
  5. `price_usd_kwh` ($/kWh)
  6. `ev_arrival_soc` (fraction)
- **4 independent signals computed by `detect()`** (without being told what drift was injected):
  1. Per-feature **KS test + PSI**
  2. **Data quality checks** (NaNs, out-of-bounds)
  3. **Adversarial classifier AUC** (`LogisticRegression` trying to tell reference vs. window apart — AUC near `0.50` = no drift; near `1.00` = strong drift)
  4. **Production policy cost impact** on the drifted window
- Also generates an **Evidently HTML report** (`reports/drift/evidently_latest.html`, dataset drift when `>= 50%` of columns drift: `EVIDENTLY_DATASET_SHARE = 0.5`).

---

## 3. What Happens Once Drift Is Detected? (Closed-Loop Pipeline)

When drift is detected (by `LiveTrafficDriftMonitor`, `Drift Lab`, or an **Alertmanager webhook**):

1. **Prometheus + Alertmanager Alerting:** `continuous_drift_detected` flips to `1` and fires a drift alert (`POST /alerts/webhook` or `POST /drift/alert`).
2. **Incident Audit Trail Logged:** The drift event, drifted features, PSI/KS scores, and timestamp are recorded persistently (`logs/drift_lab.jsonl` / `logs/governance.db`).
3. **Fail-Safe Continues Protecting Live Assets:** Live `/predict` traffic keeps passing through the **[-1, 1] + SOC Safety Projection**, and if sensors are corrupted/`NaN`/stale (`> 300s`), `RuleBasedFallbackController` ([src/serving/shadow_mode.py#L40-L60](file:///c:/Users/katha/Downloads/MLOps/src/serving/shadow_mode.py#L40-L60)) takes over immediately.
4. **Background Retraining Triggered (`execute_autonomous_retrain`):** ([src/serving/api.py#L140-L231](file:///c:/Users/katha/Downloads/MLOps/src/serving/api.py#L140-L231))
   - Acquires `_retrain_lock` so two retrains never collide (`RETRAIN_ALREADY_IN_PROGRESS` if already running).
   - Trains a new candidate model (`retrained_sac_<timestamp>`) via `train_and_save_generalist()`.
5. **Automated Gate Check (`PromotionGate`) — NEVER Auto-Promotes:**
   - Evaluates the new candidate against `max_cost_ratio <= 1.05`, `max_peak_ratio <= 1.05`, `discomfort == 0`, `unserved_energy == 0` ([src/registry/gate.py](file:///c:/Users/katha/Downloads/MLOps/src/registry/gate.py)).
   - **If it fails:** Status = `RETRAIN_REJECTED_BY_GATE` or `RETRAIN_EVALUATION_FAILED`. Production model stays untouched.
   - **If it passes:** Status = **`RETRAIN_PENDING_APPROVAL`**. The candidate is **staged** for a human operator to review and approve in **Governance** (or rollback anytime via `/rollback`).

---

## 4. Proofs (How to Prove Drift Works Live in Front of Your Teacher)

### Proof 1 — Interactive UI Proof (**Drift & Data Monitoring** page)
1. Open **Drift & Data Monitoring** (`/app/drift`) in the sidebar.
2. In **Controlled Drift Lab**, select a **Drift Scenario** (e.g., **`Heatwave`** or **`Tariff shock`**), adjust **Severity**, and click **Run Drift Detection** (`detect()` does **not** receive the mode name — blind detection):
   - Watch the status badge flip from `STABLE` → `DRIFT`.
   - Point to the **5 Signal Cards** (`Evidently DataDrift`, `Feature Drift`, `Window vs Ref AUC`, `Data Quality`, `Policy Cost Impact`), the **Per-Feature KS & PSI** table, the **Reference vs Monitoring Window** histogram, and the **Evidently Report ↗** link.
3. Show that **Production Model** was **NOT** blindly overwritten — any triggered retrain goes to `RETRAIN_PENDING_APPROVAL` in **Governance** (`/app/govern`).

### Proof 2 — Automated Test Suite Proof (Verified with `pytest`)
All drift components have automated tests you can run live in terminal:
```powershell
C:\Users\katha\Desktop\MLOPs\.venv\python.exe -m pytest tests/test_monitor.py tests/test_drift_lab.py tests/test_closed_loop.py tests/test_alerting.py -v
```
- `tests/test_monitor.py` — proves KS-test & PSI detect injected drift accurately.
- `tests/test_drift_lab.py` — proves blind detection across modes (`none`, `heatwave`, etc.) + Evidently report generation.
- `tests/test_closed_loop.py` — proves live buffer never self-poisons baseline, drift triggers retraining, failed candidates are rejected, and passing candidates are **staged without auto-promoting**.
- `tests/test_alerting.py` — proves Alertmanager firing webhook triggers closed-loop retrain while resolved webhook does not.

---

## 5. UI Navigation & Every Card Explained (`/app/drift`)

**Where to find it:** Left sidebar → **Drift & Data Monitoring** (`/app/drift`, coded in [static/simulator/js/page_drift.js](file:///c:/Users/katha/Downloads/MLOps/static/simulator/js/page_drift.js)).

### Card 1: `Controlled Drift Lab`
*Tests blind drift detection by comparing a 7-day monitoring window (`168` hourly rows) against a 14-day reference window (`336` hourly rows) via `POST /demo/drift/run`.*
- **Controls Bar:**
  - **Drift Scenario:** `No drift`, `Heatwave`, etc. (from `GET /demo/drift/catalogue`).
  - **Severity (`0%–100%`, default `60%`):** Share of monitoring-window rows replaced by drifted data.
  - **Seed (`default 42`):** Random seed for reproducibility.
  - **`Run Drift Detection` button:** Runs `detect()` **without** passing the scenario name.
- **Output Header:** Shows overall badge (`STABLE`, `WARNING`, or `DRIFT`), row counts, and a **Recommended Action** banner (e.g., `monitor_only`, `trigger_retrain`).
- **The 5 Signal Cards (`signals-5`):**
  1. **`Evidently DataDrift`:** How many of the 6 columns drifted according to Evidently (`drift at >= 50%`).
  2. **`Feature Drift`:** How many of 6 features failed KS/PSI (`alarm at >= N of 6`).
  3. **`Window vs Ref AUC`:** Classifier AUC trying to distinguish monitoring window from reference (`0.50` = identical; higher = easier to tell apart / drifted).
  4. **`Data Quality`:** Flags out-of-range values or stuck/frozen sensors.
  5. **`Policy Cost Impact`:** Shows how much the Production RL policy's cost changed on the drifted window.
- **`Per-Feature KS & PSI` Table + `Evidently Report ↗` Link:**
  - Columns: `Feature`, `Ref Mean`, `Win Mean`, `KS p` (`< 0.05` = distribution shifted), `PSI` (`>= 0.20` = drifted), `Verdict`.
  - Clicking **any row** updates the **Reference (dark) vs Monitoring Window (amber) Histogram** on the right.
  - Clicking **`Evidently Report ↗`** opens the full interactive HTML report (`/demo/drift/evidently-report`).
- **`Injected Ground Truth` (collapsible):** Reveals what was actually injected so your teacher can verify the detector caught it blindly.

### Card 3 (Bottom Left): `Drift Lab Run History`
- Lists recent Drift Lab runs (`Mode`, `Severity`, `Status`, `AUC`, `Action`) loaded from `GET /demo/drift/history`.

### Card 4 (Bottom Right): `Drift Alert Incidents`
- Audit log of real closed-loop drift incidents (`Time`, `Source`, `Severity`, `Action Taken`) from `GET /alerts/drift/history` (visible to **Auditor** or **Approver** roles).

