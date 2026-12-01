# Drift Lab: How Drift Is Induced, Detected and Acted On

*Code: `src/monitor/drift_lab.py` · API: `/demo/drift/*` · Dashboard: `/sim#drift` · Grafana: row "Drift Lab"*

## 1. The idea in one paragraph

A model is trained on one set of conditions. When the conditions it sees in operation move away from those, its decisions can stop being good, and that is **drift**. The drift lab lets you cause a specific drift on purpose, then checks whether the monitoring catches it **without being told which drift you chose**, and recommends what to do. You can also choose **No drift**, which shows what a healthy, stable result looks like.

## 2. What is monitored: six telemetry features

One row per hour. Every feature comes from the same formulas the training simulators use (`src/envs/custom_assets.py`), so the reference really is "the conditions the model was trained on".

| Feature | Unit | How it is generated | Physical range used for data-quality checks |
|---|---|---|---|
| Outdoor temperature | °C | 22 + 8·sin(π(h−8)/12) + noise (σ = 1.5) — `ThermalStorageEnv` | −30 to 50 |
| Cooling demand | kW thermal | 1.8 kW per °C above 22 °C + noise — `ThermalStorageEnv` | 0 to 60 |
| Building load | kW | 2.5 + 1.5·sin(πh/12) + noise, plus 0.15 kW per °C above 24 °C — `BatteryStorageEnv` | 0 to 50 |
| Rooftop solar | kW | 6 kW array, bell curve 06:00–18:00 × daily cloud factor 0.7–1.0 | 0 to 20 |
| Electricity price | $/kWh | Time-of-use: 0.28 (06–09, 17–21), 0.14 (10–16), 0.07 (night) — `BatteryStorageEnv` | 0 to 1 |
| EV arrival state of charge | fraction | Uniform 0.20–0.40 — `EVChargingEnv` | 0 to 1 |

## 3. The two windows

| Window | Size | How it is built |
|---|---|---|
| **Reference** | 14 days = 336 hourly rows | Clean telemetry, fixed seed 0. Built once and never changes. |
| **Monitoring window** | 7 days = 168 hourly rows | Fresh clean telemetry for the chosen seed; then a share of its rows is replaced by drifted rows. |

**Severity** = the share of the window that is drifted (0–100%). At 0% the window is just clean data from a different day, so it should come out stable. **Seed** picks which week of clean data and which rows get drifted, so a run can be repeated exactly.

## 4. The six modes: what each one changes

| Mode | What it simulates | Parameters changed | Real-world cause | Expected detection |
|---|---|---|---|---|
| **No drift** | Normal operation | none | Nothing changed | Stable |
| **Heatwave** | Unusually hot days | Temperature +8 °C; cooling demand recomputed (+14 kW thermal at the same hour); load gets the extra AC share | Seasonal heat, climate anomaly, hotter site | Temperature, cooling and load drift together |
| **Winter** | Cold, short days | Temperature −12 °C; solar × 0.35; cooling ≈ 0; load gets electric heating (0.2 kW per °C below 16 °C) | Season change | Four weather features drift; the policy's cost gets worse |
| **Tariff change** | New utility tariff | Peak 0.28 → 0.42 $/kWh and moved to 14:00–19:00; off-peak 0.07 → 0.05; mid-day 0.14 → 0.11 | New contract or regulator tariff | Only price drifts |
| **Sensor fault** | Broken data pipeline | Temperature sent in °F instead of °C; solar sensor stuck at 0 | Gateway unit setting, failed pyranometer | Impossible values and stuck readings |
| **Unseen EV fleet** | New vehicles arriving nearly empty | EV arrival SOC 0.20–0.40 → 0.02–0.12 | A new customer (e.g. delivery vans) | Only the EV feature drifts |

Derived features are recomputed with the same physics after the change (a heatwave raises cooling demand and load, it doesn't just shift temperature). This keeps the drifted data physically consistent.

## 5. How detection works (it never sees the mode)

`detect(reference, window)` receives only the two data tables. Four independent checks:

| Check | What it measures | Rule |
|---|---|---|
| **1. Per-feature KS test** | Whether a feature's distribution changed (two-sample Kolmogorov–Smirnov) | p < 0.05 / 6 (Bonferroni, because six features are tested at once) |
| **   PSI** | How large the change is (Population Stability Index on reference-quantile bins) | < 0.10 none · 0.10–0.25 moderate · ≥ 0.25 major |
| | A feature is **drifted** only if both hold | KS significant **and** PSI ≥ 0.10 |
| **2. Feature drift share** | How many features drifted | Alarm at ≥ 2 of 6 |
| **3. Reference-vs-window classifier** | Can a model tell the two windows apart? (logistic regression, 5-fold cross-validated ROC-AUC). 0.5 = indistinguishable | Warning ≥ 0.60 · alarm ≥ 0.70 |
| **4. Data quality** | Values outside physical ranges; solar stuck at 0 in daylight | Alarm at ≥ 5% impossible values or ≥ 25% more stuck daytime readings |
| **5. Policy impact** | The Production policy (`generalist_v3_s44`) runs the 10 kWh battery on the average day of each window; cost vs no control is compared | Alarm if the window's cost ratio is worse than the reference's by > 0.05 |

| **6. Evidently** (independent library) | Evidently's `DataDriftPreset` runs on the same two windows and picks its own test per column (K-S p-value for numeric columns, chi-square for the few-valued price) | Dataset drift when ≥ 50% of columns drift (Evidently's default) |

Evidently is a second, independent opinion from a standard open-source tool. In every mode it flags **exactly the same columns** as our KS + PSI check; this is also asserted by a test (`tests/test_drift_lab.py::test_evidently_agrees_with_our_feature_flags`). Its full HTML report for the latest run opens from the dashboard ("Open Evidently report") or at `/demo/drift/evidently-report`, and is saved to `reports/drift/evidently_latest.html`.

**Verdict:** **Drift** if any alarm fires (2–6); **Warning** if some feature drifted or AUC ≥ 0.60 without an alarm; otherwise **Stable**.

## 6. What it recommends, and why not always "retrain"

The action is chosen from the *signature* of the drift, not the mode name:

| Signature | Action | Reason |
|---|---|---|
| Nothing drifted | **Keep serving** | Random variation only |
| Impossible or stuck values | **Fix the data pipeline, do not retrain** | Retraining on broken sensor data teaches wrong physics |
| Only the EV feature | **Check compatibility before serving** | A new asset population; run the compatibility check and a zero-shot replay |
| Only the price | **Re-evaluate** (or **retrain** if policy cost got worse) | Physics unchanged; the learned charge timing may no longer pay off |
| Weather features | **Watch** (or **retrain** if policy cost got worse) | Real change in conditions; retrain only if the policy actually suffers |

Retraining never happens automatically. A person decides, and a retrained model still has to pass the safety gate.

## 7. Observed results (seeds 42 and 7, severity 60%, Production model `generalist_v3_s44`)

| Injected | Verdict | Drifted features | AUC | Policy cost change | Action |
|---|---|---|---|---|---|
| No drift | stable | none | 0.36–0.43 | −0.02 to −0.01 | keep serving |
| Heatwave | drift | temperature, cooling, load | 0.77–0.79 | −0.03 to −0.01 | watch |
| Winter | drift | temperature, cooling, load, solar | 0.77–0.80 | **+0.064** | **retrain** |
| Tariff change | warning | price | 0.37–0.46 | +0.04 to +0.05 | re-evaluate |
| Sensor fault | drift | temperature, solar | 0.77–0.78 | (ignored: data invalid) | **fix pipeline** |
| Unseen EV fleet | drift | EV arrival SOC | 0.79–0.81 | −0.02 to −0.01 | check compatibility |

Things worth explaining:
- **Heatwave vs winter:** both are weather drift, but only winter makes the policy measurably worse (+6%), so only winter recommends retraining. That is the point of the policy-impact check.
- **Tariff change gives "warning", not "drift":** the classifier can't separate the windows because prices take only a few fixed values per hour, but the KS + PSI test catches it, and the policy's cost rises by 4–5%, just under the 5% alarm.
- **Sensor fault:** the policy cost even looks *better* (solar reads as zero, so the profile changes). That is why data-quality checks come first: numbers from broken sensors can't be trusted either way.

## 8. Where to see it

| Place | What you see |
|---|---|
| Dashboard `/sim#drift` | Pick a mode, severity and seed → verdict, recommended action, the four signals, per-feature table (click a row for its histogram vs reference), and "What was injected" (ground truth) |
| Dashboard summary table | Latest run of every mode side by side |
| Grafana, row "Drift Lab" | Verdict (stable/warning/drift), injected mode, PSI per feature over time, drift share and AUC, policy cost reference vs window, flagged features |
| Evidently HTML report | `/demo/drift/evidently-report` (latest run), saved at `reports/drift/evidently_latest.html` |
| Prometheus metrics | `drift_lab_status`, `drift_lab_evidently_drift_share`, `drift_lab_drift_share`, `drift_lab_domain_auc`, `drift_lab_severity`, `drift_lab_feature_psi{feature}`, `drift_lab_feature_ks_stat{feature}`, `drift_lab_feature_drifted{feature}`, `drift_lab_policy_cost_ratio{window}`, `drift_lab_injected{mode}`, `drift_lab_runs_total{mode,status}` (labels are bounded: 6 features, 6 modes, 3 statuses) |
| History file | `logs/drift_lab.jsonl` (one line per run) |

## 9. Suggested demo script

1. **No drift**, 60% → *Stable*, all features green, AUC ≈ 0.4. "This is what healthy looks like."
2. **Heatwave**, 60% → *Drift* on three weather features, but the action is *watch*: the policy still copes.
3. **Winter**, 60% → *Drift*, and policy cost +6% → *retrain*.
4. **Sensor fault** → *Fix the pipeline, do not retrain*. Click the temperature row: the window's histogram sits around 70–90 (°F).
5. **Unseen EV fleet** → only one feature moves, but the classifier still separates the windows (AUC ≈ 0.8) → *check compatibility*.
6. Switch to Grafana: every run appears in the "Drift Lab" row.

## 10. Limits

- The telemetry is generated from the simulators' formulas, not recorded from a real site.
- Policy impact uses one 10 kWh battery on the window's average day; it doesn't cover the EV, thermal or water-heater assets.
- The older live monitor (`/monitor/drift/*`, Grafana row "Automated Drift Monitoring") still takes its baseline from the first live requests and can raise false alarms. The drift lab does not depend on it.
