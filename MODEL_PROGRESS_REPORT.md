# Model Progress Report: From "Nothing Working" to a Gate-Passing Controller

*Energy RL Controller (MLPOS), 30 Nov – 1 Dec 2026. For the team. Companion to `PROJECT_STATUS_REVIEW.md`.*

---

## 1. Summary

| | Old production model | v2 (100k steps) | **v3 (200k steps)** |
|---|---|---|---|
| Model | `retrained_sac_1795147108` | 5 seeds, best = seed 22 | 5 seeds, **chosen = seed 44** |
| Cost vs no control (lower is better) | 0.690 (cheap only because it never charges the EV) | 0.965 ± 0.015 | **0.850 ± 0.032** |
| Peak vs no control | 0.707 | 1.022 ± 0.025 | 1.029 ± 0.024 |
| EV energy not delivered | **790 kWh** | 0 | **0** |
| Water heater comfort violations | **5,584 °C·h** | 0.06 °C·h | 0.80 °C·h (one seed accounts for most) |
| Safety gate | FAIL | 3 / 5 seeds pass | 3 / 5 seeds pass |

**In one line:** the old model passed the gate only because the evaluator was broken. On real measurements it never charged the EV and badly overheated the water heater. The new model meets every service requirement and cuts cost by about 15%.

All numbers come from the **same fixed evaluator** with the same settings: each asset is run for 4 episodes of 48 hours (seed 123) against an uncontrolled reference. "± " values are the standard deviation over 5 training seeds (11, 22, 33, 44, 55).

---

## 2. What we started with

| Symptom | Cause |
|---|---|
| Every model scored cost 0.40 / peak 0.50 / zero violations and passed the gate (49 of 53 registry entries) | KPI evaluator read data fields the simulators never send, then clamped the results |
| Drift alerts kept promoting "new" models | Retraining invented passing scores when evaluation failed, and promoted without human sign-off. 15 of the "versions" have byte-identical weights (same seed and steps every time). |
| The policy discharged constantly and never charged the EV | Water heater simulator was physically broken (≈20 kW heat loss on a 4 kW heater). Its huge penalties swamped training. |
| Thermal storage was never used | Its reward only charged for charging and never rewarded meeting cooling demand |
| Policies created new overnight peaks | Battery reward had no peak term and paid full price for exported energy |

## 3. What changed, step by step

| # | Change | Effect |
|---|---|---|
| 1 | **Fixed the KPI evaluator.** It now measures cost, peak, comfort and unserved energy against an uncontrolled reference on identical inputs, with no clamping. | The gate tells good and bad models apart. Every old model now fails, which is correct. |
| 2 | **Stopped automatic promotion.** Drift retraining only stages a candidate; a person must approve it via `POST /registry/approve`. Scores must be measured, never filled in. | No more untested models in production. |
| 3 | **Fixed water heater physics.** Heat loss is now W/K × ΔT × 3600 / 1000 kJ, about 2 kWh/day. | A thermostat now holds 55–65 °C. The water heater can be learned. |
| 4 | **Thermal storage reward.** A chiller must meet cooling demand; the storage shifts when that cooling is produced. | Thermal storage saves 3–11%. |
| 5 | **Battery reward.** Imports above 4 kW cost $1/kW; exports earn nothing. | The battery no longer creates new peaks. |
| 6 | **v2 training:** 100k steps × 5 seeds | First gate passes: 3/5, cost −3.5% |
| 7 | **v3 training:** 200k steps, replay buffer 10k → 300k, batch 64 → 256, 5,000 warm-up steps | Cost −15%. The EV starts charging at cheaper hours. |

Changes 3–5 were approved under AGENTS.md §8.1/§8.2. Reward normalisation was also tried and rejected, because it made results worse.

---

## 4. Seed 44 (v3) vs v2 best (seed 22) vs old production

### Per asset (cost / peak vs no control = 1.000)
| Asset | Old production | v2 seed 22 | **v3 seed 44** |
|---|---|---|---|
| Battery | 0.976 / 1.000 | 0.918 / 0.881 | 0.962 / 0.989 |
| EV charger | 0.000 / 0.000 (never charges) | 0.971 / 0.987 | **0.737** / 0.976 |
| Thermal storage | 1.021 / 1.022 | 0.978 / 0.990 | **0.944** / 0.990 |
| Water heater | 14.64 / 6.49 (overheats) | 0.938 / 1.952 | 0.932 / 2.694 |
| **Overall** | 0.690 / 0.707, FAIL | 0.960 / 0.988, PASS | **0.834 / 1.030, PASS** |

### Simulator replays: 10 kWh battery, cost / peak vs no control
| Scenario | Old production | v2 seed 22 | **v3 seed 44** | Rule-based (TOU) |
|---|---|---|---|---|
| Training-distribution day | 0.972 / 1.000 | 0.923 / 0.871 | **0.831** / 1.024 | 0.849 / 1.188 |
| Heatwave evening peak | 0.982 / 1.000 | 0.923 / 1.000 | **0.862** / 1.024 | 0.846 / 1.188 |
| High solar surplus | 0.946 / 1.000 | **0.627** / 0.852 | 0.967 / 1.024 | 0.931 / 1.080 |

Seed 44 **beats the rule-based controller on cost** on the training-distribution day and roughly matches it in the heatwave. Its peak is **14–16% lower** than the rule-based controller's.

### EV overnight session (departs 08:00)
| Charger | Old production | v2 seed 22 | **v3 seed 44** | Rule-based | Plug-and-charge |
|---|---|---|---|---|---|
| Fleet 60 kWh / 7.4 kW (in training set) | **33 kWh unserved**, $0 | 0 unserved, $5.01 | 0 unserved, **$4.22** | 0, $2.59 | 0, $4.61 |
| Unseen 40 kWh / 11 kW (zero-shot) | **22 kWh unserved**, $0 | 0 unserved, $2.06 | 0 unserved, $2.06 | 0, $2.06 | 0, $2.06 |

---

## 5. Why seed 44

- It passes the gate: cost 0.834, peak 1.030, zero discomfort, zero unserved energy.
- It has the largest EV saving (0.737) and good battery results on both the training-distribution day and the heatwave.
- Seed 33 also passes with a lower peak (0.991), but it charged the unseen EV at $5.62, almost 3× the others.
- **Report all 5 seeds, not only seed 44** (AGENTS.md §3.4). Use seed 44 only as the demo model.

## 6. Still open, said honestly

- **Water heater heats in bursts.** Its own peak is about 2.7× the thermostat's. This caused the 2 failing seeds (peak 1.054, comfort 0.15 and 3.9 °C·h). Fixing it needs a peak term in its reward, which needs approval.
- **EV price awareness is partial.** $4.22 vs $2.59 for the rule-based controller.
- **Not tested: H1 across families, H2 (few-shot) and H3 (compatibility predicts transfer).** Our generalist trains on all 4 families, so the unseen 40 kWh EV is a new asset in a family it has seen. The CSVs in `reports/experiments/` (E1–E5) don't come from any trained model and must not be presented (see `PROJECT_STATUS_REVIEW.md`).
- **Nothing is committed yet.** All fixes and models exist only on this laptop.

## 7. Suggested slide wording
> "After fixing our evaluator and simulator, the controller cuts energy cost by **15% ± 3%** across 5 training seeds, with **zero unserved EV energy**. 3 of 5 seeds pass our strict safety gate (cost and peak ≤ 1.05, zero comfort and service violations). On an unseen 40 kWh / 11 kW EV charger it delivers full charge with **no retraining**."

## 8. Reproduce
```bash
python scripts/train_generalist_seeds.py --seed 44 --steps 200000 --tag v3 --buffer 300000 --batch 256 --learning-starts 5000
```
Outputs `models/generalist_v3_s44.zip` and `models/generalist_v3_s44_eval.json`. About 72 minutes per seed with 5 seeds running in parallel on this laptop.
