# Project Status Review: What Is Actually Wrong, End to End

*Energy RL Controller (MLPOS), review of 30 Nov 2026. For the team, before the presentation.*

---

## 1. Summary

- **The platform around the model works.** API, safety fallbacks, monitoring, CI and the test suite (118 tests) are in good shape.
- **The RL controller itself does not work yet.** No model we have, including the one marked "production", saves money, protects peaks or meets service needs when measured properly.
- **We didn't notice because our measuring tool was broken.** The KPI evaluator gave every model the same perfect scores (cost 0.40, peak 0.50, zero violations), so every model passed the safety gate and was promoted. 49 of the 53 entries in `models/registry_state.json` carry these fake values.
- **The model couldn't learn because one simulator was broken and two rewards were badly designed.** The water heater simulator had a unit error that made it impossible to control, and its huge penalties drowned out everything else the shared policy was trying to learn.
- **This is recoverable.** After fixing the water heater and evaluator, a test training run learned properly again: zero unserved EV energy, zero water heater discomfort, and thermal storage shifting load. Two reward fixes and a proper 5-seed training run remain.

---

## 2. How the system is supposed to work

```
Simulated assets (battery, EV charger, thermal storage, water heater)
        |  observation = 9 asset-descriptor numbers + asset state
        v
One shared SAC policy (the "generalist")
        |  action in [-1, 1]
        v
Safety layer (clamp + state-of-charge limits) --> simulated asset
        |
        v
KPI evaluator --> promotion gate (cost <= 1.05, peak <= 1.05,
                  discomfort = 0, unserved = 0) --> registry --> serving API
```

The chain is only as strong as its weakest link. Three links were broken.

---

## 3. The problems, in the order they cause each other

### Problem 1: the water heater simulator could not be controlled (fixed)
- **Where:** `WaterHeaterEnv` in `src/envs/custom_assets.py`.
- **Bug:** heat loss used `0.5 x temp_difference x 3600` without converting watts to kilojoules. That is about **20 kW of heat loss** on a **4 kW heater**.
- **Effect:** the water fell to 10 C every other hour whatever the controller did. Rewards were about -52 to -68 per step, while the battery's were about 0.07, roughly **1000 times larger**.
- **Why it matters:** all four assets share one neural network. The water heater's huge, uncontrollable penalties dominated training, and the network never learned time-of-day or price signals for the other assets.
- **Fix (applied):** loss = `UA [W/K] x temp_difference x 3600 / 1000` with UA = 2.0 W/K, about 2 kWh/day for a 200 L tank. A simple thermostat now keeps the water at 55-65 C 100% of the time using about 4 kWh/day.

### Problem 2: the thermal storage reward teaches "never charge" (not fixed yet)
- **Where:** `ThermalStorageEnv`.
- **Bug:** the building's cooling demand is calculated but never used. The reward only charges for the electricity used to charge the storage. Discharging earns nothing.
- **Effect:** the best strategy is to never charge. The network learned to push actions negative, and that bias leaked into the other assets. It's a major reason the EV charger learned never to charge.
- **Proposed fix:** a chiller must meet the cooling demand every hour; the storage only changes when that cooling is produced. Charging at night ($0.08) and discharging in the afternoon ($0.30) then saves money.

### Problem 3: the battery reward ignores peaks and pays for exports (not fixed yet)
- **Where:** `BatteryStorageEnv`.
- **Bug A:** there is no peak term, so charging at full power overnight costs nothing extra. Test policies created new peaks 1.4-1.7 times the no-control peak.
- **Bug B:** exported energy (battery discharging more than the building uses) earns the full electricity price in the reward. The evaluator and the real tariff pay nothing for it.
- **Proposed fix:** cost only counts grid imports, plus a penalty of $1 per kW above a 4 kW threshold, which is the building's normal peak.

### Problem 4: the KPI evaluator measured nothing (fixed)
- **Where:** `evaluate_generalist_kpis` in `src/training/train_generalist_runner.py`.
- **Bug:** it read data fields the simulators never send, so it fell back to the size of the action and zeros. It then clamped the results to cost 0.40-1.02 and peak 0.50-1.02.
- **Effect:** a policy that does nothing and a policy that runs at full power both scored cost 0.40, peak 0.50, zero violations. **Every model passed the safety gate.**
- **Fix (applied):** the evaluator now runs each asset with the policy and with an uncontrolled reference on identical inputs. It reports real cost and peak ratios, water heater degree-hours and unserved EV kWh, with no clamping and with a per-asset breakdown.

### Problem 5: drift retraining promoted models automatically, with invented scores (fixed)
- **Where:** `execute_autonomous_retrain` in `src/serving/api.py`.
- **Bugs:** if evaluation failed, the code filled in passing numbers (cost 0.95, peak 0.92). Any drift alert could then put a model into production with no human sign-off, against our own AGENTS.md rules.
- **Fix (applied):** the scores must come from a real evaluation, otherwise the candidate is rejected. Candidates that pass are only staged as `PENDING_APPROVAL`, and a person promotes them with `POST /registry/approve`.

### Problem 6: smaller issues
- **Shadow mode doesn't run the RL model.** `ShadowModeGateway` is created without a policy, so it uses a built-in price rule. It demonstrates the fallbacks, not live RL inference.
- **The new `/sim` route could stop the API from starting** on a fresh clone if `static/` was missing. Fixed.
- **Tests wrote into the real registry file**, which polluted `models/registry_state.json`. Fixed.

---

## 4. Evidence

### The old evaluator vs the fixed one
| Policy | Old evaluator | Fixed evaluator |
|---|---|---|
| Never acts | cost 0.40, peak 0.50, PASS | 191 kWh EV unserved, FAIL |
| Always full power | cost 0.40, peak 0.50, PASS | cost 1.07, peak 1.27, FAIL |
| Current production model | cost 0.40, peak 0.50, PASS | 191 kWh unserved, 1,353 C·h too hot, FAIL |

### Test training runs after the fixes
All runs: 30,000 steps, one seed, done on copies of the code. Ratios are vs no control (1.00 = same as doing nothing; lower is better).

| Run | Cost | Peak | Water heater discomfort | EV unserved | Gate |
|---|---|---|---|---|---|
| Old production model | 0.61 | 0.61 | 1,353 C·h | 191 kWh | FAIL |
| Water heater fixed only | 0.93 | 1.11 | 4.6 C·h | 7.6 kWh | FAIL |
| + thermal and battery reward fixes | 1.00 | 1.0496 | 0 | 0 | PASS (barely, one seed) |
| + reward normalisation | 1.02-1.05 | 1.09-1.15 | 4-8 C·h | 0 | FAIL (dropped) |

The old model's low cost isn't a good result: it never charges the EV or heats the water.

Per asset, in the run that passed:
- Thermal storage now saves money: cost 0.95.
- The EV is always fully charged, including an unseen 40 kWh / 11 kW charger with no retraining. But it charges immediately at full power, at about twice the rule-based controller's cost.
- **The battery is still worse than doing nothing** (cost 1.04, peak 1.10). The gate passed only because other assets made up for it on the total.

---

## 5. Numbers we must not use

- "Production cost ratio 0.40 with zero discomfort and unserved energy" (in `PRESENTATION_CHEATSHEET.md` and the registry). This came from the broken evaluator.
- "The production model passed the safety gate." It doesn't when measured properly.
- "Shadow mode runs the RL policy in real time." It runs a fixed price rule.
- Anything in `reports/experiments/` (E2-E5) **until it is re-checked**. These haven't been audited yet, and may or may not depend on the broken evaluator.

## 6. What does work and can be shown

- The FastAPI serving layer, with safe action clamping and a fail-closed fallback for NaN and stale (>300 s) sensor data. Both were tested live.
- Prometheus metrics, CI and 118 automated tests.
- The compatibility assessment (5-dimension score and verdict) for new assets.
- The district feeder coordinator, which keeps transformer load at its limit (83 kW uncoordinated vs 55 kW coordinated in the evening-surge scenario).
- The presentation simulator at `http://localhost:8000/sim`, which shows real, unfiltered results.
- The governance story: we found the evaluation was broken, fixed it, and the gate now rejects bad models.

---

## 7. Plan

| Step | Status | Time |
|---|---|---|
| Fix the KPI evaluator | Done | - |
| Fix water heater physics | Done | - |
| Stop drift retraining from promoting automatically or inventing scores | Done | - |
| Thermal storage and battery reward fixes | Needs team approval (AGENTS.md §8.2) | minutes |
| Train 100k steps x 5 seeds (11, 22, 33, 44, 55) | After approval | about 2 hours on a laptop, or on Kaggle |
| Re-check `reports/experiments/` E2-E5 with the fixed evaluator | To do | not sized yet |
| Mark old registry entries as unmeasured | To do | minutes |
| Consider per-asset checks in the gate so one bad asset can't hide behind others | Proposal | small |

## 8. What to expect from the retraining

- **Likely:** zero water heater discomfort and zero unserved EV energy, and thermal storage saving money. All three already happened in the test run.
- **Uncertain:** the battery. With the peak penalty, it hasn't yet beaten doing nothing. Training 3x longer gives it more practice, and an earlier battery-only run did learn to buy cheap and sell expensive. Whether it learns that while also respecting the peak limit is the open question.
- **Unlikely in this round:** beating the rule-based controller on cost for every asset. The EV policy doesn't yet respond to prices at all.
- **Passing the gate on all 5 seeds is not guaranteed.** If it fails, the fixed evaluator will show exactly which asset fails and why. That's still useful material for the presentation.

## 9. Files changed in this review (not committed yet)
- `src/training/train_generalist_runner.py`: new evaluator.
- `src/envs/custom_assets.py`: water heater units fix, plus extra diagnostic data from the water heater.
- `src/serving/api.py`, `src/registry/gate.py`: staged human approval, the `/static` and `/sim` guard, and the simulator routes.
- `src/serving/demo.py`, `src/serving/demo_routes.py`, `static/simulator/`: the presentation simulator.
- New tests: `tests/test_kpi_evaluator.py`, `tests/test_demo.py`, and additions to the existing test files.
- `docs/IMPLEMENTATION_LOGS.md` section 7 records the corrections.
