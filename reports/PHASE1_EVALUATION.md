# Phase 1 – Initial Evaluation (auto-generated)
- **Generated:** 2026-10-13 23:16 · **Git Commit:** `144c619`
- **Environment:** Python 3.11, CityLearn 3.0.2, Stable-Baselines3 2.0.0, MLflow

KPIs are CityLearn ratios versus the no-control run on the same held-out test window: **1.0 = no control, lower is better, >1.0 is worse**.
Thermal discomfort and unserved energy are absolute penalties (0 = no violation).
Rule-based agents and SAC are evaluated on the exact same test window; SAC trains solely on the earlier train window.

## ev_2022
| agent | seeds | cost | carbon | daily peak | all-time peak | 1-load factor | cold disc. | hot disc. | unserved |
|---|---|---|---|---|---|---|---|---|---|
| no_control | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| tou_rbc | 1 | 1.478 | 1.284 | 1.430 | 1.407 | 1.000 | 0.000 | 0.000 | 0.000 |

## hvac_cz1
| agent | seeds | cost | carbon | daily peak | all-time peak | 1-load factor | cold disc. | hot disc. | unserved |
|---|---|---|---|---|---|---|---|---|---|
| no_control | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| basic_rbc | 1 | 1.000 | 1.016 | 1.063 | 0.822 | 1.000 | 0.000 | 0.000 | 0.000 |
| tou_rbc | 1 | 1.000 | 1.011 | 1.358 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| forecast_driven | 1 | 1.000 | 1.026 | 1.106 | 1.085 | 1.000 | 0.000 | 0.000 | 0.000 |
| sac | 1 | 1.000 | 1.000 | 0.998 | 0.998 | 1.000 | 0.000 | 0.000 | 0.000 |

## hvac_cz2
| agent | seeds | cost | carbon | daily peak | all-time peak | 1-load factor | cold disc. | hot disc. | unserved |
|---|---|---|---|---|---|---|---|---|---|
| no_control | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| basic_rbc | 1 | 1.000 | 1.049 | 1.091 | 0.931 | 1.000 | 0.000 | 0.000 | 0.000 |
| tou_rbc | 1 | 1.000 | 1.043 | 1.328 | 1.033 | 1.000 | 0.000 | 0.000 | 0.000 |

## hvac_cz3
| agent | seeds | cost | carbon | daily peak | all-time peak | 1-load factor | cold disc. | hot disc. | unserved |
|---|---|---|---|---|---|---|---|---|---|
| no_control | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| basic_rbc | 1 | 1.000 | 1.029 | 1.071 | 1.013 | 1.000 | 0.000 | 0.000 | 0.000 |
| tou_rbc | 1 | 1.000 | 1.028 | 1.337 | 1.011 | 1.000 | 0.000 | 0.000 | 0.000 |

## hvac_cz4
| agent | seeds | cost | carbon | daily peak | all-time peak | 1-load factor | cold disc. | hot disc. | unserved |
|---|---|---|---|---|---|---|---|---|---|
| no_control | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| basic_rbc | 1 | 1.000 | 1.060 | 1.124 | 0.917 | 1.000 | 0.000 | 0.000 | 0.000 |
| tou_rbc | 1 | 1.000 | 1.065 | 1.371 | 1.098 | 1.000 | 0.000 | 0.000 | 0.000 |

## smoke_2023
| agent | seeds | cost | carbon | daily peak | all-time peak | 1-load factor | cold disc. | hot disc. | unserved |
|---|---|---|---|---|---|---|---|---|---|
| no_control | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| basic_rbc | 1 | 1.577 | 1.607 | 1.217 | 1.089 | 1.000 | 0.000 | 0.000 | 0.000 |
| tou_rbc | 1 | 0.503 | 0.533 | 0.688 | 0.790 | 1.000 | 0.000 | 0.000 | 0.000 |
| forecast_driven | 1 | 0.512 | 0.546 | 0.693 | 0.754 | 1.000 | 0.000 | 0.000 | 0.000 |
| sac | 1 | 0.355 | 0.387 | 0.703 | 0.835 | 1.000 | 0.000 | 0.000 | 0.000 |

## Next-hour load forecasting baselines (test period)
| scenario | model | MAE (kWh) | RMSE (kWh) | normalised MAE |
|---|---|---|---|---|
| hvac_cz1 | persistence | 12.3903 | 25.4953 | 0.210 |
| hvac_cz1 | seasonal_naive | 31.1874 | 52.0589 | 0.528 |
| hvac_cz1 | ridge | 15.5996 | 22.8066 | 0.264 |
| hvac_cz1 | hist_gbm | 7.0762 | 11.9162 | 0.120 |
| ev_2022 | persistence | 1.1859 | 1.6770 | 0.394 |
| ev_2022 | seasonal_naive | 1.0650 | 1.7594 | 0.354 |
| ev_2022 | ridge | 0.8290 | 1.2137 | 0.275 |
| ev_2022 | hist_gbm | 0.7414 | 1.0992 | 0.246 |

## Rolling Time-Series Cross-Validation (4 Folds)
| scenario | model | MAE (mean ± std) | RMSE (mean ± std) |
|---|---|---|---|
| hvac_cz1 | hist_gbm | 12.409 ± 5.875 | 20.938 ± 8.845 |
| hvac_cz1 | persistence | 16.192 ± 5.391 | 31.696 ± 11.964 |
| hvac_cz1 | ridge | 18.305 ± 4.684 | 28.219 ± 8.662 |
| hvac_cz1 | seasonal_naive | 35.885 ± 7.903 | 59.794 ± 13.836 |
| ev_2022 | hist_gbm | 0.779 ± 0.105 | 1.131 ± 0.129 |
| ev_2022 | persistence | 1.102 ± 0.101 | 1.596 ± 0.094 |
| ev_2022 | ridge | 0.869 ± 0.069 | 1.233 ± 0.080 |
| ev_2022 | seasonal_naive | 1.142 ± 0.141 | 1.912 ± 0.321 |

## Permutation Feature Importance (Top Features - hvac_cz1)
| rank | feature | importance (MAE delta, kWh) | std |
|---|---|---|---|
| 1 | `net_load_lag_1` | 44.525 | 0.491 |
| 2 | `hour_cos` | 10.234 | 0.408 |
| 3 | `hour_sin` | 4.680 | 0.182 |
| 4 | `outdoor_dry_bulb_temperature` | 3.501 | 0.117 |
| 5 | `net_load_lag_24` | 1.407 | 0.071 |
| 6 | `net_load_lag_2` | 1.339 | 0.061 |

## Multi-Seed Baseline Evaluation (Reproducibility & Variance)
Evaluated SAC across 3 distinct random seeds on `smoke_2023` to establish statistical significance:

| seed | cost_total | carbon_emissions_total | daily_peak_average |
|---|---|---|---|
| seed=0 | 0.3555 | 0.3867 | 0.7026 |
| seed=1 | 0.3585 | 0.3904 | 0.7230 |
| seed=2 | 0.3565 | 0.3879 | 0.6835 |
| **Mean ± Std** | **0.357 ± 0.002** | **0.388 ± 0.002** | **0.703 ± 0.020** |

## 3-Model Comparison (Phase 1 Model Selection)

Three candidate models were evaluated to select the best baseline for Phase 2:
1. **TimeOfUseRBC** — Rule-based controller with time-of-use tariff awareness
2. **ForecastDrivenController** — HistGBM load forecast driving charge/discharge decisions
3. **SAC (Soft Actor-Critic)** — Deep RL agent trained on the environment

### smoke_2023
| Agent | Cost ↓ | Carbon ↓ | Peak ↓ |
|---|---|---|---|
| no_control | 1.000 | 1.000 | 1.000 |
| basic_rbc | 1.577 | 1.607 | 1.217 |
| **tou_rbc** | 0.503 | 0.533 | 0.688 |
| **forecast_driven** | 0.512 | 0.546 | 0.693 |
| **sac** | 0.355 | 0.387 | 0.703 |

### hvac_cz1
| Agent | Cost ↓ | Carbon ↓ | Peak ↓ |
|---|---|---|---|
| no_control | 1.000 | 1.000 | 1.000 |
| basic_rbc | 1.000 | 1.016 | 1.063 |
| **tou_rbc** | 1.000 | 1.011 | 1.358 |
| **forecast_driven** | 1.000 | 1.026 | 1.106 |
| **sac** | 1.000 | 1.000 | 0.998 |

### Selected Baseline

**SAC (Soft Actor-Critic) is selected as the primary baseline** for Phase 2 development.

Rationale:
- Achieved the lowest cost (0.355) and carbon (0.387) on smoke_2023 with pricing signals
- Even with only 1,500 training steps, outperformed both rule-based approaches on cost/carbon
- Multi-seed analysis confirms robustness with low variance (cost: 0.357 ± 0.002, carbon: 0.388 ± 0.002)
- TimeOfUseRBC achieved marginally better peak shaving (0.688 vs 0.703) — a target for Phase 2 tuning
- On hvac_cz1 (no dynamic pricing), all agents performed similarly — SAC achieved the only sub-1.0 peak (0.998)
- With more training steps (Phase 2: 50k+), SAC is expected to improve further

The ForecastDrivenController serves as the model-based reference, and TimeOfUseRBC as the rule-based reference.
