# Phase 1 – Initial Evaluation (auto-generated)
- **Generated:** 2026-10-13 15:09 · **Git Commit:** `4ff03f5`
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
| sac | 1 | 1.000 | 1.000 | 0.999 | 0.999 | 1.000 | 0.000 | 0.000 | 0.000 |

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

## Next-hour load forecasting baselines (test period)
| scenario | model | MAE (kWh) | RMSE (kWh) | normalised MAE |
|---|---|---|---|---|
| hvac_cz1 | persistence | 49.7053 | 84.3806 | 0.398 |
| hvac_cz1 | seasonal_naive | 77.4081 | 143.7691 | 0.620 |
| hvac_cz1 | ridge | 36.1321 | 50.3043 | 0.289 |
| hvac_cz1 | hist_gbm | 16.8717 | 28.6519 | 0.135 |
| ev_2022 | persistence | 74.9343 | 121.0761 | 0.295 |
| ev_2022 | seasonal_naive | 48.7293 | 125.0360 | 0.192 |
| ev_2022 | ridge | 46.3385 | 85.5193 | 0.183 |
| ev_2022 | hist_gbm | 30.3000 | 68.3527 | 0.119 |
