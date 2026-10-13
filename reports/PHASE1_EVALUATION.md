# Phase 1 – Initial Evaluation (auto-generated)
- **Generated:** 2026-10-13 17:49 · **Git Commit:** `fb2dde7`
- **Environment:** Python 3.11, CityLearn 3.0.2, Stable-Baselines3 2.0.0, MLflow

KPIs are CityLearn ratios versus the no-control run on the same held-out test window: **1.0 = no control, lower is better, >1.0 is worse**.
Thermal discomfort and unserved energy are absolute penalties (0 = no violation).
Rule-based agents and SAC are evaluated on the exact same test window; SAC trains solely on the earlier train window.

## hvac_cz1
| agent | seeds | cost | carbon | daily peak | all-time peak | 1-load factor | cold disc. | hot disc. | unserved |
|---|---|---|---|---|---|---|---|---|---|
| no_control | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| tou_rbc | 1 | 1.000 | 0.995 | 1.012 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| sac | 1 | 1.000 | 1.034 | 1.185 | 0.958 | 1.000 | 0.000 | 0.000 | 0.000 |

## smoke_2023
| agent | seeds | cost | carbon | daily peak | all-time peak | 1-load factor | cold disc. | hot disc. | unserved |
|---|---|---|---|---|---|---|---|---|---|
| no_control | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| tou_rbc | 1 | 0.489 | 0.519 | 0.691 | 0.811 | 1.000 | 0.000 | 0.000 | 0.000 |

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
