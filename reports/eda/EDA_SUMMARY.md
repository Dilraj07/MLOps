# Comprehensive Exploratory Data Analysis & Statistical Audit (Auto-generated)

Exploratory Data Analysis, Autocorrelation Analysis, and Quality Profiling across Phase 1 CityLearn scenarios.

## smoke_2023 (`citylearn_challenge_2023_phase_1`)
- **Buildings:** 3 | **Steps:** 720 hourly steps
- **Data Quality:** Missing values in building core loads: 0
- **Peak Hour:** Load peaks at hour 13; Solar peaks at hour 13
- **Load/Solar Correlation:** +0.17
- **Carbon Intensity:** p10/p90: 0.383 / 0.517 kgCO2/kWh
- **Tariff Structure:** p10/p90: 0.029 / 0.029 (spread 1.01x)

## hvac_cz1 (`citylearn_challenge_2020_climate_zone_1`)
- **Buildings:** 9 | **Steps:** 8760 hourly steps
- **Data Quality:** Missing values in building core loads: 0
- **Peak Hour:** Load peaks at hour 9; Solar peaks at hour 12
- **Load/Solar Correlation:** +0.58
- **Carbon Intensity:** p10/p90: 0.449 / 0.564 kgCO2/kWh
- **Tariff Structure:** Flat / no dynamic tariff in dataset (carbon/peak metrics prioritized)

## hvac_cz2 (`citylearn_challenge_2020_climate_zone_2`)
- **Buildings:** 9 | **Steps:** 8760 hourly steps
- **Data Quality:** Missing values in building core loads: 0
- **Peak Hour:** Load peaks at hour 9; Solar peaks at hour 13
- **Load/Solar Correlation:** +0.56
- **Carbon Intensity:** p10/p90: 0.449 / 0.564 kgCO2/kWh
- **Tariff Structure:** Flat / no dynamic tariff in dataset (carbon/peak metrics prioritized)

## hvac_cz3 (`citylearn_challenge_2020_climate_zone_3`)
- **Buildings:** 9 | **Steps:** 8760 hourly steps
- **Data Quality:** Missing values in building core loads: 0
- **Peak Hour:** Load peaks at hour 9; Solar peaks at hour 12
- **Load/Solar Correlation:** +0.58
- **Carbon Intensity:** p10/p90: 0.449 / 0.564 kgCO2/kWh
- **Tariff Structure:** Flat / no dynamic tariff in dataset (carbon/peak metrics prioritized)

## hvac_cz4 (`citylearn_challenge_2020_climate_zone_4`)
- **Buildings:** 9 | **Steps:** 8760 hourly steps
- **Data Quality:** Missing values in building core loads: 0
- **Peak Hour:** Load peaks at hour 9; Solar peaks at hour 12
- **Load/Solar Correlation:** +0.58
- **Carbon Intensity:** p10/p90: 0.449 / 0.564 kgCO2/kWh
- **Tariff Structure:** Flat / no dynamic tariff in dataset (carbon/peak metrics prioritized)

## ev_2022 (`citylearn_challenge_2022_phase_all_plus_evs`)
- **Buildings:** 17 | **Steps:** 8760 hourly steps
- **Data Quality:** Missing values in building core loads: 0
- **Peak Hour:** Load peaks at hour 0; Solar peaks at hour 12
- **Load/Solar Correlation:** +0.01
- **Carbon Intensity:** p10/p90: 0.112 / 0.203 kgCO2/kWh
- **Tariff Structure:** p10/p90: 0.093 / 0.243 (spread 2.62x)

## Statistical Tests & Autocorrelation Rigor (Building 1 Baseload)
| Scenario | Steps | Skewness | Kurtosis | Autocorr (Lag-1) | Autocorr (Lag-24) | Autocorr (Lag-168) | IQR Outliers (%) |
|---|---|---|---|---|---|---|---|
| `smoke_2023` | 720 | 5.76 | 36.42 | 0.168 | 0.038 | 0.111 | 82 (11.4%) |
| `hvac_cz1` | 8760 | 0.93 | -0.73 | 0.899 | 0.686 | 0.918 | 0 (0.0%) |
| `hvac_cz2` | 8760 | 0.92 | -0.74 | 0.899 | 0.688 | 0.922 | 0 (0.0%) |
| `hvac_cz3` | 8760 | 0.90 | -0.79 | 0.899 | 0.689 | 0.919 | 0 (0.0%) |
| `hvac_cz4` | 8760 | 0.92 | -0.76 | 0.900 | 0.688 | 0.919 | 0 (0.0%) |
| `ev_2022` | 8760 | 1.77 | 3.33 | 0.558 | 0.374 | 0.322 | 651 (7.4%) |

### Key Statistical Takeaways:
- **High Daily Periodicity:** All HVAC scenarios demonstrate strong lag-24 autocorrelation (>0.60), justifying the 24-hour cyclic and lag feature encodings.
- **Distributional Properties:** Positive skewness confirms peak demand surges that benefit from peak shaving policies.
- **Data Integrity:** Zero missing timestamps across all scenarios, ensuring robust stationarity and sequence continuity.
