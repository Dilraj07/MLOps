# 04 — Data Strategy

## 1. Key distinction: data versus simulator

A time-series dataset describes observed loads, prices, weather, charging sessions or building conditions. It does not automatically provide counterfactual device dynamics under arbitrary control actions.

RL requires an environment that can respond to actions. Use CityLearn or a custom Gymnasium simulator for action-dependent transitions. Use datasets to calibrate exogenous profiles, parameter distributions and scenario realism.

## 2. Candidate sources

| Source | Data | Project role | Limitations |
|---|---|---|---|
| CityLearn scenarios | Configurable building/community energy scenarios and device models, depending on selected scenario/version | Primary simulation and control environment | Inspect actual schema and available devices; not universal coverage |
| Building Data Genome 2 | Hourly building meter data for multiple end uses/buildings | Exogenous building load/profile analysis | Observational meter data; does not provide arbitrary action-response dynamics |
| NREL End-Use Load Profiles | High-resolution modeled end-use building load profiles | Optional building profile distributions and validation | Large data volumes; use selected/aggregated subsets |
| ACN-Data | EV charging session data | EV arrival, departure, dwell time and energy-request distributions | API access/terms and timezone handling must be checked |

## 3. Recommended source strategy

### First research release
- Pin one CityLearn scenario and version.
- Inspect which device classes are genuinely available in that scenario.
- Implement missing asset families as explicit custom Gymnasium environments.
- Use ACN-Data for EV session realism if its access and terms are suitable.
- Use a small BDG2 or NREL subset only if it adds useful exogenous building profiles.

Do not download very large raw collections without a specific experiment need and storage plan.

## 4. Acquisition manifest

For each source record:
- source name and canonical URL;
- provider and citation;
- license and terms;
- access date and release/version;
- retrieval method and API parameters;
- timezone and sampling interval;
- units and field descriptions;
- selected subset and filtering logic;
- transformations and excluded records;
- checksum of source file;
- owner and storage location.

## 5. Data layers

```text
data/
  raw/<source>/<release>/        # immutable source data; DVC-managed
  interim/<version>/             # normalized intermediate outputs
  processed/<version>/           # model/environment-ready outputs
  manifests/
    dataset_manifest.yaml
    feature_schema.yaml
  evaluation/
    frozen_scenario_ids.yaml
```

Never edit raw files in place. Rebuild derived data from versioned inputs and code.

## 6. Canonical trajectory format

Recommended fields:

| Field | Type | Meaning |
|---|---|---|
| timestamp_utc | timestamp | UTC timestamp |
| episode_id | string | Episode identifier; keep out of Prometheus labels |
| timestep | integer | Step within episode |
| asset_id | string | Asset instance |
| asset_family | categorical | Family |
| scenario_id | string | Scenario reference |
| observation | structured/columns | Canonical observation |
| action_raw | structured | Policy action before safety |
| action_safe | structured | Action after safety layer |
| reward_total | float | Total reward |
| reward_components | structured/columns | Objective terms |
| constraint_violation | boolean/structured | Violation evidence |
| terminated/truncated | boolean | Gymnasium episode flags |
| policy_version | string | Policy artifact ID |
| scenario_version | string | Scenario/dynamics version |
| seed | integer | Reproducibility seed |

Store trajectory data in Parquet using PyArrow. Use partitioning only where it benefits query patterns; do not create thousands of tiny files.

## 7. Quality checks

- Schema and type validation.
- Required fields and unique keys.
- Timestamp parse, monotonicity, duplicate and gap checks.
- Timezone and daylight-saving handling.
- Units and physical range validation.
- Missingness by feature, family and time.
- Outlier detection with domain review.
- Distinguish zero from missing.
- Verify action and outcome alignment.
- Detect leakage across training/validation/test splits.
- Record data quality results and fail thresholds.

## 8. Splitting policy

Split at the level that represents generalization:
- by building/site for unseen-building claims;
- by session/vehicle for unseen-session claims;
- by time block for temporal generalization;
- by asset family for cross-family transfer;
- by parameter range for robustness.

Freeze test IDs and keep them out of training, reward tuning and threshold selection.

## 9. Licensing and governance

The team must inspect current dataset licenses and terms before download and before redistribution. Public availability does not imply unrestricted commercial use. Do not put restricted data in a public repository. Include citations and license notes in the final project report.
