# Experiment Runbook

## 1. Before an experiment

Confirm:
- hypothesis and primary metrics;
- training/validation/test split IDs;
- asset family and scenario version;
- algorithm/config;
- interaction budget;
- seed list;
- baseline and comparison protocol;
- compute allocation;
- W&B project and artifact destination.

## 2. Create experiment record

Record a unique experiment name and link:
- issue/PR;
- Git SHA;
- DVC revision;
- config hash;
- W&B run;
- scenario IDs;
- seeds;
- hardware and dependency lock.

## 3. Run stages

1. Validate config.
2. Validate data/scenario.
3. Run environment smoke test.
4. Run baseline if not already available for the exact scenario.
5. Train candidate.
6. Evaluate on validation scenarios.
7. Save immutable checkpoint.
8. Run compatibility checks.
9. Run held-out tests only after method selection is frozen.
10. Export report and artifact manifest.

## 4. Experiment stop conditions

Stop and investigate if:
- NaN/Inf occurs;
- environment produces invalid state;
- constraint violations exceed configured hard stop;
- reward terms are missing;
- run lineage is incomplete;
- training data contains held-out IDs;
- environment dynamics or config differs unexpectedly.

## 5. Result reporting

Report all planned seeds and failed runs. Include per-family metrics, reward components, service, violations, transfer gap and sample efficiency. Do not report only the best run.

## 6. Reproduction

A second team member should be able to retrieve the data/artifact, checkout the source revision, load the config and reproduce the evaluation within documented numerical tolerances.
