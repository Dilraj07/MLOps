# 07 — Asset Compatibility and Transfer Evaluation Engine

## 1. Purpose

Assess whether a candidate policy can operate on a target asset and whether it performs acceptably. Compatibility is a sequence of evidence gates, not a single similarity score.

## 2. Pipeline

```text
Target asset registration
  -> Interface Analyzer
  -> Behavioral Analyzer
  -> Constraint Validator
  -> Empirical Transfer Evaluator
  -> Decision Engine
       ACCEPT ZERO-SHOT
       ADAPT
       OPTIMIZE / RE-ENGINEER
       REJECT / FALLBACK
```

## 3. Interface Analyzer

Checks:
- required observation fields and schema version;
- units and conversion availability;
- feature order and normalization;
- missingness and optional-feature masks;
- sampling interval/timebase;
- action type, shape, bounds and semantics;
- adapter support and round-trip validity.

Implementation:
- versioned YAML/JSON schemas;
- Pydantic validation;
- adapter dry-run on representative payloads;
- tests for missing fields, invalid units and out-of-range values.

Output includes status, issues, severity and adapter recommendation.

## 4. Behavioral Analyzer

Checks whether the target dynamics are sufficiently represented by the policy's training experience:
- state transition response;
- response time and time constants;
- ramp rate;
- efficiency and losses;
- persistence/inertia;
- action-to-state sensitivity;
- state transition prediction error.

Methods:
- controlled simulation probes;
- response curves;
- system identification where appropriate;
- Wasserstein distance or MMD on comparable distributions;
- dynamic time warping for aligned response traces;
- one-step or multi-step transition prediction error.

Distances must compare physically comparable, normalized features. A large discrepancy is evidence to investigate, not an automatic proof that transfer fails.

## 5. Constraint Validator

Checks:
- state bounds;
- action bounds;
- capacity and power;
- temperature/comfort bounds;
- deadlines and minimum run/off durations;
- service feasibility;
- safety filter applicability;
- coupled constraints and action projection feasibility.

Distinguish:
- infeasible service request;
- invalid asset metadata;
- unsafe policy action;
- safety filter solver failure.

A safety projection cannot make an impossible service requirement possible.

## 6. Empirical Transfer Evaluator

Run:
- zero-shot target rollouts;
- few-shot adaptation learning curves;
- target-specific specialist comparison;
- rule/MPC baseline comparison where available;
- held-out parameter and scenario robustness;
- constraint and service analysis.

Report:
- objective gap;
- service shortfall;
- violation count/duration/magnitude;
- adaptation interactions to target;
- variance across seeds/scenarios;
- inference/runtime cost.

## 7. Decision engine

| Decision | Required evidence | Action |
|---|---|---|
| ACCEPT ZERO-SHOT | Interface valid; constraints pass; empirical performance meets predeclared target | Allow only supported target config; retain monitoring |
| ADAPT | Interface/safety valid; zero-shot gap unacceptable but few-shot adaptation is effective | Create child model/adapter, repeat evaluation |
| OPTIMIZE | Diagnosable mismatch in representation, dynamics or constraints | Improve adapter/features/training distribution and re-evaluate |
| REJECT / FALLBACK | Unsafe, infeasible, unstable or persistently inferior | Do not serve candidate to target |

Thresholds must be selected before final held-out tests. The engine should return evidence and reason codes, not only a label.

## 8. Research use

Investigate whether pre-transfer compatibility metrics predict empirical transfer performance. Use held-out target instances and report uncertainty. If only a small number of families are available, treat this as exploratory analysis.

## 9. Suggested module layout

```text
src/compatibility/
  schemas.py
  interface_analyzer.py
  behavior_analyzer.py
  constraint_validator.py
  transfer_evaluator.py
  decision_engine.py
  reports.py
```

## 10. Required tests

- known compatible asset;
- partial compatibility with adapter;
- missing required feature;
- wrong unit;
- wrong action dimension;
- behavior mismatch;
- infeasible service requirement;
- safety filter solver failure;
- zero-shot pass;
- zero-shot fail but few-shot pass;
- reject and fallback path.
