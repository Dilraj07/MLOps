# 05 — Unified Asset Interface

## 1. Design objective

The policy interacts with a stable canonical representation. Device-specific details live in adapters and environment implementations. The common interface must not erase important physical semantics.

## 2. Core concepts

Each asset exposes:
- identity and family;
- schema version;
- observation specification;
- action specification;
- physical constraints;
- service requirement;
- time step and unit metadata;
- adapter encode/decode methods;
- simulator transition behavior.

## 3. Canonical contract

| Field | Description |
|---|---|
| `asset_id` | Unique asset instance ID |
| `asset_family` | Coarse family label |
| `schema_version` | Versioned contract |
| `timestamp` | Time of observation with timezone |
| `dt_seconds` | Control interval |
| `observation` | Canonical normalized state and optional feature mask |
| `observation_units` | Units for raw physical features |
| `action_spec` | Action type, shape, bounds and semantics |
| `constraints` | Hard state/action/service constraints |
| `service_requirement` | Required service and deadline/comfort condition |
| `capabilities` | Supported functions and optional features |
| `adapter_version` | Mapping implementation version |

## 4. Observation design

For an initial SB3 SAC implementation, prefer a fixed-size numeric Box observation vector with:
- stable feature order;
- documented units before normalization;
- saved normalization statistics;
- optional feature-presence mask;
- family/capability descriptors where justified.

Do not use one field position for different physical meanings without explicit feature encoding. For example, temperature and state-of-charge are not interchangeable merely because both are scalar values.

## 5. Action design

Actions must define:
- continuous/discrete type;
- dimensions and shape;
- numeric bounds;
- sign convention;
- physical meaning;
- sampling interval;
- ramp limits;
- whether action is a setpoint, power request or mode selection.

The first shared SAC implementation should use a fixed-size continuous action vector where possible. Discrete task scheduling or hybrid action semantics may require a separate formulation or carefully designed adapter. Do not force all device classes into a misleading common scalar.

## 6. Adapter responsibilities

1. Validate native input schema.
2. Convert units into canonical units.
3. Handle missing/optional features explicitly.
4. Normalize using training-time statistics.
5. Encode state into canonical observation.
6. Decode policy action into native device command.
7. Enforce action range and rate semantics.
8. Return diagnostics and reason codes.
9. Fail closed when required fields or semantics are unsupported.

## 7. Gymnasium environment contract

Every environment must implement:
- `reset(seed=..., options=...) -> observation, info`
- `step(action) -> observation, reward, terminated, truncated, info`
- explicit `observation_space` and `action_space`;
- deterministic behavior under fixed seeds where intended;
- complete `info` diagnostics for reward components and constraint outcomes.

Run Gymnasium and SB3 environment checkers. Test invalid actions and terminal conditions.

## 8. Reward and constraints

The reward expresses soft trade-offs. Hard constraints are separate:
- state bounds;
- action bounds;
- ramp limits;
- service deadlines;
- comfort limits;
- minimum run/off times;
- availability and capacity.

A penalty in reward is not a safety guarantee.

## 9. Contract versioning

Any incompatible observation/action change requires:
- schema version increment;
- migration notes;
- adapter updates;
- model compatibility declaration;
- tests for old and new supported versions where migration is promised.

Example contract: `schemas/asset-contract.example.yaml`.
