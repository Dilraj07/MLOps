# 03 — Research Methodology

## 1. Research question

Can a single self-learning RL controller, operating through a unified asset interface, transfer across heterogeneous flexible energy asset families and adapt to unseen assets with little or no retraining?

## 2. Research claims to test

- C1: A shared multi-task policy can achieve useful zero-shot performance on at least some held-out asset families.
- C2: Few-shot adaptation of the shared policy can reach a target performance level with fewer interactions than training from scratch.
- C3: Interface, behavior and constraint compatibility indicators contain information about empirical transfer success.
- C4: A safety projection/fallback layer reduces unsafe or infeasible actions under tested assumptions.

These are hypotheses, not assumed outcomes.

## 3. Experimental factors

### Asset-family split
Use leave-one-family-out evaluation. If there are four families, train on three and evaluate on the fourth. Rotate the held-out family where feasible. Ensure no target-family trajectories leak into shared-policy training or hyperparameter selection.

### Scenario split
Hold out buildings, sessions, time blocks, weather/price profiles or parameter configurations. Avoid random row-level splits that leak temporal continuity.

### Policy conditions
1. Rule-based controller.
2. Simple optimization/MPC baseline where a credible model and constraints exist.
3. Specialist SAC trained on the target family.
4. Shared multi-task SAC with zero-shot target evaluation.
5. Shared SAC followed by few-shot fine-tuning.
6. Optional PPO comparison.

### Adaptation budgets
Define target interaction budgets before experiments. Illustrative budgets may be 0, 1%, 5% and 10% of the specialist training interaction budget. The final budgets should be selected based on environment cost and meaningful operational interpretation.

## 4. Baselines

- Rule-based: simple deterministic logic respecting constraints.
- MPC: use only where a valid model, forecast and optimization formulation are available. Document solver horizon and forecast assumptions.
- Specialist RL: target-family policy trained independently.
- Scratch RL: target policy trained from random initialization with the same adaptation interaction budget.
- Shared RL: multi-family policy evaluated without fine-tuning.

A baseline must be feasible and tested. Do not compare a tuned RL method with an intentionally weak or invalid baseline.

## 5. Reward and objectives

A transparent reward may be:

```text
r_t = - w_cost   * normalized_energy_cost_t
      - w_peak   * normalized_peak_contribution_t
      - w_carbon * normalized_carbon_t
      - w_service * service_shortfall_t
      - w_switch * unnecessary_action_change_t
```

Hard physical and service constraints must not rely only on reward penalties. Enforce feasibility in the environment and safety layer. Log every reward component separately. Normalize components with documented reference scales. Perform sensitivity analysis over weights.

## 6. Metrics

| Dimension | Metric |
|---|---|
| Economics | Operating cost, import cost, export revenue |
| Energy | Imported kWh, shifted energy, renewable utilization |
| Grid | Peak demand and peak contribution |
| Carbon | Emissions using a cited, versioned emissions factor source |
| Service | EV energy delivered by departure; thermal comfort violations; task completion |
| Safety | Constraint violation count, duration and magnitude |
| Transfer | Zero-shot transfer gap relative to target specialist |
| Adaptation | Interactions to reach target performance; area under learning curve |
| Robustness | Distribution of outcomes across held-out scenarios and parameter perturbations |
| Runtime | p50/p95/p99 inference latency, API error and timeout rates |

For a minimization objective define:

`TransferGap = J_shared_zero_shot - J_target_specialist`

Positive values mean the shared policy has a worse objective value. Report each objective separately and avoid hiding service degradation inside a weighted reward.

## 7. Statistical practice

- Use multiple independent seeds; target at least five where compute permits.
- Report mean and variability; use confidence intervals where sample size and assumptions justify them.
- Keep test scenarios frozen and evaluate once for final reporting after method selection.
- Compare paired scenarios/seeds where appropriate.
- Report failed runs and excluded episodes with reasons.
- Avoid selecting only the best seed.
- Record hardware, training time, wall-clock time and interaction count.
- Use predeclared primary metrics and thresholds.

## 8. Ablations

- Shared policy without domain randomization.
- Shared policy without family balancing.
- Shared policy without compatibility screening.
- Raw action versus safety-filtered action.
- Specialist versus shared policy.
- Zero-shot versus few-shot versus scratch adaptation.
- SAC versus PPO, if resources allow.

## 9. Compatibility-prediction study

For each target asset:
1. Compute interface compatibility indicators.
2. Compute behavioral discrepancy indicators from safe simulation probes.
3. Compute constraint compatibility indicators.
4. Run zero-shot transfer and few-shot adaptation.
5. Record outcomes and failure categories.
6. Analyze association between pre-transfer indicators and empirical outcomes.

Use held-out target instances for predictive validation. Do not train and evaluate the compatibility predictor on the same small set of assets and claim generality. With a small number of asset families, present results as exploratory and report uncertainty.

## 10. Research reporting

The final report must include:
- exact question and hypotheses;
- asset families and simulator assumptions;
- dataset lineage and license;
- environment and reward specification;
- algorithm and hyperparameters;
- baseline definitions;
- split strategy and seeds;
- per-family and aggregate results;
- transfer and adaptation curves;
- constraint/service outcomes;
- ablation results;
- failures and unsupported cases;
- reproducibility instructions;
- limitations and next research steps.
