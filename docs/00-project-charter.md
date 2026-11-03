# 00 — Project Charter

## 1. Executive summary

Develop a self-learning reinforcement-learning controller for flexible energy assets, with cross-asset transfer as the primary research contribution. A unified asset abstraction will allow a shared policy to interact with different asset families through adapters. A compatibility engine will assess whether a target asset is suitable for zero-shot use, needs adaptation, requires redesign or should be rejected.

The platform will include reproducible data and simulation workflows, model training and evaluation, artifact lineage, model serving, safety filtering, monitoring and controlled iteration.

## 2. Research question

Can one self-learning RL controller, using a unified asset interface, transfer across heterogeneous energy asset families and adapt to previously unseen assets with little or no retraining?

## 3. Objectives

1. Define a common interface for heterogeneous flexible energy assets.
2. Build representative simulated environments for selected asset families.
3. Train specialist and shared RL policies.
4. Evaluate zero-shot cross-family transfer using held-out-family experiments.
5. Evaluate few-shot adaptation and compare sample efficiency with training from scratch.
6. Implement compatibility checks covering interface, behavior, constraints and empirical transfer.
7. Determine whether compatibility indicators predict observed transfer success.
8. Establish an end-to-end MLOps lifecycle from data ingestion through deployment and monitoring.
9. Produce a reproducible, inspectable research result with explicit limitations.

## 4. Scope

### In scope

- Simulation-first control and evaluation.
- Representative families: electrical storage, EV charging, thermal/thermostatic assets and deferrable loads.
- Curtailable generation may be included as a separate action-semantic family after the core interface is stable.
- SAC as primary algorithm; PPO as a comparison.
- Multi-task learning, domain randomization, zero-shot transfer and few-shot fine-tuning.
- Compatibility and safety modules.
- Versioned data, experiment tracking, automated workflows, API serving and observability.
- Research report, reproducibility package and controlled demo.

### Out of scope for initial delivery

- Direct control of live grid-connected assets.
- Claims of compatibility with all devices or all energy markets.
- A commercial-grade utility control system or certified protection system.
- Unreviewed automatic model retraining and deployment.
- Building a custom physical simulator for every asset type.
- Meta-RL, energy-based models or Boltzmann-machine methods as core requirements. These are optional research extensions.

## 5. Target asset taxonomy

| Family | Example | Core state | Example action | Critical service/constraint |
|---|---|---|---|---|
| Electrical storage | Stationary battery | SOC, power, capacity | Charge/discharge | SOC and power bounds |
| EV charging | EV/EVSE session | Arrival, departure, SOC/requested energy | Charging power | Required energy by departure |
| Thermal/thermostatic | Water heater, HVAC, thermal tank | Temperature, thermal state | Heating/cooling setpoint or power | Comfort/temperature band |
| Deferrable load | Dishwasher, washing machine | Job state, remaining duration | Start/defer/power | Completion deadline |
| Curtailable generation (extension) | PV/wind | Available generation | Curtailment fraction | Inverter and availability limits |

## 6. Stakeholders and users

- Research team: builds and evaluates methods.
- Energy-domain reviewer: validates physical assumptions and constraint definitions.
- MLOps/engineering reviewer: validates reproducibility, deployment and monitoring.
- Demonstration audience: inspects simulated control, transfer reports and dashboards.

## 7. Expected outcomes

- Shared asset contract and tested adapters.
- Reproducible data/simulation pipeline.
- Specialist and shared policies.
- Zero-shot and few-shot transfer results.
- Compatibility reports and decision engine.
- Safety filter and fallback behavior.
- Model lineage and release process.
- Containerized inference API and monitoring dashboards.
- Documented failure boundaries and research conclusions.

## 8. Success principles

Success is not defined as the shared policy outperforming every specialist on every asset. Success is a rigorous, reproducible answer to where transfer is viable, how much adaptation is required, what compatibility evidence predicts success, and when the system should refuse transfer.

## 9. Safety boundary

Initial deployment is limited to simulation, replay and sandbox operation. Any future physical deployment must have independent engineering review, device-specific hazard analysis, electrical protection, cybersecurity assessment, human authorization, fail-safe behavior and applicable regulatory approval. The RL policy is not a protection relay or safety-certified controller.
