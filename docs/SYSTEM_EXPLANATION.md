# Autonomous Energy RL Controller: System Architecture & Core Concepts Reference

This reference manual documents the seven core technical and operational elements of the system with focused, publication-grade explanations.

---

## 1. All Asset Descriptors

The **Asset Descriptor** (`AssetDescriptor` in `src/assets/schema.py`) is a standardized digital hardware specification that abstracts physical device properties into a fixed-length numerical vector. This abstraction decouples reinforcement learning policies from device-specific observation schemas or proprietary brand protocols, allowing a single neural network to control any energy asset based strictly on its underlying physics.

### The 9-Dimensional Conditioning Vector (`to_vector()`)
When incoming sensor telemetry is received, the descriptor is encoded into 9 continuous features and concatenated directly with the building state vector:
1. **Capacity ($E_{\text{cap}}$):** Total usable energy storage capacity in kilowatt-hours (kWh).
2. **Power Limit ($P_{\text{limit}}$):** Maximum charging and discharging power rate in kilowatts (kW).
3. **Efficiency ($\eta$):** Round-trip energy efficiency coefficient (e.g., $0.90$ for 90% electrochemical/inverter efficiency).
4. **Action Min ($a_{\min}$):** Lower control bound ($-1.0$ for bidirectional storage; $0.0$ for unidirectional consumption-only devices).
5. **Action Max ($a_{\max}$):** Upper control bound ($+1.0$ for maximum charging/power demand).
6. **Service Requirement:** Target energy or state goal required by a deadline (e.g., EV minimum charge or DHW target temperature; defaults to $0.0$ if unconstrained).
7. **Deadline:** Timestep or hour when the service requirement must be fulfilled (e.g., EV scheduled departure hour; $-1.0$ if continuous).
8. **Response Time:** Dynamic mechanical/thermal latency mapped numerically: Fast ($0.0$, electrochemical batteries), Medium ($0.5$, chillers/compressors), or Slow ($1.0$, thermal mass/building envelope).
9. **Reversibility:** Binary flag ($1.0$ if the asset can both absorb and discharge power to the building/grid; $0.0$ if unidirectional consumption only).

### Concrete Asset Profiles in the System (`configs/descriptors/`)
* **Residential Battery (`residential_battery_10kwh.yaml`):** 10 kWh capacity, 5 kW power limit, 90% efficiency, fast response ($0.0$), bidirectional reversible ($1.0$).
* **Fleet EV Charger (`fleet_ev_charger_7kw.yaml`):** 50 kWh capacity, 7 kW power limit, 95% efficiency, fast response ($0.0$), unidirectional ($0.0$) with scheduled departure deadline and service target.
* **Domestic Hot Water Heater (`domestic_hot_water_heater_4kw.yaml`):** 15 kWh thermal capacity, 4 kW heating element, 98% efficiency, slow thermal response ($1.0$), unidirectional ($0.0$).
* **Commercial Chiller (`commercial_chiller_50kw.yaml`):** 100 kWh thermal equivalent, 50 kW compressor limit, 85% COP efficiency, medium response ($0.5$), unidirectional cooling ($0.0$).
* **Thermal PCM Storage (`thermal_pcm_storage_25kwh.yaml`):** 25 kWh phase-change material, 8 kW heat exchanger, 88% efficiency, slow response ($1.0$), reversible thermal absorption ($1.0$).
* **Agricultural Irrigation Pump (`agricultural_irrigation_pump_15kw.yaml`):** Deferrable load, 30 kWh volume equivalent, 15 kW pump limit, 92% efficiency, medium response ($0.5$), unidirectional ($0.0$).
* **Rooftop Solar PV (`rooftop_solar_pv_20kw.yaml`):** 0 kWh storage, 20 kW peak generation profile, 98% inverter efficiency, fast response ($0.0$), non-dispatchable generation.
* **Unseen Supercapacitor Buffer (`unseen_supercapacitor_buffer.yaml`):** Held-out zero-shot validation asset. 2 kWh capacity, 20 kW high-rate power limit, 96% efficiency, ultra-fast response ($0.0$), reversible ($1.0$).

---

## 2. Zero-Shot Transfer and Few-Shot Adaptation

### Zero-Shot Transfer
Zero-Shot Transfer is the ability of the pre-trained generalist controller to optimize dispatch for an asset family it has never encountered during training, with zero prior interactions or gradient updates on the target asset.
* **Mechanism:** The controller concatenates the target asset's 9-dimensional descriptor vector with environmental observations. Because the policy was trained across a diverse envelope of physical dynamics, it maps physical parameters directly into safe, near-optimal dispatch decisions.
* **Rigorous Evaluation:** Evaluated using the **Leave-One-Family-Out (LOFO)** protocol: the model is trained on $N-1$ asset families (e.g., Battery, EVSE, Water Heater) and tested on the held-out $N$-th family (e.g., Deferrable Load) with zero target data leakage.
* **Transfer Gap Metric:**
  $$J_{\text{gap}} = J_{\text{generalist, zero-shot}} - J_{\text{specialist, target}}$$
  Negative or low values prove that the generalist matches or exceeds a bespoke specialist trained from scratch.

### Few-Shot Adaptation
Few-Shot Adaptation is the fine-tuning of the pre-trained generalist weights when granted a minimal interaction budget on the target asset ($\le 500$ environment steps, or $<10\%$ of standard training interaction).
* **Mechanism:** Rather than initializing network weights randomly, the policy starts from pre-trained generalist representations and updates actor-critic layers via small gradient steps.
* **Sample Efficiency:** Reaches target asymptotic performance with significantly fewer samples than training from scratch, preventing destructive exploration during the initial learning phase (measured via Area Under Learning Curve / AULC).

---

## 3. The Fallback Filter

The **Fallback Filter** is the first deterministic protection layer guarding the system against corrupted sensor feeds, communication latency, or runtime software faults before observations reach the RL model.

* **Trigger Conditions:**
  1. Any observation feature containing `NaN`, `Inf`, or missing sensor values.
  2. Sensor timestamps older than **300 seconds** (telemetry staleness).
  3. Schema or observation dimension mismatches.
  4. Internal policy prediction exceptions.
* **Fail-Closed Invariant:** The filter completely bypasses neural network inference and invokes a deterministic Rule-Based Controller (RBC). The fallback controller dispatches safe standby power ($0.0$ kW neutral or safe trickle charging), increments the Prometheus metric `fallback_invocations_total{reason="..."}`, and writes a structured audit log event. Hardware actuation is never permitted on corrupt input.

---

## 4. The Physical Clamp

The **Physical Clamp** (Safety Projection Layer) is a mathematical projection executed downstream of policy inference that strictly bounds the requested power within physical and electrochemical operating limits.

* **Mathematical Formulation:**
  The policy outputs continuous action $a \in [-1.0, 1.0]$, translated to requested power $P_{\text{req}} = a \cdot P_{\text{limit}}$. The clamp enforces:
  $$P_{\text{safe}} = \max\left( \frac{\text{SOC} - \text{SOC}_{\max}}{\Delta t \cdot \eta_{\text{chg}}} \cdot E_{\text{cap}}, \; \min\left( P_{\text{req}}, \; \frac{\text{SOC} - \text{SOC}_{\min}}{\Delta t / \eta_{\text{dis}}} \cdot E_{\text{cap}} \right) \right)$$
* **Physical Guarantee:** Prevents overcharging past maximum capacity ($\text{SOC} \ge \text{SOC}_{\max}$), deep discharging below minimum thresholds ($\text{SOC} \le \text{SOC}_{\min}$), or exceeding inverter current ratings. Whenever $P_{\text{safe}} \neq P_{\text{req}}$, the Prometheus counter `constraint_violations_total` is incremented.

---

## 5. The Neighborhood Coordinator

The **Neighborhood Coordinator** (`/district/coordinate` / `DistrictGridCoordinator`) is a distributed microgrid arbitration layer that manages simultaneous aggregate power across multiple buildings sharing a common electrical feeder or substation transformer.

* **The Problem:** Multiple buildings may individually make safe local decisions, but their simultaneous aggregate demand can exceed the thermal limit of the distribution transformer, causing localized voltage collapse or equipment damage.
* **Mechanism:**
  1. Aggregates requested safe powers from all $M$ buildings:
     $$P_{\text{total}} = \sum_{i=1}^{M} P_{i,\text{safe}}$$
  2. Compares $P_{\text{total}}$ against feeder capacity limit $P_{\text{feeder, max}}$.
  3. If $P_{\text{total}} > P_{\text{feeder, max}}$, calculates a proportional curtailment scalar:
     $$\gamma = \frac{P_{\text{feeder, max}}}{P_{\text{total}}}$$
  4. Dynamically scales each building's dispatched power:
     $$P_{i,\text{final}} = \gamma \cdot P_{i,\text{safe}}$$
* **Result:** Eliminates transformer overloading without centralizing private building telemetry.

---

## 6. The Self-Healing Loop (Data Drift)

The **Self-Healing Loop** is an automated closed-loop feedback pipeline that detects data distribution shifts in production telemetry, retrains and audits a candidate automatically, and stages it for human approval before any hot-swap.

1. **Sliding-Window Telemetry Buffer:** `LiveTrafficDriftMonitor` maintains a thread-safe sliding window of the last 200 production telemetry frames.
2. **Statistical Drift Audit:** Continuously computes Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov (KS) tests against baseline operational distributions. If $\text{PSI} > 0.20$ or $p < 0.05$, data drift is flagged.
3. **Autonomous Background Retraining:** Triggers `execute_autonomous_retrain()` in a background daemon thread, fitting a candidate policy on updated dynamics.
4. **PromotionGate Audit:** The retrained model's KPIs are measured empirically (if evaluation fails, the candidate is rejected) and audited against strict safety criteria: Total Cost Ratio $\le 1.05$, Daily Peak Ratio $\le 1.05$, Discomfort Penalty $\equiv 0.0$ (zero cold/hot degree-hour violations), and Unserved EV Energy $\equiv 0.0$.
5. **Human Approval & Atomic Hot-Swap (`POST /registry/approve`):** A gate-passing candidate is recorded as `PENDING_APPROVAL` in `models/registry_state.json`; drift never promotes a model on its own. After an operator approves it, the gate re-audits it and the active memory pointer `_loaded_model` is swapped in **< 20 milliseconds** without restarting the process or dropping active requests.
6. **Instant Rollback (`POST /rollback`):** If unexpected behavior occurs post-deployment, a single API call restores the verified previous checkpoint from `models/registry_state.json` in **< 15 milliseconds**.

---

## 7. Core Operational Pillars (One-Paragraph Summaries)

### Model Testing
Model testing in this project is an automated 94-test verification suite executing across 12 dedicated test modules in under 90 seconds. It rigorously validates asset descriptor schemas, 5-dimension compatibility scoring matrices, custom Gymnasium physics environments (`WaterHeaterEnv`, `DeferrableLoadEnv`), SHAP explanation faithfulness, chronological feature engineering without data leakage, statistical drift injection sensitivity, API validation contracts, and multi-seed statistical evaluation across 5 fixed random seeds (`[11, 22, 33, 44, 55]`) under the Leave-One-Family-Out protocol.

### Model Risk & Quality Checks
Model risk and quality management enforces strict physical boundaries and non-negotiable promotion criteria to prevent grid hazards or equipment damage. At runtime, every action is intercepted by fail-closed sensor validation, mathematical inverter/SOC clamping, and microgrid feeder curtailment. At release time, the `PromotionGate` evaluates candidate models against empirical baseline ratios, automatically rejecting any policy that incurs an electricity cost ratio $>1.05$, a peak demand ratio $>1.05$, any occupant thermal discomfort penalty ($>0.0$), or any unserved electric vehicle energy ($>0.0$).

### Model Registry
The model registry is a centralized, dual-tier governance system that tracks the complete lifecycle, audit trail, and lineage of all trained checkpoints. It combines a local JSON ledger (`models/registry_state.json`) for sub-millisecond production pointer resolution and rollback target tracking with Weights & Biases (W&B) for immutable cloud checkpoint artifact storage, hyperparameter logging, and multi-asset transfer benchmarking. It explicitly preserves the `previous_production` pointer to guarantee instantaneous, deterministic rollbacks.

### FastAPI Inference Service
The FastAPI inference service (`src/serving/api.py`) is an asynchronous, high-throughput microservice delivering sub-5 millisecond inference latency under strict SLA bounds. It provides structured JSON logging with `X-Correlation-ID` request tracing, optional `X-API-Key` security middleware, strict Pydantic input dimension validation (returning HTTP 422 for malformed requests), real-time Prometheus metrics export (`/metrics`), Sim-to-Real shadow mode evaluation (`/shadow/telemetry`), zero-downtime hot-reloading (`/reload`), and instantaneous rollback (`/rollback`).

### Docker Containerization
Docker containerization packages the entire inference service, dependencies, and model weights into an isolated, reproducible container image built upon `python:3.11-slim`. The container is hardened for enterprise production by running as an unprivileged non-root user (`appuser`), featuring built-in HTTP `/ready` healthchecks, and utilizing a CPU-only PyTorch build along with `--no-deps` CityLearn installation. This optimization slashes container image size by 90% (from 8 GB down to under 800 MB) while eliminating environment discrepancies between development, CI, and production.

### CI/CD
Continuous Integration and Continuous Delivery (CI/CD) is implemented via a fully automated 3-stage GitHub Actions pipeline (`.github/workflows/ci.yml`) that runs on every push to `main`. Stage 1 enforces Ruff linting, executes the full 94-test pytest suite, validates CSV dataset ranges and schemas, and checks contract interfaces. Stage 2 reclaims 35+ GB of runner disk space, builds the container with Docker Buildx, verifies live readiness via HTTP polling, and scans for CVEs using Trivy. Stage 3 sanitizes lowercase tags, pushes the image to GitHub Container Registry (GHCR), registers 11 coursework artifact types to W&B, and triggers canary deployment rollout webhooks.

### Deployment
Deployment is designed for flexibility across edge microgrids and enterprise cloud infrastructure. For edge substations and local building energy management systems, the stack is orchestrated via Docker Compose, deploying 5 co-located containers (`controller-api`, `traffic-simulator`, `prometheus`, `alertmanager`, and `grafana`) with strict 1GB/15-day TSDB storage caps. For cloud clusters (EKS/GKE), declarative Kubernetes manifests in `deploy/k8s/` provide zero-downtime `RollingUpdate` deployments, `ClusterIP` services with Prometheus scraping annotations, and Horizontal Pod Autoscaling (HPA) scaling pods dynamically from 2 to 10 instances based on load.
