# Project Presentation Brief: Autonomous Energy RL Controller
> **High-Impact Executive Cheat Sheet for Slides & Viva**  
> *Zero fluff — only key points, metrics, architectural decisions, and talking points.*

---

## Slide 1: The Problem & The Big Idea

* **The Problem:** Buildings have different energy assets (Batteries, EV chargers, Heat pumps, Water heaters). Traditionally, you must train a separate, complex AI controller for every single device, taking weeks of training data.
* **The Solution:** A **Generalist Self-Learning RL Controller**.
  * Learns a universal energy optimization policy.
  * Takes a **9-number Asset Descriptor** (capacity, power limits, ramp rate, efficiency).
  * **Zero-Shot Transfer:** Plugs into a brand-new asset family with **0 prior training steps**.
  * **Few-Shot Adaptation:** Adapts within $\le 500$ steps instead of thousands.

---

## Slide 2: Tech Stack at a Glance (What & Why)

| Tool | Role | Why This Tool? |
|---|---|---|
| **Python 3.11** | Core Runtime | Long-term C-extension stability with PyTorch and Gymnasium. |
| **PyTorch + Stable-Baselines3** | RL Engine | Implements Soft Actor-Critic (SAC) & PPO for continuous action control. |
| **CityLearn & Gymnasium** | Simulators | NREL-backed multi-building benchmark; simulated sandbox ensures zero hardware damage. |
| **FastAPI + Uvicorn** | Serving API | Ultra-low latency (<5ms SLA) asynchronous inference engine. |
| **Docker & Compose** | Containerization | Guarantees identical execution everywhere; eliminates "works on my machine". |
| **Prometheus & Grafana** | Monitoring | Real-time metrics TSDB + live dashboard for latency, errors, and drift. |
| **Evidently & SciPy** | Drift Detection | Statistical testing (PSI & KS-test) on live streaming telemetry. |
| **W&B (Weights & Biases)** | Model Registry | Team tracking for model checkpoints, lineage, and experiment metrics. |
| **DVC** | Data Versioning | Version controls large datasets via hashes without bloating Git. |
| **Prefect** | Orchestration | Automates asset onboarding and scheduled weekly drift audits. |

---

## Slide 3: Why Docker? (The Production Container)

* **The Problem It Solves:** C-libraries (NumPy, Torch, SciPy) behave differently on Mac, Windows, and Linux. Docker ensures byte-level consistency across dev, CI, and production.
* **How We Optimized It (Key Engineering Win):**
  * **CPU-Only PyTorch:** Standard Torch installs 5GB+ of NVIDIA CUDA files. We use `--index-url https://download.pytorch.org/whl/cpu`, shrinking the image from **8 GB to < 800 MB** (90% reduction).
  * **Pruned Dependencies:** Installed CityLearn with `--no-deps`, removing 3GB of unused CAD/graphics packages.
  * **Security Hardened:** Runs as non-root user `appuser` with built-in `/ready` healthcheck probes.
* **The 5 Containers in Docker Compose:**
  1. `controller-api` (Port 8000) — Inference service
  2. `traffic-simulator` — Generates realistic building IoT sensor traffic
  3. `prometheus` (Port 9090) — Scrapes metrics; capped at 1GB / 15 days storage
  4. `alertmanager` (Port 9093) — Evaluates alert thresholds and dispatches webhooks
  5. `grafana` (Port 3000) — Pre-provisioned executive dashboards with viewer access

---

## Slide 4: CI/CD Pipeline (GitHub Actions)

**What is CI/CD?**
* **CI (Continuous Integration):** Automatically builds and runs tests on every push so bad code is caught instantly.
* **CD (Continuous Delivery):** Automatically builds the container, scans for security bugs, and publishes the image.

**Our 3-Stage Pipeline (100% Green on GitHub Actions):**
1. **Stage 1: Code Quality & Testing (5 min)**
   * Ruff linter (0 errors allowed).
   * 94 automated unit, physics, and integration tests across 12 test modules.
   * Dataset validation (`src/data/validator.py`) checking ranges and zero missing values.
2. **Stage 2: Docker Build & Smoke Test (12 min)**
   * Cleans 35+ GB of runner disk space.
   * Builds container with Buildx.
   * Spins up container live and polls `/ready` and `/health` endpoints.
   * Runs Trivy security scanner (0 high/critical CVEs).
3. **Stage 3: Publish & Deploy (7 min)**
   * Pushes production image to **GitHub Container Registry (GHCR)**.
   * Registers 11 coursework artifact types to **Weights & Biases**.
   * Dispatches deployment notification webhook for zero-downtime rollout.

---

## Slide 5: Model Testing & Verification

* **94 Automated Tests (100% Pass Rate):**
  * **Asset Physics:** Verifies energy balance equations and descriptor bounds.
  * **Compatibility:** 5-dimension score (action, state, dynamics, timescale, objective).
  * **Custom Envs:** Water heater, deferrable loads, domain randomization.
  * **Transfer:** Evaluates zero-shot transfer and few-shot adaptation curves.
  * **Explainability:** SHAP attribution faithfulness and plain-English explanation templates.
  * **API Contracts:** Validation errors (HTTP 422), fallback handling, shadow mode.
* **Leave-One-Family-Out (LOFO) Protocol:**
  * Train on 3 asset families $\to$ hold out 4th family completely.
  * Proves zero data leakage during cross-asset generalization.
* **Multi-Seed Rigor:** Evaluated across 5 fixed seeds (`[11, 22, 33, 44, 55]`); reports mean $\pm$ std.

---

## Slide 6: Model Safety & Risk Management

In energy systems, a bad AI decision can overload a transformer or drain a battery. We implement **3 Strict Safety Layers**:

1. **Fail-Closed Fallback Controller:**
   * If sensor data has `NaN`, `Inf`, or timestamps $> 300\text{s}$ old, the AI is bypassed.
   * Returns a safe Rule-Based Controller (RBC) action (0 kW or safe trickle).
2. **Mathematical Action Projection Layer:**
   * Raw AI output $[-1, 1]$ is clamped using current State-of-Charge (SOC), battery capacity, and charging efficiency.
   * Physically impossible actions are mathematically prevented.
3. **District Feeder Curtailment:**
   * If all buildings charge at once and exceed the substation limit ($\sum P > P_{\max}$), actions are scaled down proportionally to prevent grid blackout.
4. **PromotionGate (Hard Quality Gate):**
   * New models cannot enter production unless:
     * Cost Ratio $\le 1.05$
     * Daily Peak Ratio $\le 1.05$
     * **Discomfort Penalty $\equiv 0.0$** (Zero comfort violations allowed)
     * **Unserved Energy $\equiv 0.0$** (Zero EV charging shortfalls allowed)

---

## Slide 7: FastAPI Serving & Zero-Downtime Operations

* **Performance:** Sub-5 millisecond response time SLA.
* **Key Endpoints:**
  * `/predict` — Safe real-time RL inference with input validation (HTTP 422 on dimension mismatch).
  * `/health` & `/ready` — Kubernetes/Docker liveness and readiness probes.
  * `/shadow/telemetry` — Sim-to-Real shadow gateway comparing AI actions against baseline without actuating hardware.
  * `/metrics` — Prometheus metrics exporter.
* **Zero-Downtime Hot-Reload (`POST /reload`):**
  * When a model is retrained, it loads into memory atomically without restarting the process or dropping connections.
* **Instantaneous Rollback (`POST /rollback`):**
  * If a model misbehaves, it reverts to the previous validated model from `models/registry_state.json` in **< 15 milliseconds**.

---

## Slide 8: Closed-Loop Autonomous Feedback

* **Continuous Streaming Drift Monitor (`LiveTrafficDriftMonitor`):**
  * Keeps a sliding window of the last 200 live inference requests.
  * Calculates Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) tests.
* **Self-Healing Loop:**
  1. Sensor drift detected ($\text{PSI} > 0.20$).
  2. Background daemon triggers autonomous retraining.
  3. Candidate model trained on CPU in background.
  4. Candidate audited against `PromotionGate` safety thresholds.
  5. If **PASS** $\to$ automatically hot-swapped into serving memory.
  6. If **FAIL** $\to$ rejected, current model preserved, alert fired to Alertmanager.

---

## Quick Reference / Elevator Pitch (30 Seconds)

> *"We built an autonomous MLOps platform for energy optimization in buildings. Instead of training separate models for batteries, EV chargers, and HVAC units, we built a single generalist RL agent conditioned on physical asset descriptors that transfers zero-shot to unseen devices. The system is protected by strict physical safety clamping and a fail-closed fallback controller. The production deployment is packaged in a hardened, lightweight Docker container, verified by a 3-stage CI/CD pipeline with 94 automated tests, monitored live via Prometheus and Grafana, and features closed-loop autonomous retraining and 15ms instant rollback."*
