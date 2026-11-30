# Production Deployment Guide: Autonomous Energy RL Controller

This guide documents the complete deployment architecture for the **Energy RL Controller MLOps Pipeline**, covering both the local/edge Docker container stack and enterprise Kubernetes cluster deployments.

---

## 1. Deployment Architecture Overview

The system operates across three primary deployment tiers:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            DEPLOYMENT ARCHITECTURE                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  [ Tier 1: Edge & Local Microgrid ]                                         │
│  • Docker Compose with 5 co-located containers                             │
│  • controller-api (:8000) + traffic-simulator                              │
│  • prometheus (:9090, 30d TSDB) + alertmanager (:9093) + grafana (:3000)   │
│  • Persistent named volumes: prometheus_data, grafana_data                  │
│                                                                             │
│  [ Tier 2: Sim-to-Real Shadow Gateway ]                                     │
│  • Evaluates live sensor telemetry without live electrical actuation        │
│  • Buffers observations and computes policy action divergence vs. RBC      │
│  • Enforces fail-closed fallback to zero discharge upon sensor timeout      │
│                                                                             │
│  [ Tier 3: Enterprise Cloud & Kubernetes Cluster (EKS / GKE) ]              │
│  • Declarative manifests in deploy/k8s/ (Deployment, Service, HPA, Config)  │
│  • RollingUpdate strategy (zero downtime), non-root security context        │
│  • HorizontalPodAutoscaler scaling 2 to 10 pods based on CPU / Latency      │
│  • Prometheus Operator automatic scraping via pod annotations              │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. The 3 Deployment Safety Pillars

Operating reinforcement learning policies on physical grid infrastructure requires strict safety invariants:

| Safety Pillar | Implementation | Failure Mode Protected |
|---|---|---|
| **1. Runtime Action Bounding** | Strict clamp projection into physical domain `Box([-1.0], [1.0])`. | Prevents policy from requesting discharge beyond inverter physical capacity. |
| **2. Fail-Closed Fallback** | Deterministic Rule-Based Controller (RBC) fallback (`action = 0.0` or safe trickle). | Intercepts corrupted readings (`NaN`/`Inf`), delayed sensor feeds (>300s), or inference exceptions. |
| **3. Feeder Curtailment** | District Grid Coordinator dynamically throttles building actions under feeder capacity limits. | Prevents localized substation transformer overloading and voltage collapse. |

---

## 3. Zero-Downtime Hot-Reload & Automated Rollback

The serving API (`src/serving/api.py`) decouples model execution from the process lifecycle:

### Zero-Downtime Hot-Reload
- When a candidate model is retrained and passes `PromotionGate`, it is staged as `PENDING_APPROVAL`. It is promoted and loaded atomically into serving memory only after an operator calls `POST /registry/approve` with `candidate_id` and `approved_by`.
- In-flight requests continue completing on the prior model; subsequent requests transition seamlessly without dropping TCP connections or restarting pods.

### Instantaneous O(1) Rollback
- If runtime drift or anomalies occur, calling `POST /rollback`:
  1. Inspects `models/registry_state.json` for the `previous_production` pointer.
  2. Verifies the prior model artifact exists on disk.
  3. Restores the pointer and hot-swaps the previous validated policy into memory within **<15ms**.

---

## 4. REST API Endpoint Specifications

| Endpoint | Method | Response Time (SLA) | Description |
|---|---|---|---|
| `/health` | GET | <1ms | Process liveness probe for Kubernetes / Docker. |
| `/ready` | GET | <1ms | Readiness probe confirming active policy is loaded into memory. |
| `/metadata` | GET | <2ms | Active policy ID, algorithm, framework, observation space, and registry entry. |
| `/predict` | POST | <5ms (SLA: <50ms) | Low-latency inference with dimension validation & safety bounding. |
| `/shadow/telemetry` | POST | <2ms | Sim-to-Real telemetry ingestion and divergence analysis. |
| `/district/coordinate` | POST | <8ms | Multi-building microgrid coordination under feeder constraints. |
| `/metrics` | GET | <10ms | Prometheus-compatible metrics scrape endpoint. |
| `/reload` | POST | <20ms | Hot-reload active production model from registry. |
| `/rollback` | POST | <15ms | Rollback production model to previous known-good version. |
| `/alerts/drift` | POST | <2ms | Closed-loop webhook receiver triggering background retrain (candidate staged for approval). |
| `/registry/approve` | POST | — | Human sign-off: promotes a `PENDING_APPROVAL` candidate and hot-reloads it. |

---

## 5. Local Docker Compose Stack

### Starting the Stack
```bash
make docker-up
# Alternatively: docker compose up -d
```

### Inspecting Container Health
```bash
make docker-status
```
Expected output:
```
NAME                        SERVICE             STATUS         PORTS
mlops-controller-api-1      controller-api      Up (healthy)   0.0.0.0:8000->8000/tcp
mlops-traffic-simulator-1   traffic-simulator   Up             8000/tcp
mlops-prometheus-1          prometheus          Up             0.0.0.0:9090->9090/tcp
mlops-alertmanager-1        alertmanager        Up             0.0.0.0:9093->9093/tcp
mlops-grafana-1             grafana             Up             0.0.0.0:3000->3000/tcp
```

### Stopping Cleanly
```bash
make docker-down
```
*Note: Time-series metrics and dashboard configurations are preserved in `prometheus_data` and `grafana_data` named volumes.*

---

## 6. Enterprise Kubernetes Deployment (`deploy/k8s/`)

Deploy to any Kubernetes cluster (Minikube, EKS, GKE, AKS):

```bash
# 1. Create namespace
kubectl create namespace energy-mlops

# 2. Apply configuration and secrets
kubectl apply -f deploy/k8s/configmap.yaml

# 3. Deploy controller API with rolling update and health probes
kubectl apply -f deploy/k8s/deployment.yaml

# 4. Expose internal cluster service
kubectl apply -f deploy/k8s/service.yaml

# 5. Enable Horizontal Pod Autoscaling (2 to 10 pods)
kubectl apply -f deploy/k8s/hpa.yaml

# 6. Verify deployment status
kubectl get pods -n energy-mlops -l app=energy-controller-api
```

---

## 7. Automated Continuous Monitoring via Prefect Cloud

The system uses **Prefect Cloud** (`dilraj07/mlops`) for scheduled autonomous telemetry audits and closed-loop retraining:

```bash
# Execute an immediate automated monitoring & drift audit cycle
make monitor-flow

# Launch local Prefect deployment runner daemon to serve scheduled hourly runs
make monitor-serve
```

### Registered Prefect Cloud Deployments:
- `automated-energy-controller-monitoring/automated-hourly-drift-monitor`: Ingests live telemetry, runs PSI and KS drift tests, logs health metrics to Weights & Biases, and triggers retraining remediation.
- `production-asset-onboarding-pipeline/production-asset-onboarding-service`: Orchestrates end-to-end asset registration, 5D compatibility check, zero-shot transfer, and safety gate promotion.

---

## 8. Free Public HTTPS Tunnels (Zero Credit Card)

Expose running local/Docker dashboards to public HTTPS URLs using **Cloudflare Quick Tunnels**:

```bash
# Expose Streamlit Operations UI (:8501)
make tunnel-ui

# Expose Grafana Operational Dashboard (:3000)
make tunnel-grafana

# Expose FastAPI Serving API (:8000)
make tunnel-api
```

---

## 9. 24/7 Cloud Hosting: Hugging Face Spaces

Deploy the interactive Streamlit Operations Dashboard to a permanent, free 24/7 cloud container:

```bash
# Create Space on huggingface.co/new-space (SDK: Streamlit), then run:
bash scripts/deploy_to_hf.sh <your-space-name>
```

---

## 10. Verification & Runbooks

Run the live network end-to-end integration test against the deployment:
```bash
make test-e2e
```
Verifies all 9 stages: Readiness probe, health/metadata checks, live prediction, shadow telemetry, fail-closed fallback on stale timestamps (>300s), district coordination, drift webhooks, dynamic hot-reloading, and Prometheus metrics scraping.

