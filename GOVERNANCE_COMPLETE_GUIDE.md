# Model Governance, Fairness & Compliance — Complete Guide

> **In one sentence:** **Governance** ensures that **no AI model** can reach production without passing strict safety gates, **no single person** can bypass human-in-the-loop approvals (`RBAC`), **every action is tamper-evidently logged** in a SHA-256 hash chain, and **asset-group bias** is audited and debiased with **IBM AIF360**.

---

## 1. What Is MLOps Governance? (Plain English)

Think of Governance as the **legal, safety, and accountability layer** around the AI model:
1. **Safety & Policy Enforcement:** Prevents live hardware actuation (simulation/sandbox only) and blocks any model that violates cost, peak, comfort, or EV delivery limits.
2. **Access Control (`RBAC`):** Separates who can **view/use** (`Viewer`), who can **audit/test drift** (`Auditor`), and who can **approve/rollback production models** (`Approver`).
3. **Tamper-Evident Audit Trail:** Every login, prediction block, drift alert, retrain, approval, and rollback is written to a **hash-chained SQLite log** (`logs/governance.db`) — if anyone edits a past row, the hash chain breaks immediately.
4. **Fairness / Bias Audit (`IBM AIF360`):** Checks whether the controller treats residential batteries vs. commercial/EV assets fairly, and computes **Reweighing** weights to remove bias (`Disparate Impact → 1.000`, `Statistical Parity Difference → 0.000`).

---

## 2. UI Navigation & Every Card Explained

**Where to find it:** Left sidebar → **Governance** (`/app/govern`, coded in [static/simulator/js/page_governance.js](file:///c:/Users/katha/Downloads/MLOps/static/simulator/js/page_governance.js)), plus **Approvals** (`/app/approvals`) and **Audit & Access** (`/app/audit`).

### Top Header & Action Buttons
- **`Verify Audit Chain`:** Calls `GET /governance/audit/verify` to recompute every SHA-256 hash in the audit log from sequence `#1` to the latest entry and confirms **`Chain intact`** (or pinpoints the exact tampered sequence number).
- **`Approvals (N)`** *(Approver role only)*: Jumps to the **Approvals** queue (`/app/approvals`) to promote or reject staged models (like drift-triggered retrains in `RETRAIN_PENDING_APPROVAL`).

### Top 4 KPI Cards
1. **`Risk Tier` (`Sandboxed High`):** High-impact energy domain, strictly restricted to simulation/sandbox (`No hardware actuation`).
2. **`Active Policies` (`active / total`):** Number of enforced governance policies + total policy checks run and `0 violations`.
3. **`Audit Chain` (`Intact` / `Alert`):** Live cryptographic status of the hash-chained audit trail + total verified entries.
4. **`Registered Models`:** Total models tracked, how many are `awaiting approval`, and `open incidents`.

### Card 1: `Policies & Authoritative Sources` (`GET /governance/policies`)
- Maps each technical control (e.g., `[-1, 1]` + SOC safety projection, `<= 1.05×` cost/peak gate, fail-closed RBC fallback, simulation-only boundary) to its official standard/source (`EU AI Act`, `NIST AI RMF`, `IEEE`, `AGENTS.md`) and `mandatory` status.

### Card 2 (Collapsible): `Who Decides · Team & RACI Matrix` (`GET /governance/raci`)
- Shows team contributors and who is **R**esponsible, **A**ccountable, **C**onsulted, and **I**nformed at each ML lifecycle stage (Training, Compatibility, Drift Response, Promotion, Rollback).

### Card 3 (Collapsible): `Model Risk Classifications & Assessments` (`GET /governance/risks`)
- Distribution of models across `Low / Medium / High / Critical` risk tiers and who assessed each model.

### Card 4 (Collapsible): `Data Bias & Fairness Audit · IBM AIF360` (`GET /governance/fairness`)
- **Library & Algorithm:** Uses **`IBM AIF360`** (`BinaryLabelDatasetMetric` + `aif360.algorithms.preprocessing.Reweighing`) on real evaluation & district-coordination records ([src/governance/fairness.py](file:///c:/Users/katha/Downloads/MLOps/src/governance/fairness.py)).
- **`Before Debiasing` vs `After AIF360 Reweighing`:**
  - **DI (Disparate Impact):** Ratio of favorable outcomes (`cost_ratio <= 0.95`) between unprivileged assets (EV/commercial) and privileged assets (residential battery). **Ideal target = `1.000`** (industry 80% rule = `>= 0.80`).
  - **SPD (Statistical Parity Difference):** Difference in favorable outcome rates between groups. **Ideal target = `0.000`**.
- **Button — `Run AIF360 Reweighing`:** Recomputes instance weights live and shows the exact per-group `AIF360 Reweighing Weight` table (`Bias removed: Yes`).

### Card 5 (Collapsible): `RBAC Roles & Permissions` (`GET /governance/rbac/matrix`)
| Role | Permissions |
|---|---|
| **Viewer** | `use_model`, `view_observability`, `view_drift` |
| **Auditor** | `+ run_drift_lab`, `view_audit`, `export_reports` |
| **Approver** | `+ approve_models`, `reject_models`, `rollback_models`, `manage_serving` |

### Card 6: `Tamper-Evident Audit Trail` (`GET /governance/audit`)
- Shows the latest hash-chained events (`#`, `When`, `Category`, `Action`, `Actor`, `Target`, `Outcome`, `Hash`), plus **`Full Audit & Access →`** linking to `/app/audit`.

---

## 3. Thresholds & How They Were Decided

| Control / Metric | Threshold / Rule | Code Location | Why This Value |
|---|---|---|---|
| **Promotion Gate** | `cost <= 1.05×`, `peak <= 1.05×`, `discomfort = 0`, `unserved = 0` | [src/registry/gate.py#L24-L65](file:///c:/Users/katha/Downloads/MLOps/src/registry/gate.py#L24-L65) | Allows a tight **5%** operational tolerance on cost/peak while enforcing **zero** comfort or EV charging failures. |
| **Fairness Targets (`AIF360`)** | `DI → 1.000`, `SPD → 0.000` (favorable = `cost_ratio <= 0.95`) | [src/governance/fairness.py#L6-L39](file:///c:/Users/katha/Downloads/MLOps/src/governance/fairness.py#L6-L39) | Standard IBM AIF360 parity targets (`DI = 1.0`, `SPD = 0.0` means equal favorable treatment across residential and commercial/EV asset groups). |
| **Audit Chain Integrity** | SHA-256 `prev_hash + payload` | [src/governance/audit.py](file:///c:/Users/katha/Downloads/MLOps/src/governance/audit.py) | Cryptographic hash chaining guarantees any historical edit breaks verification immediately. |
| **Approver Identity** | Derived from verified JWT, never spoofable from request body | [src/serving/auth.py](file:///c:/Users/katha/Downloads/MLOps/src/serving/auth.py), [src/governance/rbac.py](file:///c:/Users/katha/Downloads/MLOps/src/governance/rbac.py) | Prevents privilege escalation or fake `approved_by` attribution. |

---

## 4. Proofs (How to Prove Governance Works Live)

### Proof 1 — Live UI Proof (`/app/govern`)
1. Click **`Verify Audit Chain`** at the top right → toast & banner confirm **`Chain intact`** across all hash-chained entries.
2. Expand **`Data Bias & Fairness Audit · IBM AIF360`** and click **`Run AIF360 Reweighing`** → show `After AIF360 Reweighing` achieving **`DI 1.000 · SPD 0.000` (`Bias removed: Yes`)** with computed per-group weights.
3. Expand **`RBAC Roles & Permissions`** and **`Who Decides · Team & RACI Matrix`** to show separation of duties (`Viewer` vs `Auditor` vs `Approver`).

### Proof 2 — Automated Test Suite Proof (`pytest`)
```powershell
C:\Users\katha\Desktop\MLOPs\.venv\python.exe -m pytest tests/test_registry.py tests/test_auth.py tests/test_rbac_and_ui.py -v
```
- `tests/test_registry.py` — proves `PromotionGate` blocks unsafe models, logs audit events, and supports rollback.
- `tests/test_auth.py` — proves JWT validation, RBAC enforcement, and that `approved_by` cannot be spoofed.

---

## 5. Spoken Presentation Script & Viva Q&A

### 45-Second Spoken Script (While Showing `/app/govern`)
> *"Our Governance page enforces three things before any AI model touches production:*
>
> *1. **Policy & Promotion Gates:** Every candidate model must stay within `1.05×` cost and peak with **zero** comfort or EV violations (`src/registry/gate.py`), and live actuation is strictly sandboxed.*
>
> *2. **Separation of Duties (`RBAC` + `RACI`):** Viewers can run predictions, Auditors can run drift labs and inspect logs, and only **Approvers** can promote or rollback models.*
>
> *3. **Tamper-Evident Audit + IBM AIF360 Fairness:** Every decision is stored in a SHA-256 hash-chained SQLite log (`Verify Audit Chain` confirms `Chain intact`), and we run **IBM AIF360 Reweighing** to verify equal treatment across residential batteries, EV chargers, and commercial assets (`DI = 1.000`, `SPD = 0.000`)."*

### Quick Follow-Up Answers
- **Q: *"What happens if someone edits the audit database directly?"*** → *"The SHA-256 hash chain breaks on that sequence number, and clicking **Verify Audit Chain** immediately flags `Chain broken`."*
- **Q: *"Can a drift alert automatically replace the production model?"*** → *"No — drift retraining only creates a staged candidate (`RETRAIN_PENDING_APPROVAL`). It must pass `PromotionGate` and receive **Approver** sign-off."*
- **Q: *"Why use IBM AIF360 here?"*** → *"To ensure our generalist controller doesn't favor residential batteries over EVs or commercial chillers; AIF360 measures Disparate Impact and computes exact Reweighing weights to debias the dataset."*
