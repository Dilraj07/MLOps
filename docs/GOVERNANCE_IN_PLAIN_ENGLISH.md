# EnergyRL governance in plain English

Imagine that the team has trained a cheaper controller. It looks good on a slide, but you are the person asked to approve it. Before you do, you need answers to several different questions. Which exact checkpoint was evaluated? Did it keep the water hot and the EV charged? Who trained it, who reviewed it, and can the same person approve it? If you approve it, how do you know that the server switched to those weights? If it makes things worse, what could you restore?

Governance is the collection of records, rules, permissions, and checks that make those questions answerable. EnergyRL runs in a **simulation and sandbox API**. Production describes a software serving stage here. The project’s physical deployment boundary sits outside the software release gate. This guide follows the checkout at `b56ae3b` and distinguishes implemented checks from policy catalog entries and operational expectations. [Pipeline companion](MLOPS_PIPELINE_IN_PLAIN_ENGLISH.md) · [Project rules](AGENTS.md)

## 1. Follow the evidence through the system

```mermaid
flowchart TD
    A[Training and evaluation] -->|Model ID, ZIP and measured KPIs| B[Serving candidate registry]
    A -->|Commit, dataset, seeds, run IDs and hashes| C[Governance lineage records]
    D[GitHub OAuth] -->|Verified identity and signed session| E[API role and permission checks]
    E -->|Authorized release decision| B
    E -->|Authorized governance operations| F[SQLite governance service]
    C -->|Run and artifact evidence| F
    G[Model card, policy, risk and human review] -->|Required evidence for lifecycle transition| F
    F -->|Transition or blocked decision| H[Governance audit chain]
    F -->|Stage metadata where sync is configured| I[W&B]
    B -->|Human approval and fresh gate result| J[API loads the checkpoint]
    J -->|Before and after serving fingerprints| K[Approvals dashboard]
    B -->|Release events and candidate history| L[Operational audit views]
    L -->|Incident and activity evidence| M[Operator reviews next action]
    M -->|Authorized request for eligible prior version| B
```

The important thing to point out is that the diagram has **different records for different facts**. The SQLite model record describes lifecycle, approvals, ownership, and risk. `models/registry_state.json` is the local pointer and release history used by FastAPI. W&B stores remote artifacts and metadata where available. Finally, the process currently serving has an actual loaded model. A row in one system does not prove the corresponding state in every other system. Before saying a release happened, check the serving identity as well as the release record. [Governance service](../src/governance/service.py) · [Serving registry](../src/registry/gate.py) · [Serving API](../src/serving/api.py)

## 2. What each page can prove

| Page or surface | What to point to | What it establishes |
| --- | --- | --- |
| `/app/governance` | Policy sources, governance counts, responsibilities, risk, fairness, role matrix, audit summary | What the project records and governs. Open the underlying evidence when a card is only a summary. |
| `/app/approvals` | Pending candidates, measured KPIs, gate result, available checkpoints, version view, release history, rollback, verification panel | Whether an eligible serving candidate can be reviewed and what the release response verified. |
| `/app/audit` | Operational event log and resource access log, filters and export | Actions, entries and outcomes captured by the underlying sources. Access logs explain who attempted a request, including denials. |
| `/governance/*` | Models, cards, policy versions, lineage, risk, approvals, incidents, roles, W&B sync | An API for detailed governance records and changes guarded by permissions. |
| `/registry/*`, `/ready`, `/serving/fingerprint` | Local candidate list and changes, the model loaded by a running instance, and its fingerprint | The evidence to use when asked which checkpoint the API actually serves. |

This matters in a demo. Start in Governance when you explain controls. Move to Approvals when you explain the release gate. End with Audit and the current serving model. A label or chart helps someone navigate. The endpoint response and records behind it are what support a claim. [Sidebar and route names](../static/simulator/js/core.js) · [Governance page](../static/simulator/js/page_governance.js) · [Approvals page](../static/simulator/js/page_approvals.js) · [Audit page](../static/simulator/js/page_audit.js)

## 3. Identity, session, and permission

**Authentication asks who you are. Authorization asks what you can do.** GitHub OAuth handles the first part. The browser starts at `/auth/github/login`. The service creates state used to correlate the request and callback, constructs the callback URL from configuration or the request origin, and sends the user to GitHub. At the callback it checks state, exchanges the authorization code, obtains the account identity, and resolves a project role. The service issues its own signed JWT session. GitHub does not make EnergyRL release decisions. [OAuth and session code](../src/serving/auth.py)

A JWT is a signed set of claims. Here the signature lets the service detect changes to the token, and expiration limits how long it can be used. A signature is different from encryption. The cookie path uses browser cookie protections and the API checks origins on cookie-authenticated mutations. Logout revocation uses a bounded in-process list. That list should not be described as a shared, permanent revocation service. The application also supports bearer tokens and specific machine routes that accept an API key. The permission check depends on the route. A machine credential is not interchangeable with a human release decision. [Auth settings and checks](../src/serving/auth.py) · [Auth tests](../tests/test_auth.py)

**RBAC** stands for role-based access control. The sidebar presents a smaller set of familiar responsibilities. Underneath, the code includes roles such as viewer, data scientist, ML engineer, ML platform engineer, model owner, model reviewer, auditor, governance officer, security admin, deployment approver, and platform admin, plus compatibility aliases like operator and approver. A viewer inspects model and monitoring information. An auditor has review and evidence duties. An approver is allowed to make the applicable model release decisions. Do not guess permissions from a role name. Inspect the actual permission matrix and route dependency. [Role matrix and grants](../src/governance/rbac.py) · [Route authorization](../src/serving/auth.py)

The project has two kinds of checks. A route can use a **minimum role level**. A governance endpoint can instead ask for a **named permission**, such as `view_audit`, `verify_audit`, or `register_models`. The governance subsystem records user roles, scoped grants and revocations, and access requests. Its role resolver can look up the current database role even when a session already exists. The role preview shown in the UI is for seeing a lower-access experience. It cannot raise a user above the assigned access. Hiding the Approvals link is convenient, but the security boundary is the server rejecting an unauthorized request or direct page access. [RBAC implementation](../src/governance/rbac.py) · [Permission dependencies](../src/serving/auth.py) · [Direct-URL and access tests](../tests/test_rbac_and_ui.py)

**If sign-in fails in the demo**, distinguish these cases. GitHub’s callback warning means the OAuth registration did not accept the callback used by the app. `localhost` and `127.0.0.1` are distinct callback hosts in this configuration. The app needs to start from the origin that matches its registration or configured callback. An API `401` usually indicates absent or invalid authentication. A `403` means the request failed an access check. If auth is deliberately disabled for a local sandbox, hostname access and UI role behavior should not be presented as proof of authenticated governance. [Callback resolver](../src/serving/auth.py) · [Local development runbook](runbooks/LOCAL_DEVELOPMENT.md)

## 4. What lives in the governance database

**SQLite** is an embedded relational database. The software manages it without a separate database server. It defaults to `logs/governance.db`, can use a configured path, runs versioned schema migrations, enables foreign keys, and uses write-ahead logging. When the application boots its governance service, it can seed default policies and project-wide responsibilities and import known model records from the repository. That bootstrap step is why an overview can contain records even before the current operator creates anything. To distinguish imported and newly recorded evidence, inspect the source, actor, and event timestamp. [Database and migrations](../src/governance/db.py) · [Bootstrap and model sync](../src/governance/service.py)

| Records | What they tell a reviewer |
| --- | --- |
| `models`, `model_versions`, `lifecycle_transitions` | Model identity, versions, stage changes, reasons and transition references. |
| `training_runs` | How a model was built, from which inputs, with which artifact identity. |
| `users`, `resource_permissions`, `access_requests` | Assigned access, resource-specific permissions and their reviews. |
| `raci_assignments` | Responsibility for stages such as data validation, approval, deployment, and incident response. |
| `governance_policies`, `policy_versions`, `policy_evaluations` | Current rules, historical versions, and checks performed against a specific model/action. |
| `approval_requests`, `approval_actions` | The request, changes to its status, who made the decision, and their comments. |
| `risk_assessments`, `risk_register`, `model_cards` | Assessed risk, individual open or mitigated risks, and documentation evidence. |
| `governance_incidents`, `incident_history`, `audit_events` | Incidents being managed, state changes, and the hash-chained audit record. |

The service recognizes development, training, evaluation, approval pending, staging, production, monitoring, and retired. Those values describe the governance lifecycle. An allowed stage change records the old stage, new stage, actor, reason, approval reference when supplied, and the policy outcome. A blocked stage change records the failed checks and leaves the stage as it was. Retirement has its own handler and history. Present the lifecycle record as governance evidence and use the local registry and runtime fingerprint for serving evidence. [Lifecycle, retirement and history](../src/governance/service.py) · [Lifecycle routes](../src/serving/governance_routes.py)

## 5. Policies, rules, and their sources

The policy catalogue separates a **source** from an **internal implementation rule**. A source might be a project requirement, standard, framework, or regulation cited by the project. A policy record also has applicability, ownership, version, review metadata, adoption rationale, and evidence. The engine examines the configured rule for the target stage, stores its result, and returns failures with remediation text. A catalogue entry with a `manual` rule is skipped by the automated evaluator. The documentation is valuable, but its presence alone does not constitute a compliance assessment or certification. [Policy catalogue and evaluator](../src/governance/policies.py)

| Seeded policy | Source named in the project | What the implementation checks or records |
| --- | --- | --- |
| `POL-INT-SAFETY-01` | EnergyRL internal safety requirements | Automated KPI check for cost, peak, discomfort and unserved energy. |
| `POL-INT-HITL-02` | Internal human review and separation of duties | Production policy looks for an approved, non-expired request for that model. Separation of duties is checked when approving a governance request. |
| `POL-ISO42001-DOC-03` | ISO/IEC 42001 | Staging or production requires a model card meeting the configured completeness threshold, default 80%. |
| `POL-ISO23894-RISK-04` | ISO/IEC 23894 | Staging or production needs a risk assessment and no critical open risks or open/investigating critical incidents. |
| `POL-NIST-RMF-05` | NIST AI Risk Management Framework | Production checks for a recorded training run with an artifact SHA-256. |
| `POL-CERTIN-LOG-06` | CERT-In directions cited in the catalogue | The rule records that the audit chain is active. The dedicated verifier performs the chain recomputation. The rule is no proof of a retention schedule. |
| `POL-DPDP-PRIV-07` | India’s DPDP framework cited in the catalogue | Manual catalogue entry for data minimization and operator identity safeguards. Actual access is enforced by authorization code. |
| `POL-ISO27001-RBAC-08` | ISO/IEC 27001 | Manual catalogue entry for least privilege and access review. The route and permission code is the testable control. |
| `POL-EUAI-BENCH-09` | EU AI Act readiness benchmark | Manual readiness entry. It does not determine legal applicability for a real deployment. |

For a cross-question about the exact clause or effective date, open the policy’s stored source link and distinguish what the project chose to adopt from what an authority requires. The software shows operational controls and evidence. It does not settle the legal status of an organization or deployment. The code’s default safety thresholds are project criteria for controlled scenarios and should be defended as such. [Seeded policy metadata](../src/governance/policies.py) · [Security and model risk design](11-security-and-governance.md)

## 6. Two approval paths and the serving gate

The **governance approval request** is a review object. It holds the model, requester, intended decision and associated evidence, review timing, and decision history. Actions include approve, reject, request changes, escalate, withdraw, and expire. On approval, the service checks that the requester is not approving their own request. For a high- or critical-risk model it also blocks creator self-approval. The approved request can become evidence for a later governance lifecycle change. An approval action on this object is not a call to load model weights. A later lifecycle transition can update local governance status and attempt a W&B stage sync when configured. [Governance approval actions](../src/governance/service.py) · [Separation of duties](../src/governance/rbac.py) · [W&B sync implementation](../src/governance/wandb_sync.py)

The approval request records the model version, expected role, and assigned approver when supplied. The endpoint checks the general `approve_models` permission, and the action handler applies the separation-of-duties check. The policy lookup for Production looks for an approved, unexpired request by model ID. It does not restrict that lookup to a matching checkpoint hash or requested action. Treat the extra fields as review context unless you can point to a check that enforces them. [Approval routes](../src/serving/governance_routes.py) · [Production policy lookup](../src/governance/policies.py)

The **serving candidate approval** in the Approvals queue is a different path. An authorized `/registry/approve` request identifies a pending candidate. The gate checks that the original checkpoint exists and reevaluates the candidate’s saved KPIs. The actor comes from the signed-in user when authentication is active. A successful decision updates the serving registry and reloads the model. The legacy serving endpoint enforces its own role, checkpoint and KPI checks. It does not automatically apply every policy in the SQLite lifecycle engine. The explicit Prefect onboarding helper also has a direct registry promotion path in the current code, so the project’s human approval policy and the behavior of each entry point should be discussed separately. [Serving candidate approval](../src/serving/api.py) · [Registry checks](../src/registry/gate.py) · [Onboarding integration](../src/pipeline/flows.py)

| Serving gate metric | Requirement | Why it matters |
| --- | --- | --- |
| Electricity cost ratio | At most `1.05` | Prevents more than a 5% cost increase against the defined reference on the measured scenario. |
| Daily peak ratio | At most `1.05` | A lower bill can still coincide with a damaging increase in peak demand. |
| Hot plus cold discomfort | Zero in the measured run | The model should not save money by missing the thermal service it is meant to provide. |
| Unserved EV energy | Zero in the measured run | A cheap schedule has little value if the EV leaves without the required charge. |
| Candidate checkpoint | File at the registered path | A JSON evaluation records metrics. The ZIP is what the API loads. |

The four KPI checks are conjunctive. One failure blocks a passing outcome. A gate pass is evidence under the evaluation’s assets, horizons, seeds, and reference. It is not a proof for every unseen site. Runtime projection and fail-closed fallback still operate on each request because a gate-passing model can face bad input or an infeasible action later. [KPI evaluator](../src/training/train_generalist_runner.py) · [Gate tests](../tests/test_registry.py) · [Runtime shadow checks](../src/serving/shadow_mode.py)

## 7. Prove the checkpoint switch and explain rollback

Before a release, the API can read the loaded model identity and fingerprint. After a successful gate and registry update, it loads the selected model and reads the evidence again. The proof panel can show the model ID, path, file SHA-256, load time, eight deterministic probe actions, and a heatwave replay for compatible checkpoints. The hash identifies checkpoint bytes read at the path, while the probe actions come from the model object in memory. The UI’s **Verified in Memory** badge requires both snapshots to identify the expected models. If evidence is missing or mismatched, it marks verification unavailable. The evidence is operational verification, not a cryptographic attestation of the entire process. [Fingerprint and approval handlers](../src/serving/api.py) · [Proof panel](../static/simulator/js/page_approvals.js)

The project hit two real examples. `generalist_v3_s55` passed its saved evaluation, but the checkpoint file was missing, so the queue could not approve it. Storing the matching ZIP restored its eligibility. `generalist_v3_s11` still failed on peak and discomfort even when its ZIP was present. A later approval of s55 loaded successfully, but the approval response omitted the before/after snapshots the browser expected. The UI originally labeled the blank evidence panel as verified. The fix added the missing response fields and made the badge depend on the snapshots. An uncaptured historical before-snapshot cannot be reconstructed from the current process. [s55 evaluation](../models/generalist_v3_s55_eval.json) · [s11 evaluation](../models/generalist_v3_s11_eval.json) · [Approval regression test](../tests/test_closed_loop.py)

For **rollback**, the Approvals page asks which earlier measured Production version has a local checkpoint and still passes the gate. An approver confirms the target and reason. The API rechecks it, switches the pointer, reloads, and returns fingerprints. A failed prior version or a version without weights is ineligible. Rejected candidates remain different from eligible previous Production versions. A successful train run, registry write, W&B alias change, or container publication cannot by itself prove an in-memory switch. If a reload fails after a registry write, inspect both records and the live process before claiming the release completed. [Rollback eligibility and activation](../src/registry/gate.py) · [Release runbook](runbooks/RELEASE_AND_ROLLBACK.md)

## 8. RACI, risk, cards, and lineage

**RACI** maps responsibilities across the lifecycle. Responsible does the work. Accountable owns the outcome. Consulted gives input. Informed receives updates. The seeded stages span dataset acquisition, validation, features, development, training, evaluation, fairness, security, documentation, governance review, approval, deployment, monitoring, incidents, and retirement. An asterisk model ID marks a project-wide assignment. A model-specific assignment can describe that model’s responsibility. RACI is documentation for who should do what. RBAC is the technical control over what their account can do. [RACI stages and service](../src/governance/service.py)

A **risk assessment** is a structured review of a model and its use. A **risk register** tracks individual issues, severity, status, ownership and mitigation. An **incident** is a tracked event that occurred and needs follow-up. A possible failure and an actual event can have related entries, but they tell different stories. The critical-risk policy checks explicit statuses in the database, so an open critical risk and a critical incident under investigation can block a transition. A low-risk label does not waive a failed KPI check. [Risk and incident service](../src/governance/service.py) · [Incident response runbook](runbooks/INCIDENT_RESPONSE.md)

A **model card** documents what a model is for, what it should never be used for, what data and evaluation support it, and who owns it. The service checks 11 required fields. They are description, intended use, out-of-scope use, training data, evaluation datasets, limitations, known biases, ethical considerations, security considerations, deployment constraints, and owner. The completeness score is the fraction of those fields filled in. A 100% score means all fields are populated. It does not review whether they are accurate. [Model card and completeness calculation](../src/governance/service.py)

**Lineage** tells the history of the artifact. It can record the Git commit and working-tree status, dataset reference and checksum where available, configuration, seeds, framework versions, hardware, external run IDs, and checkpoint SHA-256. It labels evidence reproducible, partial, or incomplete. The reproducible classification checks for clean Git metadata, seeds, dataset checksum and artifact checksum. A directory or synthetic environment may lack a dataset file checksum. Capturing metadata helps repeat the run but does not ensure bit-for-bit matching, particularly across different hardware or floating-point kernels. Use the comparison endpoint to explain exactly which inputs changed between models. [Lineage and run comparison](../src/governance/lineage.py) · [Example model manifest](schemas/model-manifest.example.yaml)

### Model explainability

**Model Explainability** runs a 24-hour residential battery replay with the active policy. Feature importance ranks the five battery input groups by their average absolute Shapley contribution. The hourly chart shows signed contributions for one requested action, relative to the average action across the replay. The calculation checks every combination of input groups and uses the same 24 observations as its reference. Asset descriptors and padding stay fixed. These results describe the selected battery scenario and the request before safety projection. [Replay explanation](../src/serving/governance_explain.py)

## 9. What the fairness audit measures

Run `python -m scripts.run_fairness_metrics --demo` from the repository root to print the report with IBM AIF360. The project report includes statistical parity difference and the standard deviation of the two group outcome rates. The optional demo prints equal opportunity difference using synthetic paired labels because the current project audit has one outcome label per row.

**Run and log reweighing** recalculates the report and appends a governance audit event with the requester, calculation method, sample sources, and before/after statistical parity difference. The results shown on page load are a preview.

The fairness question here is whether simulated groups receive favorable outcomes at comparable rates under the selected definitions. **IBM AIF360** accepts a table with a binary group field and a favorable/unfavorable outcome. The code can also use a NumPy implementation of the reweighing calculation if AIF360 is unavailable. Its inputs combine rows from saved per-asset evaluations with rows from a simulated 24-hour district dispatch. Per-asset evaluation rows are favorable at a cost ratio at or below `0.95`. District rows are favorable when curtailment is at or below `0.5 kW`. Those are source-specific tests. The pooled audit combines them under a single label, so always disclose which rows are being compared. [Fairness inputs and methods](../src/governance/fairness.py)

The UI describes two proxy groups, battery or residential versus EV, thermal, or commercial. In the evaluation path the implementation checks for `battery` or `residential` in the family string, so check the actual input labels before assuming every electrical-storage record belongs to the named battery group. In district rows the grouping uses the building ID. These are infrastructure groupings. They do not measure demographic fairness. [Group assignment implementation](../src/governance/fairness.py)

**Statistical parity difference** is the unprivileged favorable rate minus the privileged favorable rate. **Disparate impact** is the first rate divided by the second. If the rates are 40% and 80%, the difference is `−0.40` and the ratio is `0.50`. Equal rates give difference `0` and ratio `1` when the denominator is positive. Ratios with a zero denominator need care. This report can use a fallback display value. **Reweighing** changes the contribution of each group/outcome combination to the analysis. The model weights, actual commands and recorded outcomes are untouched by that calculation. Lower disparity after reweighing is evidence about the weighted table. Demonstrating less disparity in a deployed policy would require training or changing the policy and evaluating it on new, appropriately grouped scenarios. [Metrics and fallback](../src/governance/fairness.py) · [Fairness tests](../tests/test_fairness.py)

## 10. Audit records and the limits of the hash chain

The SQLite audit event records an actor, role, action, resource, timestamp, previous and resulting state when supplied, reason, outcome, and linked details. The service folds a normalized representation of the event and the previous event’s hash into a new **SHA-256** digest. The next row links to that digest. Verification reads the events in order, checks the links and recomputes the hashes. The database also has triggers that reject ordinary updates or deletes to the audit table. This is **tamper-evident** under the recorded chain. It is not a guarantee against an administrator with unrestricted access rewriting the database and all hashes, unless independent anchors and storage controls are also in place. [Audit hashing and verification](../src/governance/audit.py) · [Audit triggers](../src/governance/db.py)

The operational Audit page assembles evidence from multiple places, including JSON Lines logs and registry activity. A JSONL file stores one event per line and is convenient for local inspection and export. Its presence does not give it the same cryptographic properties as the SQLite chain. Use `/governance/audit/verify` when asked whether the stored chain verifies. Use the operational log and serving fingerprint when asked what a recent release did. A verified hash chain establishes consistency of recorded events. It cannot establish that an event that was never recorded actually happened. [Operational audit store](../src/serving/audit_store.py) · [Verification endpoint](../src/serving/governance_routes.py) · [Verification and tamper tests](../tests/test_governance.py)

## 11. A practical demo and how to defend the evidence

1. Open `/app/governance` while signed in with an appropriate role. Pick the KPI gate policy and one external reference. Explain which one is tested automatically and which outcome needs a human review.
2. Open the role matrix. Describe an auditor and an approver. If demonstrating permissions on a dedicated sandbox, show a forbidden action with a lower role and the corresponding permitted read.
3. Open `/app/approvals`. Point to cost, peak, discomfort and unserved energy. Use the s55 and s11 history to explain file presence versus gate results. An already approved example can be discussed from the records without changing the active checkpoint.
4. Show the serving fingerprint or readiness identity and the release history. For a real transition demo, use an authorized sandbox and an eligible artifact. Only claim verification after the response evidence matches the expected transition.
5. Open the fairness report and quote the data source, group definitions and before/after metrics. Explain what changes when the report reweights rows. Open the audit verification result and distinguish it from the operational event list.

For code evidence, use [governance tests](../tests/test_governance.py), [OAuth tests](../tests/test_auth.py), [route access tests](../tests/test_rbac_and_ui.py), [candidate eligibility tests](../tests/test_registry.py), [closed-loop approval tests](../tests/test_closed_loop.py), and [rollback tests](../tests/test_rollback.py). A test that uses fixtures establishes the code’s behavior under those fixtures. It does not prove that a particular live account, W&B artifact, or remote deployment is configured correctly.

## 12. Viva cross-questions

| Question | Answer you can give |
| --- | --- |
| Why have both approval and a numerical gate? | A gate rejects measured failures. A human judges whether the evidence, risk, intended use, and release timing justify the change. |
| Can a good average cost hide a problem? | Yes. Peak demand, discomfort, and EV delivery are checked separately. You should also inspect the per-asset metrics. |
| Why is a passing model greyed out? | A candidate needs both a passing gate and its original checkpoint file. Status indicates what stage it is in, while eligibility reflects whether it can be approved now. |
| Can a viewer approve using a bookmarked URL or a disabled button? | The API authorizes the actual request. The browser’s hidden control is only a presentation choice. |
| Can the model author approve? | The SQLite approval action blocks requester self-approval and high/critical-risk creator self-approval. The serving registry path has its own access and gate checks, so cite the exact route. |
| Did approval in SQLite switch production? | That approval supplies a record for lifecycle review. Check the serving registry and loaded checkpoint for an actual runtime switch. |
| Why did a `Production` alias exist but the UI show another model? | An artifact alias, workflow stage, registry pointer, and loaded process are separate. Check the instance’s readiness and fingerprint. |
| What if the registry points at a broken or missing file? | Check the reload outcome. Pointer state and loaded state can diverge after a failure. A valid ZIP and fingerprint provide stronger evidence than the pointer alone. |
| What happens when the previous model fails the current gate? | The measured rollback workflow looks for an earlier eligible version. If no measured, passing checkpoint is available, rollback is unavailable. |
| Why eight probes if you already have SHA-256? | The file hash identifies checkpoint bytes. Probes sample what the loaded policy emits. Their purposes differ, and eight examples are not a full policy equivalence proof. |
| Can you regenerate the missing before-snapshot? | You can inspect the current checkpoint and historical registry records. A former process snapshot must have been captured at the time to count as before evidence. |
| How do you tell a fake audit row from actual activity? | Check the entry’s source, actor and timestamps, compare it with registry and serving records, and verify the SQLite chain. Seeded or example data should be identified as such. |
| What stops a database administrator changing the chain? | Triggers block normal row edits and verification catches inconsistent links. Protection against a full privileged rewrite needs independent storage or anchoring. |
| Is data protection satisfied because data is synthetic? | The simulation input and operator identity have different privacy profiles. GitHub handles, access logs, and audit exports still require appropriate access and retention controls. |
| Why is the risk gate separate from the KPI gate? | A model can produce good numerical results and still have missing assessment, incomplete lineage, or an unresolved incident. |
| Is an 80% model card a good model? | That threshold is a documentation check. It says nothing on its own about controller performance or the accuracy of the card. |
| Is the project ISO certified or legally compliant? | The catalogue records source references and implemented or manual controls. Certification and legal applicability require separate evidence and review. |
| Does reweighing make the EV controller fair? | Reweighing can reduce measured disparity on the audit table. An improvement in controller behavior needs a changed model and a fresh evaluation. |
| What do you need to reproduce a version? | Code revision, dataset or simulation configuration, training parameters and seeds, runtime details, evaluation protocol, and the artifact identity. |
| What happens after drift? | Drift can trigger investigation or training. The candidate still needs evaluation, a passing gate, a checkpoint, and human serving approval. |
| Can you connect this to an actual charger tomorrow? | The repository is sandbox-only. A physical control deployment would require an independent engineering and safety case beyond this pipeline. |

### A short spoken answer

> I treat governance as the evidence behind every release decision. GitHub tells us who is signed in, and the API checks what their role may do. SQLite keeps model cards, risks, responsibilities, and approvals. The serving registry has its own gate and checkpoint checks before a human can release a model. I verify the switch with the checkpoint and policy fingerprints from the running API, then use the audit trail to show who made the decision. An alert can create a candidate, but the alert is not an approval.
