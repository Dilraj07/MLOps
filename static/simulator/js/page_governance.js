/*
 * MLOps Governance Dashboard Pages (Part 1):
 * - gov_overview: Central Model Governance Overview
 * - gov_models: Model Identity, Registry & Lifecycle History
 * - gov_audit: Tamper-Evident Hash-Chained Audit Trail
 * - gov_lineage: Reproducibility & Experiment Lineage
 * - gov_rbac: Users, Roles, Resource Permissions & Access Requests
 * - gov_raci: RACI Accountability Matrix
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  const GOV_TABS = [
    { id: "gov_overview", label: "Overview" },
    { id: "gov_models", label: "Models & History" },
    { id: "gov_lineage", label: "Lineage & Compare" },
    { id: "gov_approvals", label: "Approvals" },
    { id: "gov_risks", label: "Risks" },
    { id: "gov_audit", label: "Audit Trail" },
    { id: "gov_violations", label: "Violations" },
    { id: "gov_policies", label: "Policies" },
    { id: "gov_cards", label: "Model Cards" },
    { id: "gov_incidents", label: "Incidents" },
    { id: "gov_raci", label: "Team & RACI" },
    { id: "gov_rbac", label: "RBAC & Access" },
  ];

  let activeGovTab = "gov_overview";
  let lastHubRoot = null;

  async function renderGovernanceHub(root, initialTab) {
    if (!root) return;
    lastHubRoot = root;
    if (initialTab && GOV_TABS.some((t) => t.id === initialTab)) {
      activeGovTab = initialTab;
    }
    root.innerHTML = `
      <div style="display:flex; flex-wrap:wrap; gap:6px; margin-top:14px; margin-bottom:16px; padding:8px; background:var(--surface, #fff); border:1px solid var(--border); border-radius:10px;" id="gov-tab-bar">
        ${GOV_TABS.map((t) => `
          <button type="button" class="btn btn--sm ${t.id === activeGovTab ? "btn--primary" : "btn--ghost"}" data-gov-tab="${t.id}">
            ${UI.esc(t.label)}
          </button>
        `).join("")}
      </div>
      <div id="gov-tab-content"><div class="empty-box">Loading…</div></div>
    `;

    root.querySelectorAll("[data-gov-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeGovTab = btn.dataset.govTab;
        renderGovernanceHub(root, activeGovTab);
      });
    });

    const contentEl = UI.$("gov-tab-content");
    const subRenderer = GOV_SUBPAGES[activeGovTab];
    if (subRenderer && contentEl) {
      await subRenderer(contentEl);
    }
  }

  const GOV_SUBPAGES = {};
  const registerGovTab = (id, fn) => {
    GOV_SUBPAGES[id] = fn;
    UI.registerPage(id, (root) => renderGovernanceHub(root, id));
  };

  UI.registerPage("governance", (root) => renderGovernanceHub(root, activeGovTab));

  // ── 1. Governance Overview ─────────────────────────────────────────
  registerGovTab("gov_overview", async (root) => {
    let data;
    try {
      data = await UI.api("/governance/overview");
    } catch (e) {
      root.innerHTML = `<div class="empty-box">Could not load governance overview: ${UI.esc(e.message)}</div>`;
      return;
    }
    const k = data.kpis || {};
    const st = k.by_stage || {};
    const rc = data.risk_classification || {};
    const cs = data.compliance_status || {};
    const pending = data.pending_approval_requests || [];
    const acts = data.recent_activities || [];

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Central Model Governance</p>
          <h1 class="page-header__title">Governance Overview</h1>
          <p class="page-header__sub">Live metrics computed directly from persisted governance database records.</p>
        </div>
        <div class="page-header__actions">
          <button class="btn btn--ghost" type="button" id="gov-go-models">Model Registry</button>
          <button class="btn btn--primary" type="button" id="gov-go-approvals">Approval Queue (${k.awaiting_approval ?? 0})</button>
        </div>
      </div>

      <section class="kpi-grid">
        <div class="kpi-card"><span class="kpi-card__label">Total Registered Models</span><span class="kpi-card__value">${k.total_models ?? 0}</span><span class="kpi-card__meta">Dev: ${st.development ?? 0} · Eval: ${st.evaluation ?? 0} · Staging: ${st.staging ?? 0} · Prod: ${st.production ?? 0}</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Awaiting Approval</span><span class="kpi-card__value">${k.awaiting_approval ?? 0}</span><span class="kpi-card__meta">Expired approvals: ${k.expired_approvals ?? 0}</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Failed Governance Checks</span><span class="kpi-card__value">${k.failed_governance_checks ?? 0}</span><span class="kpi-card__meta">${k.policy_violations ?? 0} total policy violations</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Incomplete Documentation</span><span class="kpi-card__value">${k.incomplete_documentation ?? 0}</span><span class="kpi-card__meta">Missing lineage: ${k.missing_lineage ?? 0} · Open incidents: ${k.open_incidents ?? 0}</span></div>
      </section>

      <section class="grid-asymmetric" style="margin-bottom:16px;">
        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Model Risk Classifications</h2><p class="card__sub">Distribution across registered models</p></div></div>
          <div class="table-wrap"><table class="data"><thead><tr><th>Risk Tier</th><th>Models</th></tr></thead><tbody>
            <tr><td><span class="badge badge--ok">Low</span></td><td class="num">${rc.low ?? 0}</td></tr>
            <tr><td><span class="badge badge--amber">Medium</span></td><td class="num">${rc.medium ?? 0}</td></tr>
            <tr><td><span class="badge badge--bad">High</span></td><td class="num">${rc.high ?? 0}</td></tr>
            <tr><td><span class="badge badge--bad">Critical</span></td><td class="num">${rc.critical ?? 0}</td></tr>
          </tbody></table></div>
        </div>
        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Compliance & Policy Enforcement</h2><p class="card__sub">${cs.active_policies ?? 0} of ${cs.total_policies ?? 0} policies active</p></div></div>
          <div class="table-wrap"><table class="data"><thead><tr><th>Metric</th><th>Count</th></tr></thead><tbody>
            <tr><td>Total Policy Evaluations</td><td class="num">${cs.total_evaluations ?? 0}</td></tr>
            <tr><td>Passing Evaluations</td><td class="num">${cs.passing_evaluations ?? 0}</td></tr>
            <tr><td>Failing Evaluations (Blocked)</td><td class="num">${cs.failing_evaluations ?? 0}</td></tr>
          </tbody></table></div>
        </div>
      </section>

      <section class="grid-asymmetric">
        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Pending Human Approvals</h2><p class="card__sub">Requests awaiting sign-off</p></div></div>
          ${pending.length ? `<div class="table-wrap"><table class="data"><thead><tr><th>Model</th><th>Action</th><th>Requester</th><th>Status</th></tr></thead><tbody>
            ${pending.map((p) => `<tr><td class="mono">${UI.esc(p.model_id)}</td><td>${UI.esc(p.requested_action)}</td><td class="mono">${UI.esc(p.requester)}</td><td><span class="badge badge--amber">${UI.esc(p.status)}</span></td></tr>`).join("")}
          </tbody></table></div>` : `<div class="empty-box">No pending human approval requests.</div>`}
        </div>
        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Recent Governance Activities</h2><p class="card__sub">Latest hash-chained audit events</p></div></div>
          ${acts.length ? `<div class="table-wrap" style="max-height:300px; overflow:auto;"><table class="data"><thead><tr><th>Time</th><th>Action</th><th>Actor</th><th>Target</th><th>Outcome</th></tr></thead><tbody>
            ${acts.map((a) => `<tr><td class="mono">${UI.esc((a.timestamp_iso || "").slice(0, 19))}</td><td>${UI.esc(a.action)}</td><td class="mono">${UI.esc(a.actor)}</td><td class="mono">${UI.esc(a.model_id || a.resource_id || "–")}</td><td><span class="badge ${a.outcome === "blocked" || a.outcome === "forbidden" ? "badge--bad" : "badge--ok"}">${UI.esc(a.outcome)}</span></td></tr>`).join("")}
          </tbody></table></div>` : `<div class="empty-box">No governance activities recorded yet.</div>`}
        </div>
      </section>
    `;

    UI.$("gov-go-models")?.addEventListener("click", () => window.EnergyGovTabs.refreshTab("gov_models"));
    UI.$("gov-go-approvals")?.addEventListener("click", () => window.EnergyGovTabs.refreshTab("gov_approvals"));
  });

  // ── 2. Model Registry & Lifecycle History ──────────────────────────
  registerGovTab("gov_models", async (root) => {
    let models = [];
    try {
      const res = await UI.api("/governance/models");
      models = res.models || [];
    } catch (e) {
      root.innerHTML = `<div class="empty-box">Error loading models: ${UI.esc(e.message)}</div>`;
      return;
    }

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Identity & Lifecycle</p>
          <h1 class="page-header__title">Model Registry & Lifecycle History</h1>
          <p class="page-header__sub">Select any model to reconstruct its full provenance, lineage, approvals, risks, and audit trail.</p>
        </div>
        <div class="page-header__actions" style="display:flex; gap:8px; align-items:center;">
          <button class="btn btn--ghost" type="button" id="gm-wandb-sync">Sync from W&B</button>
          <input id="gm-search" type="text" placeholder="Search model ID, owner, stage…" style="height:34px; padding:4px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
        </div>
      </div>

      <section class="card" style="margin-bottom:16px;">
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>Model ID</th><th>Name & Version</th><th>Owner</th><th>Stage</th><th>Deployment</th><th>Risk</th><th>Doc %</th><th>Actions</th></tr></thead>
            <tbody id="gm-tbody"></tbody>
          </table>
        </div>
      </section>

      <section class="card" id="gm-detail-card" hidden></section>
    `;

    const renderTable = () => {
      const q = (UI.$("gm-search")?.value || "").trim().toLowerCase();
      const rows = models.filter((m) => !q || JSON.stringify(m).toLowerCase().includes(q));
      UI.$("gm-tbody").innerHTML = rows.map((m) => `
        <tr>
          <td class="mono"><strong>${UI.esc(m.model_id)}</strong></td>
          <td>${UI.esc(m.name)} <small class="mono">v${UI.esc(m.version)}</small></td>
          <td class="mono">${UI.esc(m.owner)}</td>
          <td><span class="badge ${m.lifecycle_stage === "production" ? "badge--ok" : m.lifecycle_stage === "retired" ? "badge--bad" : "badge--amber"}">${UI.esc(m.lifecycle_stage)}</span></td>
          <td>${UI.esc(m.deployment_status)}</td>
          <td><span class="badge ${m.risk_tier === "high" || m.risk_tier === "critical" ? "badge--bad" : "badge--amber"}">${UI.esc(m.risk_tier)}</span></td>
          <td class="num">${Math.round((m.card_completeness || 0) * 100)}%</td>
          <td><button class="btn btn--ghost btn--sm gm-inspect-btn" data-id="${UI.esc(m.model_id)}">Inspect History</button></td>
        </tr>
      `).join("") || `<tr><td colspan="8" style="text-align:center;">No matching models.</td></tr>`;

      UI.$("gm-tbody").querySelectorAll(".gm-inspect-btn").forEach((btn) => {
        btn.addEventListener("click", () => loadModelDetail(btn.dataset.id));
      });
    };

    const loadModelDetail = async (modelId) => {
      const box = UI.$("gm-detail-card");
      box.hidden = false;
      box.innerHTML = `<div class="empty-box">Loading full lifecycle history for ${UI.esc(modelId)}…</div>`;
      try {
        const h = await UI.api(`/governance/models/${encodeURIComponent(modelId)}/history`);
        const m = h.model || {};
        const trs = h.lifecycle_transitions || [];
        const runs = (h.lineage && h.lineage.runs) || [];
        const evals = h.policy_evaluations || [];
        const approvals = h.approvals || [];

        box.innerHTML = `
          <div class="card__head">
            <div>
              <h2 class="card__title">${UI.esc(m.model_id)} — Complete Lifecycle Reconstruction</h2>
              <p class="card__sub">Creator: <code>${UI.esc(m.creator)}</code> · Owner: <code>${UI.esc(m.owner)}</code> · Architecture: ${UI.esc(m.architecture)} · Repo: ${UI.esc(m.source_repo)}</p>
            </div>
            <div style="display:flex; gap:8px;">
              <select id="gm-target-stage" style="height:32px; border-radius:6px; border:1px solid var(--border-strong); padding:0 8px;">
                <option value="staging">Promote → Staging</option>
                <option value="production">Promote → Production</option>
                <option value="monitoring">Move → Monitoring</option>
                <option value="retired">Retire Model</option>
              </select>
              <button class="btn btn--primary btn--sm" id="gm-transition-btn">Execute Transition (Enforced)</button>
            </div>
          </div>

          <h3 style="margin:12px 0 6px;">Lifecycle Transitions (${trs.length})</h3>
          <div class="table-wrap" style="margin-bottom:12px;"><table class="data"><thead><tr><th>From</th><th>To</th><th>Actor</th><th>Reason</th><th>Policy</th></tr></thead><tbody>
            ${trs.map((t) => `<tr><td>${UI.esc(t.from_stage)}</td><td><strong>${UI.esc(t.to_stage)}</strong></td><td class="mono">${UI.esc(t.actor)}</td><td>${UI.esc(t.reason)}</td><td><span class="badge badge--ok">${t.policy_check_passed ? "PASS" : "FAIL"}</span></td></tr>`).join("")}
          </tbody></table></div>

          <h3 style="margin:12px 0 6px;">Training Runs & Reproducibility (${runs.length})</h3>
          ${runs.length ? `<div class="table-wrap" style="margin-bottom:12px;"><table class="data"><thead><tr><th>Run ID</th><th>Git Commit</th><th>Dataset</th><th>Artifact SHA-256</th><th>Status</th></tr></thead><tbody>
            ${runs.map((r) => `<tr><td class="mono">${UI.esc(r.run_id)}</td><td class="mono">${UI.esc((r.git_commit || "–").slice(0, 12))}</td><td>${UI.esc(r.dataset_ref)}</td><td class="mono">${UI.esc((r.artifact_sha256 || "–").slice(0, 16))}</td><td><span class="badge badge--amber">${UI.esc(r.reproducibility_status)}</span></td></tr>`).join("")}
          </tbody></table></div>` : `<div class="empty-box">No training runs captured.</div>`}

          <h3 style="margin:12px 0 6px;">Approvals (${approvals.length}) & Policy Evaluations (${evals.length})</h3>
          <div class="table-wrap"><table class="data"><thead><tr><th>Policy</th><th>Action</th><th>Result</th><th>Evidence / Failure</th></tr></thead><tbody>
            ${evals.slice(0, 15).map((e) => `<tr><td class="mono">${UI.esc(e.policy_id)}</td><td>${UI.esc(e.action)}</td><td><span class="badge ${e.result === "pass" ? "badge--ok" : "badge--bad"}">${UI.esc(e.result)}</span></td><td>${UI.esc(e.failure_reason || e.evidence || "–")}</td></tr>`).join("") || `<tr><td colspan="4">No policy evaluations recorded yet.</td></tr>`}
          </tbody></table></div>
        `;

        UI.$("gm-transition-btn")?.addEventListener("click", async () => {
          const target = UI.$("gm-target-stage").value;
          try {
            await UI.post(`/governance/models/${encodeURIComponent(modelId)}/transition`, {
              target_stage: target,
              reason: `Dashboard lifecycle transition to ${target}`,
            });
            UI.toast(`Model ${modelId} transitioned to ${target}.`);
            await window.EnergyGovTabs.refreshTab("gov_models");
          } catch (err) {
            const msg = err.body?.detail?.failures
              ? err.body.detail.failures.map((f) => `${f.policy_id}: ${f.failure_reason}`).join(" | ")
              : err.message;
            UI.toast(`Blocked by Governance: ${msg}`, 7000);
            loadModelDetail(modelId);
          }
        });
      } catch (e) {
        box.innerHTML = `<div class="empty-box">Could not load history: ${UI.esc(e.message)}</div>`;
      }
    };

    UI.$("gm-search")?.addEventListener("input", renderTable);
    UI.$("gm-wandb-sync")?.addEventListener("click", async () => {
      try {
        const res = await UI.post("/governance/wandb/sync", {});
        if (res.synced) {
          UI.toast(`W&B Synced: ${res.runs_synced} new run(s) linked from ${res.project}.`);
          await window.EnergyGovTabs.refreshTab("gov_models");
        } else {
          UI.toast(`W&B Sync skipped: ${res.reason}`);
        }
      } catch (err) {
        UI.toast(`W&B Sync failed: ${err.message}`);
      }
    });
    renderTable();
  });

  // ── 3. Tamper-Evident Hash-Chained Audit Trail ─────────────────────
  registerGovTab("gov_audit", async (root) => {
    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Chain of Custody</p>
          <h1 class="page-header__title">Tamper-Evident Audit Trail</h1>
          <p class="page-header__sub">Append-only, SHA-256 hash-chained audit records with cryptographic integrity verification.</p>
        </div>
        <div class="page-header__actions">
          <button class="btn btn--primary" type="button" id="ga-verify-btn">Verify Hash Chain</button>
        </div>
      </div>

      <div id="ga-verify-banner" style="margin-bottom:16px;"></div>

      <section class="card">
        <div class="card__head">
          <div style="display:flex; gap:8px; flex-wrap:wrap;">
            <input id="ga-search" type="text" placeholder="Search actor, model, action, reason…" style="height:32px; padding:4px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <select id="ga-cat" style="height:32px; border:1px solid var(--border-strong); border-radius:6px; padding:0 8px;">
              <option value="all">All Categories</option>
              <option value="model">Model</option>
              <option value="lifecycle">Lifecycle</option>
              <option value="approval">Approval</option>
              <option value="policy">Policy</option>
              <option value="rbac">RBAC</option>
              <option value="lineage">Lineage</option>
              <option value="risk">Risk</option>
              <option value="incident">Incident</option>
              <option value="auth">Auth</option>
            </select>
            <button class="btn btn--ghost btn--sm" type="button" id="ga-filter-btn">Filter</button>
          </div>
        </div>
        <div class="table-wrap" style="max-height:460px; overflow:auto;">
          <table class="data">
            <thead><tr><th>Seq</th><th>Timestamp</th><th>Category</th><th>Action</th><th>Actor (Role)</th><th>Model / Resource</th><th>State</th><th>Outcome</th><th>Event Hash</th></tr></thead>
            <tbody id="ga-tbody"></tbody>
          </table>
        </div>
      </section>
    `;

    const loadEvents = async () => {
      const cat = UI.$("ga-cat").value;
      const q = UI.$("ga-search").value.trim();
      try {
        const res = await UI.api(`/governance/audit?category=${encodeURIComponent(cat)}&search=${encodeURIComponent(q)}&limit=200`);
        const events = res.events || [];
        UI.$("ga-tbody").innerHTML = events.map((e) => `
          <tr>
            <td class="num">${e.seq}</td>
            <td class="mono">${UI.esc((e.timestamp_iso || "").slice(0, 19))}</td>
            <td><span class="badge">${UI.esc(e.category)}</span></td>
            <td><strong>${UI.esc(e.action)}</strong></td>
            <td class="mono">${UI.esc(e.actor)} <small>(${UI.esc(e.actor_role)})</small></td>
            <td class="mono">${UI.esc(e.model_id || e.resource_id || "–")}</td>
            <td class="mono">${UI.esc(e.previous_state || "–")} → ${UI.esc(e.resulting_state || "–")}</td>
            <td><span class="badge ${e.outcome === "blocked" || e.outcome === "forbidden" ? "badge--bad" : "badge--ok"}">${UI.esc(e.outcome)}</span></td>
            <td class="mono" title="${UI.esc(e.event_hash)}">${UI.esc((e.event_hash || "").slice(0, 12))}…</td>
          </tr>
        `).join("") || `<tr><td colspan="9" style="text-align:center;">No audit events found.</td></tr>`;
      } catch (err) {
        UI.$("ga-tbody").innerHTML = `<tr><td colspan="9">Error: ${UI.esc(err.message)}</td></tr>`;
      }
    };

    UI.$("ga-filter-btn")?.addEventListener("click", loadEvents);
    UI.$("ga-verify-btn")?.addEventListener("click", async () => {
      try {
        const v = await UI.api("/governance/audit/verify");
        UI.$("ga-verify-banner").innerHTML = v.valid
          ? `<div class="card" style="border-color:var(--good); padding:12px 16px;"><strong>✓ Audit Chain Verified:</strong> ${v.checked_events} events verified. Latest hash: <code>${UI.esc((v.latest_hash || "").slice(0, 24))}…</code></div>`
          : `<div class="card" style="border-color:var(--bad); padding:12px 16px;"><strong>✗ Audit Tampering Detected:</strong> Broken at seq #${v.broken_at_seq} (${UI.esc(v.broken_event_id)}): ${UI.esc(v.reason)}</div>`;
      } catch (err) {
        UI.toast(`Verification failed: ${err.message}`);
      }
    });

    await loadEvents();
  });

  // ── 4. Reproducibility & Experiment Lineage ────────────────────────
  registerGovTab("gov_lineage", async (root) => {
    const { models } = await UI.api("/governance/models").catch(() => ({ models: [] }));
    const opts = (models || []).map((m) => `<option value="${UI.esc(m.model_id)}">${UI.esc(m.model_id)} (${UI.esc(m.lifecycle_stage)})</option>`).join("");

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Experiment Lineage</p>
          <h1 class="page-header__title">Reproducibility & Version Comparison</h1>
          <p class="page-header__sub">Inspect exact code commits, dataset checksums, seeds, and compare two model versions.</p>
        </div>
      </div>

      <section class="card" style="margin-bottom:16px;">
        <div class="card__head">
          <div><h2 class="card__title">Compare Two Model Versions</h2></div>
          <div style="display:flex; gap:8px; align-items:center;">
            <select id="gl-a" style="height:32px; border-radius:6px; border:1px solid var(--border-strong);">${opts}</select>
            <span>vs</span>
            <select id="gl-b" style="height:32px; border-radius:6px; border:1px solid var(--border-strong);">${opts}</select>
            <button class="btn btn--primary btn--sm" id="gl-cmp-btn" type="button">Compare</button>
          </div>
        </div>
        <div id="gl-cmp-out"><div class="empty-box">Select two models and click Compare to inspect code, dataset, hyperparameter, and metric diffs.</div></div>
      </section>
    `;

    UI.$("gl-cmp-btn")?.addEventListener("click", async () => {
      const a = UI.$("gl-a").value;
      const b = UI.$("gl-b").value;
      if (!a || !b) return;
      try {
        const res = await UI.api(`/governance/lineage/compare/${encodeURIComponent(a)}/${encodeURIComponent(b)}`);
        const fd = res.field_diffs || {};
        const mc = res.metric_comparison || {};
        UI.$("gl-cmp-out").innerHTML = `
          <div class="table-wrap"><table class="data"><thead><tr><th>Dimension</th><th>${UI.esc(a)}</th><th>${UI.esc(b)}</th></tr></thead><tbody>
            <tr><td>Reproducibility Status</td><td><span class="badge badge--amber">${UI.esc(res.run_a?.reproducibility_status || "missing")}</span></td><td><span class="badge badge--amber">${UI.esc(res.run_b?.reproducibility_status || "missing")}</span></td></tr>
            <tr><td>Artifact SHA-256</td><td class="mono">${UI.esc((res.run_a?.artifact_sha256 || "–").slice(0, 16))}</td><td class="mono">${UI.esc((res.run_b?.artifact_sha256 || "–").slice(0, 16))}</td></tr>
            <tr><td>Git Commit</td><td class="mono">${UI.esc((res.run_a?.git_commit || "–").slice(0, 12))}</td><td class="mono">${UI.esc((res.run_b?.git_commit || "–").slice(0, 12))}</td></tr>
            <tr><td>Python Version</td><td class="mono">${UI.esc(res.run_a?.python_version || "–")}</td><td class="mono">${UI.esc(res.run_b?.python_version || "–")}</td></tr>
            ${Object.entries(mc).map(([k, v]) => `<tr><td>Metric: ${UI.esc(k)}</td><td class="num">${UI.fmt(v.a, 4)}</td><td class="num">${UI.fmt(v.b, 4)}</td></tr>`).join("")}
            ${Object.entries(fd).map(([k, v]) => `<tr><td>Diff: ${UI.esc(k)}</td><td class="mono">${UI.esc(JSON.stringify(v.a))}</td><td class="mono">${UI.esc(JSON.stringify(v.b))}</td></tr>`).join("")}
          </tbody></table></div>
          <p class="card__sub" style="margin-top:8px;">Notes (${UI.esc(a)}): ${UI.esc(res.run_a?.reproducibility_notes || "–")}</p>
        `;
      } catch (err) {
        UI.toast(`Comparison failed: ${err.message}`);
      }
    });
  });

  // ── 5. Users, Roles & Permissions ──────────────────────────────────
  registerGovTab("gov_rbac", async (root) => {
    const [matRes, usrRes, reqRes] = await Promise.allSettled([
      UI.api("/governance/rbac/matrix"),
      UI.api("/governance/users"),
      UI.api("/governance/access-requests"),
    ]);
    const mat = matRes.status === "fulfilled" ? matRes.value : { roles: [], matrix: {} };
    const users = usrRes.status === "fulfilled" ? usrRes.value.users || [] : [];
    const reqs = reqRes.status === "fulfilled" ? reqRes.value.requests || [] : [];

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Access Control</p>
          <h1 class="page-header__title">Users, RBAC Roles & Access Requests</h1>
          <p class="page-header__sub">Backend-enforced role assignments, least-privilege defaults, and separation of duties.</p>
        </div>
      </div>

      <section class="grid-asymmetric" style="margin-bottom:16px;">
        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Assign User Role</h2><p class="card__sub">Persisted in SQLite; takes effect immediately</p></div></div>
          <div style="display:grid; gap:8px;">
            <input id="gr-handle" type="text" placeholder="@github_handle" style="height:34px; padding:4px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gr-name" type="text" placeholder="Display Name" style="height:34px; padding:4px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <select id="gr-role" style="height:34px; padding:4px 10px; border:1px solid var(--border-strong); border-radius:6px;">
              ${(mat.roles || []).map((r) => `<option value="${UI.esc(r)}">${UI.esc(r)}</option>`).join("")}
            </select>
            <button class="btn btn--primary" type="button" id="gr-save-user">Save User Role</button>
          </div>
        </div>
        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Assigned Users (${users.length})</h2></div></div>
          <div class="table-wrap" style="max-height:220px; overflow:auto;"><table class="data"><thead><tr><th>Handle</th><th>Role</th><th>Team</th></tr></thead><tbody>
            ${users.map((u) => `<tr><td class="mono">${UI.esc(u.handle)}</td><td><span class="badge badge--ok">${UI.esc(u.role)}</span></td><td>${UI.esc(u.team)}</td></tr>`).join("") || `<tr><td colspan="3">No custom user overrides yet.</td></tr>`}
          </tbody></table></div>
        </div>
      </section>

      <section class="card" style="margin-bottom:16px;">
        <div class="card__head"><div><h2 class="card__title">Access Requests (${reqs.length})</h2></div></div>
        <div class="table-wrap"><table class="data"><thead><tr><th>Requester</th><th>Requested Role</th><th>Justification</th><th>Status</th><th>Action</th></tr></thead><tbody>
          ${reqs.map((r) => `<tr>
            <td class="mono">${UI.esc(r.requester_handle)}</td>
            <td><span class="badge">${UI.esc(r.requested_role)}</span></td>
            <td>${UI.esc(r.justification)}</td>
            <td><span class="badge ${r.status === "approved" ? "badge--ok" : r.status === "rejected" ? "badge--bad" : "badge--amber"}">${UI.esc(r.status)}</span></td>
            <td>${r.status === "pending" ? `<button class="btn btn--primary btn--sm gr-acc-btn" data-id="${UI.esc(r.request_id)}" data-dec="approved">Approve</button> <button class="btn btn--danger btn--sm gr-acc-btn" data-id="${UI.esc(r.request_id)}" data-dec="rejected">Reject</button>` : "Reviewed"}</td>
          </tr>`).join("") || `<tr><td colspan="5">No access requests.</td></tr>`}
        </tbody></table></div>
      </section>

      <section class="card">
        <div class="card__head"><div><h2 class="card__title">Role Permission Matrix</h2></div></div>
        <div class="table-wrap" style="max-height:300px; overflow:auto;"><table class="data"><thead><tr><th>Role</th><th>Granted Permissions</th></tr></thead><tbody>
          ${Object.entries(mat.matrix || {}).map(([role, perms]) => `<tr><td class="mono"><strong>${UI.esc(role)}</strong></td><td class="mono" style="font-size:0.78rem;">${UI.esc(perms.join(", "))}</td></tr>`).join("")}
        </tbody></table></div>
      </section>
    `;

    UI.$("gr-save-user")?.addEventListener("click", async () => {
      try {
        await UI.post("/governance/users", {
          handle: UI.$("gr-handle").value,
          display_name: UI.$("gr-name").value,
          role: UI.$("gr-role").value,
        });
        UI.toast("User role saved.");
        window.EnergyGovTabs.refreshTab("gov_rbac");
      } catch (err) {
        UI.toast(`Failed: ${err.message}`);
      }
    });

    root.querySelectorAll(".gr-acc-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await UI.post(`/governance/access-requests/${b.dataset.id}/review`, { decision: b.dataset.dec, comment: "Reviewed in Governance UI" });
          UI.toast(`Access request ${b.dataset.dec}.`);
          window.EnergyGovTabs.refreshTab("gov_rbac");
        } catch (err) {
          UI.toast(`Error: ${err.message}`);
        }
      });
    });
  });

  // ── 6. RACI Accountability Matrix ──────────────────────────────────
  registerGovTab("gov_raci", async (root) => {
    const res = await UI.api("/governance/raci").catch(() => ({ assignments: [], stages: [], team_members: [] }));
    const items = res.assignments || [];
    const team = res.team_members || [];
    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Accountability</p>
          <h1 class="page-header__title">Governance Team & RACI Matrix</h1>
          <p class="page-header__sub">4 active governance contributors · Missing accountability: ${res.missing_accountability_count ?? 0} · Overdue: ${res.overdue_count ?? 0}</p>
        </div>
      </div>
      <section class="card" style="margin-bottom:16px;">
        <div class="card__head"><div><h2 class="card__title">Governance Team Contributions</h2><p class="card__sub">Verified roles and contributions across the platform</p></div></div>
        <div class="table-wrap"><table class="data"><thead><tr><th>Name</th><th>GitHub Handle</th><th>Governance Role</th><th>What They Did in Governance</th></tr></thead><tbody>
          ${team.map((m) => `<tr>
            <td><strong>${UI.esc(m.display_name)}</strong></td>
            <td class="mono">${UI.esc(m.handle)}</td>
            <td><span class="badge badge--ok">${UI.esc(m.role)}</span></td>
            <td>${UI.esc(m.governance_contribution)}</td>
          </tr>`).join("")}
        </tbody></table></div>
      </section>
      <section class="card">
        <div class="card__head"><div><h2 class="card__title">Lifecycle RACI Matrix</h2><p class="card__sub">R = Responsible · A = Accountable · C = Consulted · I = Informed</p></div></div>
        <div class="table-wrap"><table class="data"><thead><tr><th>Model</th><th>Lifecycle Stage</th><th>Responsible (R)</th><th>Accountable (A)</th><th>Consulted (C)</th><th>Informed (I)</th></tr></thead><tbody>
          ${items.map((r) => `<tr>
            <td class="mono">${UI.esc(r.model_id)}</td>
            <td><strong>${UI.esc(r.stage)}</strong></td>
            <td>${UI.esc(r.responsible || "MISSING")}</td>
            <td>${UI.esc(r.accountable || "MISSING")}</td>
            <td>${UI.esc(r.consulted || "–")}</td>
            <td>${UI.esc(r.informed || "–")}</td>
          </tr>`).join("")}
        </tbody></table></div>
      </section>
    `;
  });

  window.EnergyGovTabs = {
    registerGovTab,
    refreshTab: (tabId) => renderGovernanceHub(lastHubRoot, tabId || activeGovTab),
  };
})();
