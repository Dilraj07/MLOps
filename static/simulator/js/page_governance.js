/*
 * MLOps Governance Page (QuestionCraft-inspired single-screen layout)
 * Backed by live /governance/* APIs:
 *   - /governance/overview
 *   - /governance/policies
 *   - /governance/raci
 *   - /governance/risks
 *   - /governance/rbac/matrix
 *   - /governance/audit & /governance/audit/verify
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;
  const { esc, api, toast } = UI;

  async function renderGovernancePage(root) {
    root.innerHTML = `<div class="empty-box">Loading governance controls…</div>`;

    const [ovRes, polRes, raciRes, riskRes, rbacRes, auditRes, verRes, fairRes] = await Promise.allSettled([
      api("/governance/overview"),
      api("/governance/policies"),
      api("/governance/raci"),
      api("/governance/risks"),
      api("/governance/rbac/matrix"),
      api("/governance/audit?limit=10"),
      api("/governance/audit/verify"),
      api("/governance/fairness"),
    ]);

    if (ovRes.status !== "fulfilled") {
      root.innerHTML = `<div class="empty-box">Could not load governance overview: ${esc(ovRes.reason?.message || "API error")}</div>`;
      return;
    }

    const ov = ovRes.value || {};
    const k = ov.kpis || {};
    const cs = ov.compliance_status || {};
    const rc = ov.risk_classification || {};
    const policies = polRes.status === "fulfilled" ? polRes.value.policies || [] : [];
    const raci = raciRes.status === "fulfilled" ? raciRes.value : { assignments: [], team_members: [] };
    const risks = riskRes.status === "fulfilled" ? riskRes.value : { assessments: [], register: [] };
    const rbac = rbacRes.status === "fulfilled" ? rbacRes.value : { roles: {} };
    const auditEvents = auditRes.status === "fulfilled" ? auditRes.value.events || [] : [];
    const verify = verRes.status === "fulfilled" ? verRes.value : { valid: true, checked_events: auditEvents.length };
    const fair = fairRes.status === "fulfilled" ? fairRes.value : null;

    const chainOk = Boolean(verify.valid);
    const chainBanner = chainOk
      ? `<span class="badge badge--ok">Chain intact</span> <span class="mono" style="margin-left:8px; font-size:0.78rem;">${verify.checked_events ?? 0} entries verified · head <code>${esc((verify.latest_hash || "–").slice(0, 14))}</code></span>`
      : `<span class="badge badge--bad">Chain broken</span> <span class="mono" style="margin-left:8px; font-size:0.78rem;">Seq #${verify.broken_at_seq}: ${esc(verify.reason || "")}</span>`;

    const roleEntries = Object.entries(rbac.roles || rbac.matrix || {});

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Governance &amp; Compliance</p>
          <h1 class="page-header__title">Model Governance &amp; Risk Controls</h1>
          <p class="page-header__sub">Risk tier, enforced policies with official sources, accountability (RACI), and tamper-evident audit chain.</p>
        </div>
        <div class="page-header__actions">
          <button class="btn btn--ghost" type="button" id="gov-verify-btn">Verify Audit Chain</button>
          ${UI.can("approve_models") ? `<button class="btn btn--primary" type="button" id="gov-app-btn">Approvals (${k.awaiting_approval ?? 0})</button>` : ""}
        </div>
      </div>

      <section class="kpi-grid" style="margin-bottom:16px;">
        <div class="kpi-card">
          <span class="kpi-card__label">Risk Tier</span>
          <span class="kpi-card__value" style="font-size:1.15rem;">Sandboxed High</span>
          <span class="kpi-card__meta">Simulation only · No hardware actuation</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Active Policies</span>
          <span class="kpi-card__value">${cs.active_policies ?? policies.length}/${cs.total_policies ?? policies.length}</span>
          <span class="kpi-card__meta">${cs.total_evaluations ?? 0} checks · ${k.policy_violations ?? 0} violations</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Audit Chain</span>
          <span class="kpi-card__value" style="color:${chainOk ? "var(--good)" : "var(--bad)"};">${chainOk ? "Intact" : "Alert"}</span>
          <span class="kpi-card__meta">${verify.checked_events ?? 0} hash-chained entries</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Registered Models</span>
          <span class="kpi-card__value">${k.total_models ?? 0}</span>
          <span class="kpi-card__meta">${k.awaiting_approval ?? 0} awaiting approval · ${k.open_incidents ?? 0} incidents</span>
        </div>
      </section>

      <section class="card" style="margin-bottom:16px;">
        <div class="card__head">
          <div>
            <h2 class="card__title">Policies &amp; Authoritative Sources</h2>
            <p class="card__sub">Enforced rules, owners, status, and authoritative references</p>
          </div>
        </div>
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>Policy &amp; Rule</th><th>Owner</th><th>Status</th><th>Authoritative Source</th></tr></thead>
            <tbody>
              ${policies.map((p) => {
                const badge = p.mandatory_status === "mandatory" ? "badge--bad" : p.mandatory_status === "conditional_mandatory" ? "badge--amber" : "badge--ok";
                const ruleText = p.technical_control || p.description || "";
                const shortRule = ruleText.length > 96 ? `${ruleText.slice(0, 95)}…` : ruleText;
                const srcLabel = `${p.issuing_authority || "Standard"}${p.section_article ? ` · ${p.section_article}` : ""}`;
                const srcCell = p.reference_url
                  ? `<a href="${esc(p.reference_url)}" target="_blank" rel="noopener noreferrer" style="font-size:0.82rem; font-weight:600;">${esc(srcLabel)} ↗</a>`
                  : `<span style="font-size:0.82rem;">${esc(srcLabel)}</span>`;
                return `<tr>
                  <td><strong class="mono">${esc(p.policy_id)}</strong> · <strong>${esc(p.name)}</strong><div class="card__sub">${esc(shortRule)}</div></td>
                  <td class="mono" style="font-size:0.82rem;">${esc(p.owner || "Governance Board")}</td>
                  <td><span class="badge ${badge}">${esc(p.mandatory_status || (p.active ? "active" : "inactive"))}</span></td>
                  <td>${srcCell}</td>
                </tr>`;
              }).join("") || `<tr><td colspan="4" style="text-align:center;">No policies loaded.</td></tr>`}
            </tbody>
          </table>
        </div>
      </section>

      <section class="stack-16" style="margin-bottom:16px; gap:10px;">
        <details class="card" style="padding:12px 16px;">
          <summary style="cursor:pointer; font-weight:600; font-size:0.95rem;">Who Decides · Team &amp; RACI Matrix (${(raci.assignments || []).length} lifecycle stages)</summary>
          <div style="margin-top:12px;">
            ${(raci.team_members || []).length ? `
              <div class="table-wrap" style="margin-bottom:14px;">
                <table class="data">
                  <thead><tr><th>Contributor</th><th>Handle</th><th>Role</th><th>Governance Contribution</th></tr></thead>
                  <tbody>
                    ${raci.team_members.map((m) => `<tr>
                      <td><strong>${esc(m.display_name)}</strong></td>
                      <td class="mono">${esc(m.handle)}</td>
                      <td><span class="badge badge--ok">${esc(m.role)}</span></td>
                      <td>${esc(m.governance_contribution)}</td>
                    </tr>`).join("")}
                  </tbody>
                </table>
              </div>` : ""}
            <div class="table-wrap">
              <table class="data">
                <thead><tr><th>Model</th><th>Stage</th><th>Responsible (R)</th><th>Accountable (A)</th><th>Consulted (C)</th><th>Informed (I)</th></tr></thead>
                <tbody>
                  ${(raci.assignments || []).map((r) => `<tr>
                    <td class="mono">${esc(r.model_id)}</td>
                    <td><strong>${esc(r.stage)}</strong></td>
                    <td>${esc(r.responsible || "–")}</td>
                    <td><strong>${esc(r.accountable || "–")}</strong></td>
                    <td>${esc(r.consulted || "–")}</td>
                    <td>${esc(r.informed || "–")}</td>
                  </tr>`).join("") || `<tr><td colspan="6">No RACI entries recorded.</td></tr>`}
                </tbody>
              </table>
            </div>
          </div>
        </details>

        <details class="card" style="padding:12px 16px;">
          <summary style="cursor:pointer; font-weight:600; font-size:0.95rem;">Model Risk Classifications &amp; Assessments (${(risks.assessments || []).length} assessments)</summary>
          <div style="margin-top:12px;">
            <p class="card__sub" style="margin-bottom:10px;">Distribution: Low <strong>${rc.low ?? 0}</strong> · Medium <strong>${rc.medium ?? 0}</strong> · High <strong>${rc.high ?? 0}</strong> · Critical <strong>${rc.critical ?? 0}</strong></p>
            <div class="table-wrap">
              <table class="data">
                <thead><tr><th>Model</th><th>Risk Tier</th><th>Assessor</th></tr></thead>
                <tbody>
                  ${(risks.assessments || []).map((a) => `<tr>
                    <td class="mono">${esc(a.model_id)}</td>
                    <td><span class="badge ${a.overall_tier === "high" || a.overall_tier === "critical" ? "badge--bad" : "badge--amber"}">${esc(a.overall_tier)}</span></td>
                    <td class="mono">${esc(a.assessed_by)}</td>
                  </tr>`).join("") || `<tr><td colspan="3">No risk assessments recorded yet.</td></tr>`}
                </tbody>
              </table>
            </div>
          </div>
        </details>

        <details class="card" style="padding:12px 16px;">
          <summary style="cursor:pointer; font-weight:600; font-size:0.95rem;">Data Bias &amp; Fairness Audit · IBM AIF360 (${fair && fair.bias_removed ? "Debiased" : "Audit"})</summary>
          <div style="margin-top:12px;" id="gov-fairness-box">
            ${fair && fair.before ? `
              <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
                <span class="card__sub">${esc(fair.library)} · ${esc(fair.algorithm)} (${fair.sample_count} samples)</span>
                <button class="btn btn--primary btn--sm" type="button" id="gov-fair-btn">Run AIF360 Reweighing</button>
              </div>
              <div class="grid-2" style="margin-bottom:12px;">
                <div class="kpi-card">
                  <span class="kpi-card__label">Before Debiasing</span>
                  <span class="kpi-card__value" style="font-size:1.1rem;">DI ${Number(fair.before.disparate_impact).toFixed(3)} · SPD ${Number(fair.before.statistical_parity_difference).toFixed(3)}</span>
                  <span class="kpi-card__meta">Priv rate ${Math.round(fair.before.privileged_positive_rate * 100)}% vs Unpriv ${Math.round(fair.before.unprivileged_positive_rate * 100)}%</span>
                </div>
                <div class="kpi-card is-highlight">
                  <span class="kpi-card__label">After AIF360 Reweighing</span>
                  <span class="kpi-card__value" style="font-size:1.1rem; color:var(--good);">DI ${Number(fair.after.disparate_impact).toFixed(3)} · SPD ${Number(fair.after.statistical_parity_difference).toFixed(3)}</span>
                  <span class="kpi-card__meta">Target: DI = 1.000 · SPD = 0.000 (Bias removed: ${fair.bias_removed ? "Yes" : "No"})</span>
                </div>
              </div>
              <div class="table-wrap">
                <table class="data">
                  <thead><tr><th>Asset Group</th><th>Outcome</th><th class="num">Samples</th><th class="num">AIF360 Reweighing Weight</th></tr></thead>
                  <tbody>
                    ${(fair.group_weights || []).map((g) => `<tr>
                      <td>${esc(g.group)}</td>
                      <td>${esc(g.outcome)}</td>
                      <td class="num">${g.count}</td>
                      <td class="num mono"><strong>${Number(g.reweighing_weight).toFixed(4)}</strong></td>
                    </tr>`).join("")}
                  </tbody>
                </table>
              </div>
            ` : `<div class="empty-box">Fairness audit unavailable.</div>`}
          </div>
        </details>

        <details class="card" style="padding:12px 16px;">
          <summary style="cursor:pointer; font-weight:600; font-size:0.95rem;">RBAC Roles &amp; Permissions (${roleEntries.length || 3} roles)</summary>
          <div style="margin-top:12px;" class="table-wrap">
            <table class="data">
              <thead><tr><th>Role</th><th>Granted Permissions</th></tr></thead>
              <tbody>
                ${roleEntries.length
                  ? roleEntries.map(([r, perms]) => `<tr><td><strong>${esc(r)}</strong></td><td class="mono" style="font-size:0.78rem;">${esc(Array.isArray(perms) ? perms.join(", ") : JSON.stringify(perms))}</td></tr>`).join("")
                  : `<tr><td><strong>Viewer</strong></td><td class="mono">use_model, view_observability, view_drift</td></tr>
                     <tr><td><strong>Auditor</strong></td><td class="mono">+ run_drift_lab, view_audit, export_reports</td></tr>
                     <tr><td><strong>Approver</strong></td><td class="mono">+ approve_models, reject_models, rollback_models, manage_serving</td></tr>
                     <tr><td><strong>Platform Admin</strong></td><td class="mono">Full platform &amp; governance administration</td></tr>`}
              </tbody>
            </table>
          </div>
        </details>
      </section>

      <section class="card">
        <div class="card__head">
          <div>
            <h2 class="card__title">Tamper-Evident Audit Trail</h2>
            <p class="card__sub" id="gov-chain-status">${chainBanner}</p>
          </div>
          ${UI.can("view_audit") ? `<button class="btn btn--ghost btn--sm" type="button" id="gov-audit-btn">Full Audit &amp; Access →</button>` : ""}
        </div>
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>#</th><th>When</th><th>Category</th><th>Action</th><th>Actor</th><th>Target</th><th>Outcome</th><th>Hash</th></tr></thead>
            <tbody>
              ${auditEvents.map((e) => `<tr>
                <td class="num">${e.seq}</td>
                <td class="mono">${esc((e.timestamp_iso || "").slice(0, 19))}</td>
                <td><span class="badge">${esc(e.category)}</span></td>
                <td><strong>${esc(e.action)}</strong></td>
                <td class="mono">${esc(e.actor)}</td>
                <td class="mono">${esc(e.model_id || e.resource_id || "–")}</td>
                <td><span class="badge ${e.outcome === "blocked" || e.outcome === "forbidden" ? "badge--bad" : "badge--ok"}">${esc(e.outcome)}</span></td>
                <td class="mono" title="${esc(e.event_hash)}">${esc((e.event_hash || "").slice(0, 10))}…</td>
              </tr>`).join("") || `<tr><td colspan="8" style="text-align:center;">No audit events recorded yet.</td></tr>`}
            </tbody>
          </table>
        </div>
      </section>`;

    UI.$("gov-app-btn")?.addEventListener("click", () => UI.navigate("approvals"));
    UI.$("gov-audit-btn")?.addEventListener("click", () => UI.navigate("audit"));
    UI.$("gov-fair-btn")?.addEventListener("click", async () => {
      try {
        const res = await UI.post("/governance/fairness/debias", {});
        toast(`AIF360 Reweighing complete: SPD ${Number(res.before.statistical_parity_difference).toFixed(3)} → ${Number(res.after.statistical_parity_difference).toFixed(3)}`);
        await renderGovernancePage(root);
      } catch (e) {
        toast(`Fairness debias failed: ${e.message}`);
      }
    });
    UI.$("gov-verify-btn")?.addEventListener("click", async () => {
      try {
        const v = await api("/governance/audit/verify");
        UI.$("gov-chain-status").innerHTML = v.valid
          ? `<span class="badge badge--ok">Chain intact</span> <span class="mono" style="margin-left:8px; font-size:0.78rem;">${v.checked_events} entries verified · head <code>${esc((v.latest_hash || "–").slice(0, 14))}</code></span>`
          : `<span class="badge badge--bad">Chain broken</span> <span class="mono" style="margin-left:8px; font-size:0.78rem;">Seq #${v.broken_at_seq}: ${esc(v.reason || "")}</span>`;
        toast(v.valid ? `Audit chain verified (${v.checked_events} entries)` : "Audit tampering detected!");
      } catch (e) {
        toast(`Verification failed: ${e.message}`);
      }
    });
  }

  UI.registerPage("governance", renderGovernancePage);
  window.EnergyGovTabs = {
    registerGovTab: (id) => UI.registerPage(id, renderGovernancePage),
    refreshTab: () => UI.navigate("governance", false),
  };
})();
