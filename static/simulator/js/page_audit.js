/*
 * Page 6: Governance, Audit Logs & Resource Access Monitoring (Auditor & Approver)
 * Connects to /audit/overview and /audit/export for compliance reporting.
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  UI.registerPage("audit", async (root) => {
    let data;
    try {
      data = await UI.api("/audit/overview?limit=150");
    } catch (e) {
      root.innerHTML = `<div class="empty-box">Could not load audit overview: ${UI.esc(e.message)}</div>`;
      return;
    }

    const accSum = data.access_summary || {};
    const accessEvents = data.access_events || [];
    const auditEvents = data.audit_events || [];
    const candidates = data.candidates || [];
    const policies = data.policies || [];

    let auditCat = "all";
    let auditSearch = "";
    let accessOutcome = "all";

    const renderAuditRows = () => {
      const q = auditSearch.trim().toLowerCase();
      const rows = auditEvents.filter((ev) => {
        if (auditCat !== "all" && ev.category !== auditCat) return false;
        if (!q) return true;
        return JSON.stringify(ev).toLowerCase().includes(q);
      });
      const body = UI.$("aud-events-body");
      if (!body) return;
      if (!rows.length) {
        body.innerHTML = `<tr><td colspan="6" style="text-align:center; color:var(--ink-mute);">No audit records matching filter.</td></tr>`;
        return;
      }
      body.innerHTML = rows
        .slice(0, 80)
        .map(
          (r) => `<tr>
          <td class="mono">${UI.esc(r.timestamp_iso || UI.relTime(r.timestamp))}</td>
          <td><span class="badge">${UI.esc(r.category)}</span></td>
          <td><strong>${UI.esc(r.action)}</strong></td>
          <td class="mono">${UI.esc(r.actor)} <small style="color:var(--ink-mute);">(${UI.esc(r.role)})</small></td>
          <td><span class="badge ${r.outcome === "forbidden" || r.outcome === "refused" || r.outcome === "rejected" ? "badge--bad" : "badge--ok"}">${UI.esc(r.outcome)}</span></td>
          <td class="mono">${UI.esc(r.target || "–")}</td>
        </tr>`
        )
        .join("");
    };

    const renderAccessRows = () => {
      const rows = accessEvents.filter((ev) => {
        if (accessOutcome === "denied") return ev.outcome === "unauthorized" || ev.outcome === "forbidden";
        if (accessOutcome === "allowed") return ev.outcome === "allowed";
        return true;
      });
      const body = UI.$("aud-access-body");
      if (!body) return;
      if (!rows.length) {
        body.innerHTML = `<tr><td colspan="6" style="text-align:center; color:var(--ink-mute);">No access events recorded for this filter.</td></tr>`;
        return;
      }
      body.innerHTML = rows
        .slice(0, 80)
        .map(
          (ev) => `<tr>
          <td class="mono">${UI.esc(ev.timestamp_iso || "")}</td>
          <td class="mono">${UI.esc(ev.actor)}</td>
          <td><span class="badge">${UI.esc(ev.role)}</span></td>
          <td class="mono">${UI.esc(ev.method)} ${UI.esc(ev.resource)}</td>
          <td class="num">${ev.status_code}</td>
          <td><span class="badge ${ev.outcome === "allowed" ? "badge--ok" : "badge--bad"}">${UI.esc(ev.outcome)}</span></td>
        </tr>`
        )
        .join("");
    };

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Governance, Audit & Access Oversight</p>
          <h1 class="page-header__title">Audit Trail, Access Monitoring & Compliance</h1>
          <p class="page-header__sub">Investigate role-based access records, model approval/rollback history, drift incidents, and policy compliance.</p>
        </div>
        <div class="page-header__actions">
          <a class="btn btn--ghost" href="/audit/export?format=csv" download="energy_rl_audit_report.csv">Export CSV</a>
          <a class="btn btn--primary" href="/audit/export?format=json" download="energy_rl_audit_report.json">Export JSON Report</a>
        </div>
      </div>

      <section class="kpi-grid">
        <div class="kpi-card">
          <span class="kpi-card__label">Resource Accesses</span>
          <span class="kpi-card__value">${accSum.total_events ?? 0}</span>
          <span class="kpi-card__meta">Recorded dashboard & API calls</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Denied Attempts</span>
          <span class="kpi-card__value">${accSum.denied_count ?? 0}</span>
          <span class="kpi-card__meta">401 Unauthorized / 403 Forbidden</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Unique Users</span>
          <span class="kpi-card__value">${accSum.unique_authenticated_users ?? 0}</span>
          <span class="kpi-card__meta">Authenticated identities seen</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Governance Audit Entries</span>
          <span class="kpi-card__value">${auditEvents.length}</span>
          <span class="kpi-card__meta">${candidates.length} candidate reviews</span>
        </div>
      </section>

      <section class="card" style="margin-bottom:16px;">
        <div class="card__head">
          <div>
            <h2 class="card__title">Governance & Operational Audit Trail</h2>
            <p class="card__sub">Unified record of approvals, rejections, rollbacks, auth events, and drift alerts</p>
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">
            <input id="aud-search" type="text" placeholder="Filter actor, model, action…" style="height:32px; padding:4px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <div class="segmented" id="aud-cat-seg">
              <button type="button" data-c="all" class="on">All</button>
              <button type="button" data-c="registry">Registry</button>
              <button type="button" data-c="governance">Governance</button>
              <button type="button" data-c="auth">Auth</button>
              <button type="button" data-c="drift">Drift</button>
            </div>
          </div>
        </div>
        <div class="table-wrap" style="max-height:320px; overflow:auto;">
          <table class="data">
            <thead><tr><th>Timestamp</th><th>Category</th><th>Action</th><th>Actor</th><th>Outcome</th><th>Target</th></tr></thead>
            <tbody id="aud-events-body"></tbody>
          </table>
        </div>
      </section>

      <section class="grid-asymmetric" style="margin-bottom:16px;">
        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Dashboard & Resource Access Log</h2>
              <p class="card__sub">Live access monitoring by user, role, and HTTP status</p>
            </div>
            <div class="segmented" id="aud-acc-seg">
              <button type="button" data-o="all" class="on">All</button>
              <button type="button" data-o="allowed">Allowed</button>
              <button type="button" data-o="denied">Denied</button>
            </div>
          </div>
          <div class="table-wrap" style="max-height:300px; overflow:auto;">
            <table class="data">
              <thead><tr><th>Time</th><th>Actor</th><th>Role</th><th>Resource</th><th class="num">Code</th><th>Outcome</th></tr></thead>
              <tbody id="aud-access-body"></tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Compliance Policy Matrix</h2>
              <p class="card__sub">Live system governance controls</p>
            </div>
          </div>
          <div class="table-wrap">
            <table class="data">
              <thead><tr><th>ID</th><th>Policy & Evidence</th><th>Status</th></tr></thead>
              <tbody>
                ${policies
                  .map(
                    (p) => `<tr>
                    <td class="mono">${UI.esc(p.id)}</td>
                    <td><strong>${UI.esc(p.name)}</strong><div class="card__sub">${UI.esc(p.evidence)}</div></td>
                    <td><span class="badge ${p.in_place ? "badge--ok" : "badge--warn"}">${p.in_place ? "In Place" : "Sandbox"}</span></td>
                  </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section class="card">
        <div class="card__head">
          <div>
            <h2 class="card__title">Approval & Candidate Decision History (Read-Only)</h2>
            <p class="card__sub">Complete record of staged retraining candidates and reviewer decisions</p>
          </div>
        </div>
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>Candidate ID</th><th>Gate</th><th>Status</th><th>Reviewer</th><th>Reason / Trigger</th><th>Staged At</th></tr></thead>
            <tbody>
              ${
                candidates.length
                  ? candidates
                      .map(
                        (c) => `<tr>
                        <td class="mono">${UI.esc(c.model_id)}</td>
                        <td><span class="badge ${c.gate_decision === "PASS" ? "badge--ok" : "badge--bad"}">${UI.esc(c.gate_decision)}</span></td>
                        <td><span class="badge ${c.status === "APPROVED" ? "badge--ok" : c.status === "PENDING_APPROVAL" ? "badge--amber" : "badge--bad"}">${UI.esc(c.status)}</span></td>
                        <td class="mono">${UI.esc(c.approved_by || c.rejected_by || "–")}</td>
                        <td>${UI.esc(c.rejection_reason || c.metadata?.reason || "–")}</td>
                        <td class="mono">${UI.esc((c.staged_at_iso || "").slice(0, 19))}</td>
                      </tr>`
                      )
                      .join("")
                  : `<tr><td colspan="6" style="text-align:center; color:var(--ink-mute);">No candidate decisions recorded yet.</td></tr>`
              }
            </tbody>
          </table>
        </div>
      </section>
    `;

    renderAuditRows();
    renderAccessRows();

    UI.$("aud-cat-seg")?.querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        auditCat = b.dataset.c;
        UI.$("aud-cat-seg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderAuditRows();
      })
    );
    UI.$("aud-search")?.addEventListener("input", (ev) => {
      auditSearch = ev.target.value;
      renderAuditRows();
    });
    UI.$("aud-acc-seg")?.querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        accessOutcome = b.dataset.o;
        UI.$("aud-acc-seg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderAccessRows();
      })
    );
  });
})();

