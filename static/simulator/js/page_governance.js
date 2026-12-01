/*
 * Workspace 4: Governance — Approvals, Models & Lineage, Audit Verification, Policies & RBAC
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  UI.registerPage("governance", async (root, initialTab) => {
    let activeTab = ["approvals", "models", "audit", "policies"].includes(initialTab) ? initialTab : "approvals";

    const [candRes, rbRes, verRes, regEvRes, auditRes, verifyRes, polRes, violRes, rbacRes] = await Promise.allSettled([
      UI.api("/registry/candidates?limit=50"),
      UI.api("/registry/rollback-status"),
      UI.api("/demo/versions"),
      UI.api("/registry/events?limit=15"),
      UI.can("view_audit") ? UI.api("/audit/overview?limit=100") : Promise.resolve(null),
      UI.can("view_audit") ? UI.api("/governance/audit/verify") : Promise.resolve(null),
      UI.api("/governance/policies"),
      UI.api("/governance/violations"),
      UI.api("/governance/rbac/matrix"),
    ]);

    const candidates = candRes.status === "fulfilled" ? (candRes.value.candidates || []) : [];
    const rb = rbRes.status === "fulfilled" ? rbRes.value : {};
    const versions = verRes.status === "fulfilled" ? (verRes.value.versions || []) : [];
    const regEvents = regEvRes.status === "fulfilled" ? (regEvRes.value.events || []) : [];
    const audit = auditRes.status === "fulfilled" ? auditRes.value : null;
    const verify = verifyRes.status === "fulfilled" ? verifyRes.value : null;
    const policies = polRes.status === "fulfilled" ? (polRes.value.policies || []) : [];
    const violations = violRes.status === "fulfilled" ? (violRes.value.evaluations || []) : [];
    const rbac = rbacRes.status === "fulfilled" ? rbacRes.value : {};

    const pending = candidates.filter((c) => c.status === "PENDING_APPROVAL");
    const events = audit?.audit_events || audit?.events || [];
    const activeId = rb.current_production || rb.active_model_id || "none";
    const rollbackTarget = rb.eligible ? rb.target_model_id : null;

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Governance &amp; Control</p>
          <h1 class="page-header__title">Approvals, Models, Audit &amp; Policies</h1>
          <p class="page-header__sub">Human-in-the-loop promotion gates, instant rollback, hash-chained audit logs, and RBAC matrix.</p>
        </div>
        <div class="page-header__actions">
          ${UI.can("rollback_models") && rollbackTarget ? `<button class="btn btn--danger" type="button" id="g-rollback">Rollback to ${UI.esc(rollbackTarget)}</button>` : ""}
        </div>
      </div>

      <div class="subtabs" role="tablist">
        <button class="subtab ${activeTab === "approvals" ? "is-active" : ""}" type="button" data-gtab="approvals">Approvals (${pending.length})</button>
        <button class="subtab ${activeTab === "models" ? "is-active" : ""}" type="button" data-gtab="models">Models &amp; Lineage (${versions.length})</button>
        ${UI.can("view_audit") ? `<button class="subtab ${activeTab === "audit" ? "is-active" : ""}" type="button" data-gtab="audit">Audit &amp; Integrity (${events.length})</button>` : ""}
        <button class="subtab ${activeTab === "policies" ? "is-active" : ""}" type="button" data-gtab="policies">Policies &amp; RBAC</button>
      </div>

      <!-- TAB 1: APPROVALS & REGISTRY EVENTS -->
      <section id="gov-approvals" class="stack-16" ${activeTab === "approvals" ? "" : "hidden"}>
        <div class="card">
          <div class="card__head">
            <div><h2 class="card__title">Candidate Promotion Queue</h2><p class="card__sub">Production gate: Cost ≤ 1.05, Peak ≤ 1.05, Discomfort = 0, Unserved = 0</p></div>
          </div>
          ${candidates.length ? `<div class="table-wrap"><table>
            <thead><tr><th>Candidate ID</th><th>Status</th><th class="num">Cost Ratio</th><th class="num">Peak Ratio</th><th class="num">Violations</th><th>Actions</th></tr></thead>
            <tbody>${candidates.map((c) => {
              const k = c.kpis || {};
              const isPend = c.status === "PENDING_APPROVAL";
              const badge = c.status === "APPROVED" ? "badge--ok" : isPend ? "badge--warn" : "badge--bad";
              return `<tr>
                <td class="mono"><strong>${UI.esc(c.candidate_id)}</strong></td>
                <td><span class="badge ${badge}">${UI.esc(c.status)}</span></td>
                <td class="num">${UI.fmt(k.cost_total, 3)}</td>
                <td class="num">${UI.fmt(k.daily_peak_average, 3)}</td>
                <td class="num">${UI.fmt((k.discomfort_cold || 0) + (k.unserved_energy || 0), 2)}</td>
                <td>${isPend && UI.can("approve_models") ? `
                  <div style="display:flex; gap:6px;">
                    <button class="btn btn--primary btn--sm" type="button" data-approve="${UI.esc(c.candidate_id)}">Approve</button>
                    <button class="btn btn--ghost btn--sm" type="button" data-reject="${UI.esc(c.candidate_id)}">Reject</button>
                  </div>` : `<span style="color:var(--ink-mute); font-size:0.78rem;">${UI.esc(c.reviewed_by || "–")}</span>`}</td>
              </tr>`;
            }).join("")}</tbody>
          </table></div>` : `<div class="empty-box">No model candidates in the promotion queue.</div>`}
        </div>

        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Registry Lifecycle Events</h2><p class="card__sub">Recent promotions, rejections, and rollbacks</p></div></div>
          ${regEvents.length ? `<div class="table-wrap"><table>
            <thead><tr><th>Time</th><th>Event</th><th>Model</th><th>Actor</th><th>Reason</th></tr></thead>
            <tbody>${regEvents.map((e) => `<tr>
              <td class="mono">${UI.esc(UI.relTime(e.timestamp))}</td>
              <td><span class="badge">${UI.esc(e.event_type || e.action || "event")}</span></td>
              <td class="mono">${UI.esc(e.model_id || e.candidate_id || "–")}</td>
              <td class="mono">${UI.esc(e.actor || "system")}</td>
              <td style="color:var(--ink-soft);">${UI.esc(e.reason || "–")}</td>
            </tr>`).join("")}</tbody>
          </table></div>` : `<div class="empty-box">No registry events recorded yet.</div>`}
        </div>
      </section>

      <!-- TAB 2: MODELS & LINEAGE -->
      <section id="gov-models" ${activeTab === "models" ? "" : "hidden"}>
        <div class="card">
          <div class="card__head">
            <div><h2 class="card__title">Registered Model Versions</h2><p class="card__sub">Active model: <code>${UI.esc(activeId)}</code></p></div>
          </div>
          ${versions.length ? `<div class="table-wrap"><table>
            <thead><tr><th>Model ID</th><th>Gate</th><th>Tag / Seed</th><th class="num">Cost Ratio</th><th class="num">Peak Ratio</th><th>Violations</th><th>Action</th></tr></thead>
            <tbody>${versions.map((v) => {
              const isActive = v.is_production || v.model_id === activeId;
              const gateOk = v.gate_decision === "PASS";
              const viols = (v.violations || []).join("; ") || "None";
              return `<tr>
                <td class="mono"><strong>${UI.esc(v.model_id)}</strong></td>
                <td><span class="badge ${isActive ? "badge--ok" : gateOk ? "badge--ok" : "badge--bad"}">${isActive ? "PRODUCTION" : UI.esc(v.gate_decision || "STAGED")}</span></td>
                <td class="mono">${UI.esc(v.tag || "–")} (s${UI.esc(v.seed ?? "–")})</td>
                <td class="num">${UI.fmt(v.cost_ratio ?? v.kpis?.cost_total, 3)}</td>
                <td class="num">${UI.fmt(v.peak_ratio ?? v.kpis?.daily_peak_average, 3)}</td>
                <td style="font-size:0.76rem; color:var(--ink-soft); max-width:260px;">${UI.esc(viols)}</td>
                <td>${!isActive && UI.can("approve_models") ? `<button class="btn btn--ghost btn--sm" type="button" data-activate="${UI.esc(v.model_id)}">Activate</button>` : "–"}</td>
              </tr>`;
            }).join("")}</tbody>
          </table></div>` : `<div class="empty-box">No registered model versions found.</div>`}
        </div>
      </section>

      <!-- TAB 3: AUDIT & HASH-CHAIN VERIFICATION -->
      <section id="gov-audit" class="stack-16" ${activeTab === "audit" ? "" : "hidden"}>
        <div class="kpi-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));">
          <div class="kpi-card ${verify?.valid ? "is-highlight" : ""}">
            <span class="kpi-card__label">Hash-Chain Integrity</span>
            <span class="kpi-card__value">${verify ? (verify.valid ? "VERIFIED" : "TAMPERED") : "–"}</span>
            <span class="kpi-card__meta">${verify?.checked_events ?? 0} events checked</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Latest Chain Hash</span>
            <span class="kpi-card__value mono" style="font-size:1rem;">${UI.esc((verify?.latest_hash || "–").slice(0, 16))}…</span>
            <span class="kpi-card__meta">SHA-256 tamper-evident log</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Audit Export</span>
            <div style="margin-top:6px;"><a class="btn btn--ghost btn--sm" href="/audit/export?format=json" target="_blank" rel="noopener noreferrer">Download JSON ↗</a></div>
          </div>
        </div>

        <div class="card">
          <div class="card__head">
            <div><h2 class="card__title">Audit &amp; Access Log</h2><p class="card__sub">Authorization, serving, and governance events</p></div>
          </div>
          ${events.length ? `<div class="table-wrap"><table>
            <thead><tr><th>Timestamp</th><th>Actor</th><th>Category</th><th>Action</th><th>Outcome</th></tr></thead>
            <tbody>${events.slice(0, 40).map((e) => `<tr>
              <td class="mono">${UI.esc(UI.relTime(e.timestamp))}</td>
              <td class="mono">${UI.esc(e.actor || "system")}</td>
              <td>${UI.esc(e.category || "–")}</td>
              <td><strong>${UI.esc(e.action || "–")}</strong></td>
              <td><span class="badge ${e.outcome === "success" || e.outcome === "allowed" ? "badge--ok" : "badge--bad"}">${UI.esc(e.outcome || "–")}</span></td>
            </tr>`).join("")}</tbody>
          </table></div>` : `<div class="empty-box">No audit events recorded yet.</div>`}
        </div>
      </section>

      <!-- TAB 4: POLICIES & RBAC -->
      <section id="gov-policies" class="stack-16" ${activeTab === "policies" ? "" : "hidden"}>
        <div class="grid-2">
          <div class="card">
            <div class="card__head"><div><h2 class="card__title">Compliance Policies</h2><p class="card__sub">Enforced MLOps &amp; safety controls</p></div></div>
            ${policies.length ? `<div class="table-wrap"><table>
              <thead><tr><th>Policy</th><th>Category</th><th>Status</th></tr></thead>
              <tbody>${policies.map((p) => `<tr>
                <td><strong>${UI.esc(p.name || p.policy_id)}</strong><div class="card__sub">${UI.esc(p.description || "")}</div></td>
                <td class="mono">${UI.esc(p.category || "safety")}</td>
                <td><span class="badge ${p.status === "ACTIVE" || p.enforced ? "badge--ok" : "badge--warn"}">${UI.esc(p.status || (p.enforced ? "ACTIVE" : "DRAFT"))}</span></td>
              </tr>`).join("")}</tbody>
            </table></div>` : `<div class="empty-box">No policies loaded.</div>`}
          </div>

          <div class="card">
            <div class="card__head"><div><h2 class="card__title">RBAC Role Matrix</h2><p class="card__sub">Server-enforced permissions per role</p></div></div>
            ${(rbac.roles || []).length ? `<div class="table-wrap"><table>
              <thead><tr><th>Permission</th>${(rbac.roles || []).map((r) => `<th>${UI.esc(r)}</th>`).join("")}</tr></thead>
              <tbody>${(rbac.permissions || []).slice(0, 12).map((perm) => `<tr>
                <td class="mono">${UI.esc(perm)}</td>
                ${(rbac.roles || []).map((r) => {
                  const has = Boolean(rbac.matrix?.[r]?.[perm]);
                  return `<td><span class="badge ${has ? "badge--ok" : ""}">${has ? "✓" : "–"}</span></td>`;
                }).join("")}
              </tr>`).join("")}</tbody>
            </table></div>` : `<div class="empty-box">RBAC matrix unavailable.</div>`}
          </div>
        </div>

        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Gate Evaluations &amp; Violations</h2><p class="card__sub">Safety &amp; cost gate checks across evaluated models</p></div></div>
          ${violations.length ? `<div class="table-wrap"><table>
            <thead><tr><th>Model</th><th>Decision</th><th>Violations</th></tr></thead>
            <tbody>${violations.map((v) => `<tr>
              <td class="mono"><strong>${UI.esc(v.model_id || "–")}</strong></td>
              <td><span class="badge ${v.decision === "PASS" ? "badge--ok" : "badge--bad"}">${UI.esc(v.decision || "–")}</span></td>
              <td style="color:var(--ink-soft);">${UI.esc((v.violations || []).join("; ") || "None")}</td>
            </tr>`).join("")}</tbody>
          </table></div>` : `<div class="empty-box">No gate evaluations recorded.</div>`}
        </div>
      </section>
    `;

    root.querySelectorAll("[data-gtab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTab = btn.dataset.gtab;
        root.querySelectorAll("[data-gtab]").forEach((b) => b.classList.toggle("is-active", b === btn));
        ["approvals", "models", "audit", "policies"].forEach((t) => {
          const el = UI.$(`gov-${t}`);
          if (el) el.hidden = t !== activeTab;
        });
      });
    });

    root.querySelectorAll("[data-approve]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const cid = btn.dataset.approve;
        const res = await UI.confirmModal({ eyebrow: "Promotion Gate", title: `Approve ${cid}?`, body: "Promotes this candidate to Production serving.", okLabel: "Approve & Promote" });
        if (!res.confirmed) return;
        try {
          await UI.post("/registry/approve", { candidate_id: cid });
          UI.toast(`Approved ${cid}`);
          await UI.refreshTopStatus();
          UI.navigate("governance", false);
        } catch (e) { UI.toast(`Approval failed: ${e.message}`); }
      });
    });

    root.querySelectorAll("[data-reject]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const cid = btn.dataset.reject;
        const res = await UI.confirmModal({ eyebrow: "Reject Candidate", title: `Reject ${cid}?`, body: "Candidate will be archived as rejected.", requireReason: true, okLabel: "Reject", danger: true });
        if (!res.confirmed) return;
        try {
          await UI.post("/registry/reject", { candidate_id: cid, reason: res.reason });
          UI.toast(`Rejected ${cid}`);
          await UI.refreshTopStatus();
          UI.navigate("governance", false);
        } catch (e) { UI.toast(`Rejection failed: ${e.message}`); }
      });
    });

    root.querySelectorAll("[data-activate]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const mid = btn.dataset.activate;
        const res = await UI.confirmModal({ eyebrow: "Activate Model", title: `Switch serving to ${mid}?`, body: "Hot-swaps the active production model.", requireReason: true, okLabel: "Activate" });
        if (!res.confirmed) return;
        try {
          await UI.post("/registry/activate", { model_id: mid, reason: res.reason });
          UI.toast(`Activated ${mid}`);
          await UI.refreshTopStatus();
          UI.navigate("governance", false);
        } catch (e) { UI.toast(`Activation failed: ${e.message}`); }
      });
    });

    UI.$("g-rollback")?.addEventListener("click", async () => {
      const res = await UI.confirmModal({ eyebrow: "Emergency Rollback", title: `Rollback to ${rollbackTarget}?`, body: "Immediately restores the previous production model.", requireReason: true, okLabel: "Rollback Now", danger: true });
      if (!res.confirmed) return;
      try {
        await UI.post("/registry/rollback-previous", { reason: res.reason });
        UI.toast(`Rolled back to ${rollbackTarget}`);
        await UI.refreshTopStatus();
        UI.navigate("governance", false);
      } catch (e) { UI.toast(`Rollback failed: ${e.message}`); }
    });
  });
})();
