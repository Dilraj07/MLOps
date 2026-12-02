/*
 * Page 5: Approvals, Model Versions & Rollback Workflows (Approver Only)
 * Every approve, reject, activate, and rollback action connects to real backend endpoints
 * and displays live before/after /serving/fingerprint proof.
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  function renderProofTable(box, res) {
    if (!box || !res) return;
    const b = res.before || {};
    const a = res.after || {};
    const verified = Boolean(res.from && res.to && b.loaded && a.loaded &&
      b.model_id === res.from && a.model_id === res.to);
    const heading = verified ? "Verified production switch" : "Production switch evidence unavailable";
    const transition = res.to ? ` · ${UI.esc(res.from || "Unknown")} → ${UI.esc(res.to)}` : "";
    const row = (label, fn) => `<tr><td>${label}</td><td class="mono">${fn(b)}</td><td class="mono">${fn(a)}</td></tr>`;
    box.innerHTML = `
      <div class="card" style="border-color:var(--amber); margin-bottom:16px;">
        <div class="card__head">
          <div>
            <h2 class="card__title">${heading}${transition}</h2>
            <p class="card__sub">${UI.esc(res.action || "Release")} · Approved by <code>${UI.esc(res.approved_by || "Unavailable")}</code></p>
          </div>
          <span class="badge ${verified ? "badge--ok" : "badge--warn"}">${verified ? "Verified in Memory" : "Verification unavailable"}</span>
        </div>
        ${verified ? "" : '<p class="card__sub">Complete before and after fingerprints are required to verify the switch.</p>'}
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>Verification Check</th><th>Before</th><th>After</th></tr></thead>
            <tbody>
              ${row("Model in memory", (x) => UI.esc(x.model_id || "–"))}
              ${row("Checkpoint path", (x) => UI.esc(x.model_path || "–"))}
              ${row("Weights SHA-256", (x) => UI.esc(x.sha256 ? x.sha256.slice(0, 16) + "…" : "–"))}
              ${row("Loaded at", (x) => UI.esc(x.loaded_at_iso || "–"))}
              ${row("8 Probe Actions", (x) => UI.esc((x.probe_actions || []).map((v) => Number(v).toFixed(2)).join(" ") || "–"))}
              ${row("Heatwave Cost / Peak", (x) => (x.heatwave_replay ? `${UI.fmt(x.heatwave_replay.cost_ratio, 3)} / ${UI.fmt(x.heatwave_replay.peak_ratio, 3)}` : "–"))}
            </tbody>
          </table>
        </div>
      </div>`;
  }

  let pendingProof = null;

  UI.registerPage("approvals", async (root) => {
    const [candRes, rbRes, evRes, verRes, fpRes, shadowRes] = await Promise.allSettled([
      UI.api("/registry/candidates?limit=50"),
      UI.api("/registry/rollback-status"),
      UI.api("/registry/events?limit=25"),
      UI.api("/demo/versions"),
      UI.api("/serving/fingerprint"),
      UI.api("/shadow/status"),
    ]);

    const candidates = candRes.status === "fulfilled" ? candRes.value.candidates || [] : [];
    const rbStatus = rbRes.status === "fulfilled" ? rbRes.value : {};
    const events = evRes.status === "fulfilled" ? evRes.value.events || [] : [];
    const verData = verRes.status === "fulfilled" ? verRes.value : { versions: [], production: null };
    const versions = verData.versions || [];
    const fp = fpRes.status === "fulfilled" ? fpRes.value : {};
    const shadowStatus = shadowRes.status === "fulfilled" ? shadowRes.value : { active: false, metrics: {} };

    const pending = candidates.filter((c) => c.status === "PENDING_APPROVAL");
    let showAllCandidates = false;

    const renderCandidates = () => {
      const list = showAllCandidates ? candidates : pending;
      const body = UI.$("app-cand-body");
      if (!body) return;
      if (!list.length) {
        body.innerHTML = `<div class="empty-box">${showAllCandidates ? "No staged retraining candidates recorded." : "No pending approval requests right now."}</div>`;
        return;
      }
      body.innerHTML = `
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>Candidate ID</th><th>Trigger & Features</th><th>Measured KPIs</th><th>Gate</th><th>Status</th><th>Actions</th></tr></thead>
            <tbody>
              ${list
                .map((c) => {
                  const k = c.kpis || {};
                  const statusBadge =
                    c.status === "PENDING_APPROVAL"
                      ? "badge--amber"
                      : c.status === "APPROVED"
                      ? "badge--ok"
                      : "badge--bad";
                  const actorNote = c.approved_by
                    ? `Approved by ${c.approved_by}`
                    : c.rejected_by
                    ? `Rejected by ${c.rejected_by}: ${c.rejection_reason || ""}`
                    : `Staged ${UI.esc((c.staged_at_iso || "").slice(0, 19))}`;
                  return `<tr>
                    <td><strong class="mono">${UI.esc(c.model_id)}</strong><div class="card__sub">${UI.esc(actorNote)}</div></td>
                    <td>${UI.esc(c.metadata?.reason || "retrain")}<div class="card__sub">${UI.esc((c.metadata?.drifted_features || []).join(", ") || "–")}</div></td>
                    <td class="mono">cost ${UI.fmt(k.cost_total, 3)} · peak ${UI.fmt(k.daily_peak_average, 3)}<div class="card__sub">disc ${UI.fmt((k.discomfort_cold || 0) + (k.discomfort_hot || 0), 2)} · EV ${UI.fmt(k.unserved_energy, 1)}</div></td>
                    <td><span class="badge ${c.gate_decision === "PASS" ? "badge--ok" : "badge--bad"}">${UI.esc(c.gate_decision)}</span>
                      ${(c.violations || []).map((violation) => `<div class="card__sub">${UI.esc(violation)}</div>`).join("")}</td>
                    <td><span class="badge ${statusBadge}">${UI.esc(c.status)}</span></td>
                    <td>
                      ${
                        c.status === "PENDING_APPROVAL"
                          ? `<div style="display:flex; gap:6px;">
                              <button class="btn btn--primary btn--sm app-approve-btn" data-id="${UI.esc(c.model_id)}" ${c.can_approve ? "" : "disabled"}>Approve</button>
                              <button class="btn btn--danger btn--sm app-reject-btn" data-id="${UI.esc(c.model_id)}">Reject</button>
                            </div>
                            ${c.checkpoint_available ? "" : '<div class="card__sub">Checkpoint missing on the serving host.</div>'}`
                          : `<span class="card__sub">Reviewed</span>`
                      }
                    </td>
                  </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>`;

      body.querySelectorAll(".app-approve-btn").forEach((btn) =>
        btn.addEventListener("click", async () => {
          const cid = btn.dataset.id;
          const res = await UI.confirmModal({
            eyebrow: "Approve & Promote Candidate",
            title: `Promote ${cid} to Production?`,
            body: "The safety gate will re-audit this candidate's KPIs before switching the live serving model.",
            okLabel: "Approve & Promote",
          });
          if (!res.confirmed) return;
          btn.disabled = true;
          try {
            const out = await UI.post("/registry/approve", { candidate_id: cid });
            pendingProof = out;
            UI.toast(out.after?.loaded && out.after.model_id === cid
              ? `Promoted ${cid} to Production`
              : `Approved ${cid}. Serving confirmation is unavailable.`);
            await UI.refreshTopStatus();
            await UI.navigate("approvals", false);
          } catch (e) {
            UI.toast(`Approval failed: ${e.message}`);
            btn.disabled = false;
          }
        })
      );

      body.querySelectorAll(".app-reject-btn").forEach((btn) =>
        btn.addEventListener("click", async () => {
          const cid = btn.dataset.id;
          const res = await UI.confirmModal({
            eyebrow: "Reject Staged Candidate",
            title: `Reject ${cid}?`,
            body: "This candidate will remain archived as REJECTED and will not be promoted to Production.",
            requireReason: true,
            reasonPlaceholder: "Reason for rejection (e.g. peak ratio regression)…",
            okLabel: "Reject Candidate",
            danger: true,
          });
          if (!res.confirmed) return;
          btn.disabled = true;
          try {
            await UI.post("/registry/reject", { candidate_id: cid, reason: res.reason });
            UI.toast(`Candidate ${cid} rejected.`);
            await UI.refreshTopStatus();
            await UI.navigate("approvals", false);
          } catch (e) {
            UI.toast(`Rejection failed: ${e.message}`);
            btn.disabled = false;
          }
        })
      );
    };

    const curProd = rbStatus.current_production || {};
    const targetEval = rbStatus.target_evaluation || {};
    const targetKpis = targetEval.kpis || {};

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Approver Governance &amp; Release Control</p>
          <h1 class="page-header__title">Approvals, Model Versions &amp; Rollback</h1>
          <p class="page-header__sub">Review staged retraining candidates, compare measured generalist policies against the safety gate, and execute audited rollbacks.</p>
        </div>
        <span class="badge badge--amber">${pending.length} Pending Approval</span>
      </div>

      <div class="subtabs" role="tablist" id="app-tabs">
        <button class="subtab is-active" type="button" data-tab="approvals">Approvals &amp; Rollback</button>
        <button class="subtab" type="button" data-tab="versions">Model Versions (${versions.length + candidates.length})</button>
      </div>

      <div id="app-proof-slot"></div>

      <div id="app-tab-approvals">

      <section class="card" style="margin-bottom:16px;">
        <div class="card__head">
          <div>
            <h2 class="card__title">Candidate Approval Queue</h2>
            <p class="card__sub">Retrained policies staged by drift alerts or evaluation pipelines awaiting human sign-off</p>
          </div>
          <div class="segmented" id="app-cand-seg">
            <button type="button" data-view="pending" class="on">Pending (${pending.length})</button>
            <button type="button" data-view="all">All History (${candidates.length})</button>
          </div>
        </div>
        <div id="app-cand-body"></div>
      </section>

      <section class="grid-asymmetric" style="margin-bottom:16px;">
        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Production Rollback Workflow</h2>
              <p class="card__sub">Instant audited rollback to the most recent earlier gate-passing measured version</p>
            </div>
            <span class="badge ${rbStatus.eligible ? "badge--ok" : "badge--warn"}">${rbStatus.eligible ? "Rollback Eligible" : "Unavailable"}</span>
          </div>
          <div class="grid-2" style="margin-bottom:12px;">
            <div class="kpi-card">
              <span class="kpi-card__label">Current Production</span>
              <span class="kpi-card__value" style="font-size:1.1rem;">${UI.esc(curProd.model_id || "none")}</span>
              <span class="kpi-card__meta">Approved by ${UI.esc(curProd.metadata?.approved_by || "–")}</span>
            </div>
            <div class="kpi-card">
              <span class="kpi-card__label">Rollback Target</span>
              <span class="kpi-card__value" style="font-size:1.1rem;">${UI.esc(rbStatus.target_model_id || "None")}</span>
              <span class="kpi-card__meta">${rbStatus.eligible ? `Cost ${UI.fmt(targetKpis.cost_total, 3)} · Peak ${UI.fmt(targetKpis.daily_peak_average, 3)}` : "No earlier measured model"}</span>
            </div>
          </div>
          <p class="card__sub" style="margin-bottom:12px;">${UI.esc(rbStatus.reason || "")}</p>
          <button class="btn btn--danger" type="button" id="app-rollback-btn" ${rbStatus.eligible ? "" : "disabled"}>
            Roll Back to ${UI.esc(rbStatus.target_model_id || "Previous")}
          </button>
        </div>

        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Recent Activation & Rollback Events</h2>
              <p class="card__sub">Auditable registry transition log</p>
            </div>
          </div>
          <div class="table-wrap" style="max-height:240px; overflow:auto;">
            <table class="data">
              <thead><tr><th>Action</th><th>Model</th><th>Actor</th><th>Reason</th><th>Time</th></tr></thead>
              <tbody>
                ${
                  events.length
                    ? events.slice(0, 12).map((ev) => `<tr><td><span class="badge ${String(ev.event).includes("refused") || ev.event === "reject" ? "badge--bad" : "badge--ok"}">${UI.esc(ev.event)}</span></td><td class="mono">${UI.esc(ev.model_id)}</td><td class="mono">${UI.esc(ev.by)}</td><td>${UI.esc(ev.reason || "–")}</td><td class="mono">${UI.esc((ev.at_iso || "").slice(0, 19))}</td></tr>`).join("")
                    : `<tr><td colspan="5" style="text-align:center; color:var(--ink-mute);">No registry transition events yet.</td></tr>`
                }
              </tbody>
            </table>
          </div>
        </div>
      </section>
      </div>

      <div id="app-tab-versions" hidden>
        <section class="grid-3" style="margin-bottom:16px;">
          <div class="kpi-card is-highlight">
            <span class="kpi-card__label">Currently Serving (Production)</span>
            <span class="kpi-card__value" style="font-size:1.05rem;">${UI.esc(fp.model_id || curProd.model_id || "none")}</span>
            <span class="kpi-card__meta">SHA: <span class="mono">${UI.esc(fp.sha256 ? fp.sha256.slice(0, 12) + "…" : "–")}</span> · ${UI.esc(fp.model_path || "–")}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Previous / Rollback Target</span>
            <span class="kpi-card__value" style="font-size:1.05rem;">${UI.esc(rbStatus.target_model_id || "None")}</span>
            <span class="kpi-card__meta">${rbStatus.eligible ? `Cost ${UI.fmt(targetKpis.cost_total, 3)} · Peak ${UI.fmt(targetKpis.daily_peak_average, 3)}` : "No earlier measured version"}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Latest Candidate</span>
            <span class="kpi-card__value" style="font-size:1.05rem;">${UI.esc(pending[0]?.model_id || candidates[0]?.model_id || "None")}</span>
            <span class="kpi-card__meta">${pending[0] ? `Gate: ${pending[0].gate_decision} · Pending Approval` : (candidates[0] ? `Status: ${candidates[0].status}` : "No staged candidates")}</span>
          </div>
        </section>

        <section class="card" style="margin-bottom:16px;">
          <div class="card__head">
            <div>
              <h2 class="card__title">Shadow Mode Deployment (Champion vs Challenger)</h2>
              <p class="card__sub">Mirror live <code>/predict</code> traffic to a challenger model without affecting production actuation, then promote it when ready</p>
            </div>
            ${shadowStatus.active ? `
              <div style="display:flex; gap:8px;">
                <button class="btn btn--ghost btn--sm" id="shadow-stop-btn" type="button">Stop Shadow</button>
                <button class="btn btn--primary btn--sm" id="shadow-promote-btn" type="button" ${shadowStatus.can_promote ? "" : `disabled title="${UI.esc(shadowStatus.promote_block_reason || "Not eligible")}"`}>Promote Shadow to Production</button>
              </div>
            ` : `<span class="badge">Inactive</span>`}
          </div>
          ${shadowStatus.active ? (() => {
            const sm = shadowStatus.metrics || {};
            return `
              <div class="grid grid--4" style="gap:10px; margin-top:8px;">
                <div class="kpi-card">
                  <span class="kpi-card__label">Shadow Challenger</span>
                  <span class="kpi-card__value" style="font-size:0.95rem;">${UI.esc(shadowStatus.shadow_model_id)}</span>
                  <span class="kpi-card__meta">Obs dim: ${shadowStatus.observation_dim ?? "–"} · ${UI.esc(shadowStatus.algorithm || "SAC")}</span>
                </div>
                <div class="kpi-card">
                  <span class="kpi-card__label">Mirrored Predictions</span>
                  <span class="kpi-card__value">${sm.total_predictions ?? 0}</span>
                  <span class="kpi-card__meta">Agreement: ${UI.fmt((sm.agreement_rate || 0) * 100, 1)}%</span>
                </div>
                <div class="kpi-card">
                  <span class="kpi-card__label">Action Divergence</span>
                  <span class="kpi-card__value">${UI.fmt(sm.mean_divergence, 4)}</span>
                  <span class="kpi-card__meta">Max: ${UI.fmt(sm.max_divergence, 4)} · Proj: ${UI.fmt((sm.shadow_projection_rate || 0) * 100, 1)}%</span>
                </div>
                <div class="kpi-card">
                  <span class="kpi-card__label">Shadow Latency (P95)</span>
                  <span class="kpi-card__value">${UI.fmt(sm.p95_ms, 2)} ms</span>
                  <span class="kpi-card__meta">Mean: ${UI.fmt(sm.mean_ms, 2)} ms · Errors: ${sm.error_count ?? 0}</span>
                </div>
              </div>
              ${!shadowStatus.can_promote && shadowStatus.promote_block_reason ? `<p class="card__sub" style="margin-top:8px; color:var(--amber);">Promotion blocked: ${UI.esc(shadowStatus.promote_block_reason)}</p>` : ""}
            `;
          })() : `<div class="empty-box">No shadow challenger deployed. Click <strong>Shadow</strong> on any checkpoint below to mirror live <code>/predict</code> traffic to it.</div>`}
        </section>

        <section class="card" style="margin-bottom:16px;">
          <div class="card__head">
            <div>
              <h2 class="card__title">Checkpoint &amp; Candidate Registry</h2>
              <p class="card__sub">All measured checkpoints and drift-triggered candidates with gate status</p>
            </div>
          </div>
          <div class="table-wrap">
            <table class="data">
              <thead><tr><th>Checkpoint Identity</th><th>Role</th><th>Cost Ratio</th><th>Peak Ratio</th><th>Discomfort / EV</th><th>Gate</th><th>Action</th></tr></thead>
              <tbody id="ver-table-body">
                ${[
                  ...pending.map((c) => ({
                    model_id: c.model_id,
                    role: "Candidate (Pending)",
                    roleCls: "badge--amber",
                    kpis: c.kpis || {},
                    gate: c.gate_decision || "PENDING",
                    sub: c.metadata?.reason || "Drift-triggered retrain",
                    kind: "candidate",
                  })),
                  ...versions.map((v) => {
                    const isServ = v.model_id === (fp.model_id || curProd.model_id);
                    const isPrev = v.model_id === rbStatus.target_model_id;
                    return {
                      model_id: v.model_id,
                      role: isServ ? "Serving" : isPrev ? "Previous" : "Archived",
                      roleCls: isServ ? "badge--ok" : isPrev ? "badge--amber" : "",
                      kpis: v.kpis || {},
                      gate: v.gate_decision || "–",
                      sub: `tag ${v.tag || "–"} · seed ${v.seed ?? "–"} · ${v.weights_present ? "weights on disk" : "eval only"}`,
                      kind: "version",
                      weights_present: v.weights_present,
                    };
                  }),
                ].map((r) => {
                  const k = r.kpis;
                  const disc = (k.discomfort_cold || 0) + (k.discomfort_hot || 0);
                  const canAct = r.kind === "version" && r.role !== "Serving" && r.gate === "PASS" && r.weights_present;
                  return `<tr>
                    <td><strong class="mono">${UI.esc(r.model_id)}</strong><div class="card__sub">${UI.esc(r.sub)}</div></td>
                    <td><span class="badge ${r.roleCls}">${UI.esc(r.role)}</span></td>
                    <td class="num mono">${UI.fmt(k.cost_total, 4)}</td>
                    <td class="num mono">${UI.fmt(k.daily_peak_average, 4)}</td>
                    <td class="num mono">${UI.fmt(disc, 2)} / ${UI.fmt(k.unserved_energy, 1)}</td>
                    <td><span class="badge ${r.gate === "PASS" ? "badge--ok" : "badge--bad"}">${UI.esc(r.gate)}</span></td>
                    <td>
                      <div style="display:flex; gap:6px;">
                        <button class="btn btn--ghost btn--sm ver-cmp-btn" type="button" data-id="${UI.esc(r.model_id)}">Compare</button>
                        ${r.kind === "version" && r.role !== "Serving" && r.weights_present && r.model_id !== shadowStatus.shadow_model_id ? `<button class="btn btn--ghost btn--sm app-shadow-btn" type="button" data-id="${UI.esc(r.model_id)}">Shadow</button>` : ""}
                        ${canAct ? `<button class="btn btn--primary btn--sm app-activate-btn" type="button" data-id="${UI.esc(r.model_id)}">Activate</button>` : ""}
                      </div>
                    </td>
                  </tr>`;
                }).join("")}
              </tbody>
            </table>
          </div>
          <div id="ver-compare-slot" style="margin-top:14px;"></div>
        </section>

        <section class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Version Change History</h2>
              <p class="card__sub">Complete registry activations, approvals, rejections, and rollbacks</p>
            </div>
          </div>
          <div class="table-wrap" style="max-height:240px; overflow:auto;">
            <table class="data">
              <thead><tr><th>Action</th><th>Model</th><th>Actor</th><th>Reason</th><th>Time</th></tr></thead>
              <tbody>
                ${events.length
                  ? events.map((ev) => `<tr><td><span class="badge ${String(ev.event).includes("refused") || ev.event === "reject" ? "badge--bad" : "badge--ok"}">${UI.esc(ev.event)}</span></td><td class="mono">${UI.esc(ev.model_id)}</td><td class="mono">${UI.esc(ev.by)}</td><td>${UI.esc(ev.reason || "–")}</td><td class="mono">${UI.esc((ev.at_iso || "").slice(0, 19))}</td></tr>`).join("")
                  : `<tr><td colspan="5" style="text-align:center; color:var(--ink-mute);">No registry events yet.</td></tr>`}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    `;

    const allVersionEntries = [
      ...candidates.map((c) => ({ model_id: c.model_id, kpis: c.kpis || {}, gate: c.gate_decision, source: c.metadata?.reason || "Candidate" })),
      ...versions.map((v) => ({ model_id: v.model_id, kpis: v.kpis || {}, gate: v.gate_decision, source: `Checkpoint s${v.seed}` })),
    ];
    const prodEntry = allVersionEntries.find((x) => x.model_id === (fp.model_id || curProd.model_id)) || allVersionEntries[0];

    const renderVerCompare = (targetId) => {
      const slot = UI.$("ver-compare-slot");
      const target = allVersionEntries.find((x) => x.model_id === targetId);
      if (!slot || !target || !prodEntry) return;
      const pk = prodEntry.kpis || {};
      const tk = target.kpis || {};
      const diff = (a, b) => (a != null && b != null ? `${(b - a) >= 0 ? "+" : ""}${(b - a).toFixed(4)}` : "–");
      slot.innerHTML = `
        <div style="padding:12px; border:1px solid var(--border); border-radius:8px; background:var(--surface-alt);">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <strong>Approver Comparison: <span class="mono">${UI.esc(prodEntry.model_id)}</span> (Serving) vs <span class="mono">${UI.esc(target.model_id)}</span></strong>
            <span class="badge ${target.gate === "PASS" ? "badge--ok" : "badge--bad"}">Gate: ${UI.esc(target.gate || "–")}</span>
          </div>
          <div class="grid-4" style="gap:8px; font-size:0.8rem;">
            <div><span class="card__sub">Cost Ratio</span><div class="mono">${UI.fmt(pk.cost_total, 4)} → ${UI.fmt(tk.cost_total, 4)} (${diff(pk.cost_total, tk.cost_total)})</div></div>
            <div><span class="card__sub">Peak Ratio</span><div class="mono">${UI.fmt(pk.daily_peak_average, 4)} → ${UI.fmt(tk.daily_peak_average, 4)} (${diff(pk.daily_peak_average, tk.daily_peak_average)})</div></div>
            <div><span class="card__sub">Discomfort</span><div class="mono">${UI.fmt((pk.discomfort_cold || 0) + (pk.discomfort_hot || 0), 2)} → ${UI.fmt((tk.discomfort_cold || 0) + (tk.discomfort_hot || 0), 2)}</div></div>
            <div><span class="card__sub">Unserved EV</span><div class="mono">${UI.fmt(pk.unserved_energy, 2)} → ${UI.fmt(tk.unserved_energy, 2)}</div></div>
          </div>
        </div>`;
    };

    root.querySelectorAll("#app-tabs .subtab").forEach((b) =>
      b.addEventListener("click", () => {
        const tab = b.dataset.tab;
        root.querySelectorAll("#app-tabs .subtab").forEach((x) => x.classList.toggle("is-active", x === b));
        UI.$("app-tab-approvals").hidden = tab !== "approvals";
        UI.$("app-tab-versions").hidden = tab !== "versions";
      })
    );
    root.querySelectorAll(".ver-cmp-btn").forEach((b) =>
      b.addEventListener("click", () => renderVerCompare(b.dataset.id))
    );
    if (pending[0]) renderVerCompare(pending[0].model_id);
    else if (rbStatus.target_model_id) renderVerCompare(rbStatus.target_model_id);

    renderCandidates();

    if (pendingProof) {
      renderProofTable(UI.$("app-proof-slot"), pendingProof);
      pendingProof = null;
    }

    UI.$("app-cand-seg")?.querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        showAllCandidates = b.dataset.view === "all";
        UI.$("app-cand-seg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderCandidates();
      })
    );

    UI.$("app-rollback-btn")?.addEventListener("click", async () => {
      const target = rbStatus.target_model_id;
      const res = await UI.confirmModal({
        eyebrow: "Confirm Production Rollback",
        title: `Roll back from ${curProd.model_id || "current"} to ${target}?`,
        body: "The serving API will immediately switch production pointers and hot-reload the previous gate-passing weights into memory.",
        requireReason: true,
        reasonPlaceholder: "e.g. drift detected on winter window, reverting to verified v3_s33",
        okLabel: "Execute Rollback",
        danger: true,
      });
      if (!res.confirmed) return;
      const btn = UI.$("app-rollback-btn");
      btn.disabled = true;
      btn.textContent = "Rolling back…";
      try {
        const out = await UI.post("/registry/rollback-previous", { reason: res.reason });
        UI.toast(`Rolled back to ${out.to}`);
        pendingProof = out;
        await UI.refreshTopStatus();
        await UI.navigate("approvals", false);
        return;
      } catch (e) {
        UI.toast(`Rollback refused: ${e.message}`);
        btn.disabled = false;
        btn.textContent = `Roll Back to ${target}`;
      }
    });

    root.querySelectorAll(".app-shadow-btn").forEach((btn) =>
      btn.addEventListener("click", async () => {
        const mid = btn.dataset.id;
        btn.disabled = true;
        try {
          await UI.post("/shadow/deploy", { model_id: mid, reason: "Deployed from Registry UI" });
          UI.toast(`Deployed ${mid} to Shadow Mode`);
          await UI.navigate("approvals", false);
        } catch (e) {
          UI.toast(`Shadow deploy failed: ${e.message}`);
          btn.disabled = false;
        }
      })
    );

    UI.$("shadow-stop-btn")?.addEventListener("click", async () => {
      const btn = UI.$("shadow-stop-btn");
      btn.disabled = true;
      try {
        await UI.post("/shadow/stop", {});
        UI.toast("Shadow Mode stopped");
        await UI.navigate("approvals", false);
      } catch (e) {
        UI.toast(`Stop shadow failed: ${e.message}`);
        btn.disabled = false;
      }
    });

    UI.$("shadow-promote-btn")?.addEventListener("click", async () => {
      const btn = UI.$("shadow-promote-btn");
      const mid = shadowStatus.shadow_model_id;
      const res = await UI.confirmModal({
        eyebrow: "Promote Shadow to Production",
        title: `Promote ${mid} from Shadow to Production?`,
        body: "This will hot-swap Production to the shadow challenger after PromotionGate verification and clear the shadow slot.",
        requireReason: true,
        reasonPlaceholder: "Reason for promoting shadow model…",
        okLabel: "Promote to Production",
      });
      if (!res.confirmed) return;
      btn.disabled = true;
      try {
        const out = await UI.post("/shadow/promote", { reason: res.reason });
        UI.toast(`Promoted ${mid} from Shadow to Production`);
        pendingProof = out.promotion || out;
        await UI.refreshTopStatus();
        await UI.navigate("approvals", false);
      } catch (e) {
        UI.toast(`Shadow promotion refused: ${e.message}`);
        btn.disabled = false;
      }
    });

    root.querySelectorAll(".app-activate-btn").forEach((btn) =>
      btn.addEventListener("click", async () => {
        const mid = btn.dataset.id;
        const res = await UI.confirmModal({
          eyebrow: "Activate Production Model",
          title: `Promote ${mid} to Production?`,
          body: "Only gate-passing versions with measured evaluations are permitted. Before/after fingerprints will be recorded.",
          requireReason: true,
          reasonPlaceholder: "Reason for activation…",
          okLabel: "Activate Model",
        });
        if (!res.confirmed) return;
        btn.disabled = true;
        try {
          const out = await UI.post("/registry/activate", { model_id: mid, reason: res.reason });
          UI.toast(`Activated ${mid} as Production`);
          pendingProof = out;
          await UI.refreshTopStatus();
          await UI.navigate("approvals", false);
          return;
        } catch (e) {
          UI.toast(`Activation refused: ${e.message}`);
          btn.disabled = false;
        }
      })
    );
  });
})();

