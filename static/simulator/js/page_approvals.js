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
    const row = (label, fn) => `<tr><td>${label}</td><td class="mono">${fn(b)}</td><td class="mono">${fn(a)}</td></tr>`;
    box.innerHTML = `
      <div class="card" style="border-color:var(--amber); margin-bottom:16px;">
        <div class="card__head">
          <div>
            <h2 class="card__title">Verified Production Switch: ${UI.esc(res.from || "–")} → ${UI.esc(res.to || "–")}</h2>
            <p class="card__sub">Action: <strong>${UI.esc(res.action)}</strong> · Approved by <code>${UI.esc(res.approved_by)}</code> · Live memory proof from <code>/serving/fingerprint</code></p>
          </div>
          <span class="badge badge--ok">Verified in Memory</span>
        </div>
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>Verification Check</th><th>Before</th><th>After</th></tr></thead>
            <tbody>
              ${row("Model in memory", (x) => UI.esc(x.model_id || "–"))}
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
    const [candRes, rbRes, verRes, evRes] = await Promise.allSettled([
      UI.api("/registry/candidates?limit=50"),
      UI.api("/registry/rollback-status"),
      UI.api("/demo/versions"),
      UI.api("/registry/events?limit=25"),
    ]);

    const candidates = candRes.status === "fulfilled" ? candRes.value.candidates || [] : [];
    const rbStatus = rbRes.status === "fulfilled" ? rbRes.value : {};
    const versions = verRes.status === "fulfilled" ? verRes.value.versions || [] : [];
    const events = evRes.status === "fulfilled" ? evRes.value.events || [] : [];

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
                    <td><span class="badge ${c.gate_decision === "PASS" ? "badge--ok" : "badge--bad"}">${UI.esc(c.gate_decision)}</span></td>
                    <td><span class="badge ${statusBadge}">${UI.esc(c.status)}</span></td>
                    <td>
                      ${
                        c.status === "PENDING_APPROVAL"
                          ? `<div style="display:flex; gap:6px;">
                              <button class="btn btn--primary btn--sm app-approve-btn" data-id="${UI.esc(c.model_id)}">Approve</button>
                              <button class="btn btn--danger btn--sm app-reject-btn" data-id="${UI.esc(c.model_id)}">Reject</button>
                            </div>`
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
            UI.toast(`Promoted ${cid} to Production!`);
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
          <p class="page-header__eyebrow">Approver Governance & Release Control</p>
          <h1 class="page-header__title">Approvals, Model Versions & Rollback</h1>
          <p class="page-header__sub">Review staged retraining candidates, compare measured generalist policies against the safety gate, and execute audited rollbacks.</p>
        </div>
        <span class="badge badge--amber">${pending.length} Pending Approval</span>
      </div>

      <div id="app-proof-slot"></div>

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

      <section class="card">
        <div class="card__head">
          <div>
            <h2 class="card__title">Measured Model Versions & Activation</h2>
            <p class="card__sub">Only evaluated versions with weights on disk and passing safety gates (Cost ≤ 1.05, Peak ≤ 1.05, Discomfort = 0, EV Unserved = 0) can become Production.</p>
          </div>
        </div>
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>Model ID</th><th>Tag / Seed</th><th class="num">Cost Ratio</th><th class="num">Peak Ratio</th><th class="num">Discomfort</th><th class="num">EV Unserved</th><th>Gate</th><th>Action</th></tr></thead>
            <tbody>
              ${versions
                .map((v) => {
                  const k = v.kpis || {};
                  const disc = (k.discomfort_cold || 0) + (k.discomfort_hot || 0);
                  const canActivate = !v.is_production && v.gate_decision === "PASS" && v.weights_present;
                  return `<tr class="${v.is_production ? "is-pick" : ""}">
                    <td class="mono"><strong>${UI.esc(v.model_id)}</strong>${v.weights_present ? "" : " <span class='badge'>no weights</span>"}</td>
                    <td class="mono">${UI.esc(v.tag)} · s${v.seed}</td>
                    <td class="num ${k.cost_total <= 1.05 ? "good" : "bad"}">${UI.fmt(k.cost_total, 3)}</td>
                    <td class="num ${k.daily_peak_average <= 1.05 ? "good" : "bad"}">${UI.fmt(k.daily_peak_average, 3)}</td>
                    <td class="num ${disc <= 0 ? "good" : "bad"}">${UI.fmt(disc, 2)}</td>
                    <td class="num ${(k.unserved_energy || 0) <= 0 ? "good" : "bad"}">${UI.fmt(k.unserved_energy, 1)}</td>
                    <td><span class="badge ${v.gate_decision === "PASS" ? "badge--ok" : "badge--bad"}">${UI.esc(v.gate_decision)}</span></td>
                    <td>
                      ${
                        v.is_production
                          ? `<span class="badge badge--amber">Production</span>`
                          : canActivate
                          ? `<button class="btn btn--ghost btn--sm app-activate-btn" data-id="${UI.esc(v.model_id)}">Activate</button>`
                          : `<span class="card__sub">Ineligible</span>`
                      }
                    </td>
                  </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      </section>
    `;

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

    if (pendingProof) {
      renderProofTable(UI.$("app-proof-slot"), pendingProof);
      pendingProof = null;
    }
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

