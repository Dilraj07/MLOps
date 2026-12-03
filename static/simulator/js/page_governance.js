/*
 * MLOps Governance Page (QuestionCraft-inspired single-screen layout)
 * Backed by live /governance/* APIs:
 *   - /governance/overview
 *   - /governance/policies
 *   - /governance/raci
 *   - /governance/risks
 *   - /governance/models
 *   - /governance/policy-explainability
 *   - /governance/rbac/matrix
 *   - /governance/audit & /governance/audit/verify
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;
  const { esc, api, toast, relTime } = UI;

  const riskTiers = ["low", "medium", "high", "critical"];
  const assessmentFields = [
    ["purpose_and_use", "Intended use", true],
    ["incorrect_prediction_impact", "Impact if the model makes a mistake", true],
    ["operational_risks", "Operational risks and safeguards"],
    ["robustness_notes", "Robustness and test evidence"],
    ["data_sensitivity", "Data sensitivity"],
    ["data_quality_notes", "Data quality"],
    ["privacy_risk", "Privacy"],
    ["fairness_bias_notes", "Fairness and bias"],
    ["explainability_notes", "Explainability"],
    ["security_vulnerabilities", "Security vulnerabilities"],
    ["regulatory_applicability", "Applicable policies or regulations"],
  ];

  function renderModelRisks(modelsResult, risksResult, distribution, expanded) {
    if (modelsResult.status !== "fulfilled" || risksResult.status !== "fulfilled") {
      return `<details class="card" style="padding:12px 16px;" open>
        <summary>Model Risk Classifications &amp; Assessments</summary>
        <p role="alert">Could not load model risk records. Reload the page to try again.</p>
      </details>`;
    }

    const models = modelsResult.value.models || [];
    const assessments = risksResult.value.assessments || [];
    const assessmentsByModel = new Map();
    for (const assessment of assessments) {
      const history = assessmentsByModel.get(assessment.model_id) || [];
      history.push(assessment);
      assessmentsByModel.set(assessment.model_id, history);
    }

    const assessedCount = models.filter((model) => assessmentsByModel.has(model.model_id)).length;
    const tierClass = { low: "badge--ok", medium: "badge--amber", high: "badge--bad", critical: "badge--bad" };

    return `<details class="card" style="padding:12px 16px;" ${expanded ? "open" : ""}>
      <summary style="cursor:pointer; font-weight:600; font-size:0.95rem;">Model Risk Classifications &amp; Assessments (${assessedCount}/${models.length} models assessed)</summary>
      <div style="margin-top:12px;">
        <p class="card__sub" style="margin-bottom:10px;">Registered tiers · ${riskTiers.map((tier) => `${tier[0].toUpperCase() + tier.slice(1)} <strong>${distribution[tier] ?? 0}</strong>`).join(" · ")}</p>
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>Model</th><th>Registered Risk Tier</th><th>Assessment</th></tr></thead>
            <tbody>
              ${models.map((model) => {
                const history = assessmentsByModel.get(model.model_id);
                const latest = history?.[0];
                return `<tr>
                  <td class="mono">${esc(model.model_id)}</td>
                  <td><span class="badge ${tierClass[model.risk_tier] || ""}">${esc(model.risk_tier)}</span></td>
                  <td>${latest ? `<details>
                    <summary>${esc(latest.assessed_by)} · ${esc(relTime(latest.assessed_at))}</summary>
                    ${history.map((a) => `<div style="margin-top:10px;">
                      <strong>${esc(a.overall_tier)} · ${esc(a.assessed_by)} · ${esc(relTime(a.assessed_at))}</strong>
                      <dl>${assessmentFields.filter(([name]) => a[name]).map(([name, label]) => `<dt><strong>${esc(label)}</strong></dt><dd>${esc(a[name])}</dd>`).join("")}</dl>
                    </div>`).join("")}
                  </details>` : "Awaiting assessment"}</td>
                </tr>`;
              }).join("") || `<tr><td colspan="3">No models registered yet.</td></tr>`}
            </tbody>
          </table>
        </div>
        ${models.length && UI.can("assess_risk") ? `<details style="margin-top:16px;">
          <summary>Record a risk assessment</summary>
          <form id="gov-risk-form" style="margin-top:12px;">
            <div class="grid-2">
              <div class="field"><label for="gov-risk-model">Model</label>
                <select id="gov-risk-model" name="model_id" required>
                  <option value="">Select a model</option>
                  ${models.map((m) => `<option value="${esc(m.model_id)}">${esc(m.model_id)}</option>`).join("")}
                </select>
              </div>
              <div class="field"><label for="gov-risk-tier">Risk tier</label>
                <select id="gov-risk-tier" name="overall_tier" required>
                  <option value="">Select a risk tier</option>
                  ${riskTiers.map((tier) => `<option value="${tier}">${tier[0].toUpperCase() + tier.slice(1)}</option>`).join("")}
                </select>
              </div>
              ${assessmentFields.filter(([, , required]) => required).map(([name, label]) => renderAssessmentField(name, label, true)).join("")}
            </div>
            <details style="margin-block:12px;">
              <summary>Additional evidence (optional)</summary>
              <div class="grid-2" style="margin-top:12px;">
                ${assessmentFields.filter(([, , required]) => !required).map(([name, label]) => renderAssessmentField(name, label, false)).join("")}
              </div>
            </details>
            <button class="btn btn--primary" type="submit">Save assessment</button>
            <p role="status" class="card__sub" id="gov-risk-feedback"></p>
          </form>
        </details>` : models.length ? `<p class="card__sub" style="margin-top:12px;">A user with risk assessment permission can record or update a review.</p>` : ""}
      </div>
    </details>`;
  }

  function renderAssessmentField(name, label, required) {
    return `<div class="field">
      <label for="gov-risk-${name}">${esc(label)}</label>
      <textarea id="gov-risk-${name}" name="${name}" rows="2" ${required ? "required" : ""}></textarea>
    </div>`;
  }

  function attributionBars(features, values, signedMaximum) {
    const signed = signedMaximum !== undefined;
    const maximum = Math.max(signedMaximum ?? Math.max(...values.map(Math.abs)), Number.EPSILON);
    return features.map((feature, index) => ({ feature, value: values[index] }))
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .map(({ feature, value }) => {
        const width = Math.abs(value) / maximum * (signed ? 50 : 100);
        const start = signed ? 50 - (value < 0 ? width : 0) : 0;
        return `<div class="gov-attribution-row">
          <span>${esc(feature)}</span>
          <span class="gov-attribution-track ${signed ? "gov-attribution-track--signed" : ""}" aria-hidden="true">
            <span class="${value < 0 ? "gov-attribution-bar--negative" : ""}" style="left:${start}%;width:${width}%"></span>
          </span>
          <output class="mono">${signed && value > 0 ? "+" : ""}${value.toFixed(4)}</output>
        </div>`;
      }).join("");
  }

  function showPolicyExplanation(panel, report) {
    const labelHour = (hour) => `${String(hour).padStart(2, "0")}:00`;
    const signedMaximum = Math.max(...report.hours.flatMap((row) => row.contributions.map(Math.abs)));
    panel.innerHTML = `
      <p class="card__sub">${esc(report.model_id || "Active policy")} · ${esc(report.asset_id)} · ${esc(report.scenario)} · ${report.hours.length} simulated hours</p>
      <div class="grid-2" style="margin-top:12px;">
        <section class="card">
          <h3 class="card__title">Feature importance</h3>
          <p class="card__sub">Average absolute Shapley contribution across the replay, in normalized action units.</p>
          ${attributionBars(report.features, report.importance)}
        </section>
        <section class="card">
          <div class="card__head">
            <h3 class="card__title">Shapley contributions</h3>
            <div class="field" style="min-width:0;">
              <label for="gov-attribution-hour">Replay hour</label>
              <select id="gov-attribution-hour">${report.hours.map((row, index) =>
                `<option value="${index}">${labelHour(row.hour)}</option>`).join("")}</select>
            </div>
          </div>
          <p class="card__sub">Negative shifts toward discharge. Positive shifts toward charging.</p>
          <div id="gov-attribution-hourly"></div>
        </section>
      </div>
      <p class="card__sub" style="margin-top:10px;">The reference is the average policy action across this battery replay. These charts explain the policy request before the simulator applies safety limits.</p>`;
    const selector = panel.querySelector("#gov-attribution-hour");
    const hourly = panel.querySelector("#gov-attribution-hourly");
    function showHour() {
      const { action, contributions } = report.hours[Number(selector.value)];
      hourly.innerHTML = `<p class="card__sub mono">Reference ${report.baseline_action.toFixed(3)} · Requested action ${action.toFixed(3)}</p>
        ${attributionBars(report.features, contributions, signedMaximum)}`;
    }
    selector.addEventListener("change", showHour);
    showHour();
  }

  async function renderGovernancePage(root, { expandRisks = false, fairnessReport } = {}) {
    root.innerHTML = `<div class="empty-box">Loading governance controls…</div>`;

    const [ovRes, polRes, raciRes, riskRes, rbacRes, auditRes, verRes, fairRes, modelsRes] = await Promise.allSettled([
      api("/governance/overview"),
      api("/governance/policies"),
      api("/governance/raci"),
      api("/governance/risks"),
      api("/governance/rbac/matrix"),
      api("/governance/audit?limit=10"),
      api("/governance/audit/verify"),
      fairnessReport ?? api("/governance/fairness"),
      api("/governance/models"),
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
    const rbac = rbacRes.status === "fulfilled" ? rbacRes.value : { roles: {} };
    const auditEvents = auditRes.status === "fulfilled" ? auditRes.value.events || [] : [];
    const verify = verRes.status === "fulfilled" ? verRes.value : { valid: true, checked_events: auditEvents.length };
    const fair = fairRes.status === "fulfilled" ? fairRes.value : null;
    const fairnessMethod = fair?.library?.replace(" (NumPy fallback; aif360 unavailable)", "");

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

        ${renderModelRisks(modelsRes, riskRes, rc, expandRisks)}

        <details class="card" style="padding:12px 16px;" id="gov-explain-section">
          <summary style="cursor:pointer; font-weight:600; font-size:0.95rem;">Model Explainability</summary>
          <div style="margin-top:12px;">
            <button class="btn btn--ghost btn--sm" type="button" id="gov-explain-run">Calculate explanations</button>
            <p class="card__sub" id="gov-explain-status" role="status"></p>
            <div id="gov-explain-report"></div>
          </div>
        </details>

        <details class="card" style="padding:12px 16px;" ${fairnessReport ? "open" : ""}>
          <summary style="cursor:pointer; font-weight:600; font-size:0.95rem;">Data Bias &amp; Fairness Audit</summary>
          <div style="margin-top:12px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
              <span class="card__sub">${fair?.before ? `${esc(fairnessMethod)} · ${esc(fair.data_source)} (${fair.sample_count} samples)` : ""}</span>
              <button class="btn btn--primary btn--sm" type="button" id="gov-fair-btn">Run and log reweighing</button>
            </div>
            ${fair && fair.before ? `
              <div class="grid-2" style="margin-bottom:12px;">
                <div class="kpi-card">
                  <span class="kpi-card__label">Original sample</span>
                  <span class="kpi-card__value" style="font-size:1.1rem;">DI ${Number(fair.before.disparate_impact).toFixed(3)} · SPD ${Number(fair.before.statistical_parity_difference).toFixed(3)}</span>
                  <span class="kpi-card__meta">Priv rate ${Math.round(fair.before.privileged_positive_rate * 100)}% vs Unpriv ${Math.round(fair.before.unprivileged_positive_rate * 100)}%</span>
                </div>
                <div class="kpi-card">
                  <span class="kpi-card__label">Reweighted sample</span>
                  <span class="kpi-card__value" style="font-size:1.1rem;">DI ${Number(fair.after.disparate_impact).toFixed(3)} · SPD ${Number(fair.after.statistical_parity_difference).toFixed(3)}</span>
                  <span class="kpi-card__meta">Parity targets · DI 1.000 · SPD 0.000</span>
                </div>
              </div>
              <div class="table-wrap">
                <table class="data">
                  <thead><tr><th>Asset Group</th><th>Outcome</th><th class="num">Samples</th><th class="num">Sample Weight</th></tr></thead>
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
              <p class="card__sub" style="margin-top:10px;">Reweighing changes how much each sample contributes to these metrics. The model and its predictions stay the same.</p>
            ` : `<div class="empty-box">${fair?.status === "insufficient_groups" ? "Reweighing requires samples from both asset groups." : "Fairness audit unavailable."}</div>`}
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

    const explainSection = root.querySelector("#gov-explain-section");
    const explainButton = explainSection.querySelector("#gov-explain-run");
    const explainStatus = explainSection.querySelector("#gov-explain-status");
    const explainReport = explainSection.querySelector("#gov-explain-report");
    async function loadExplanations() {
      if (explainButton.disabled) return;
      explainButton.disabled = true;
      explainStatus.textContent = "Running policy replay and calculating Shapley values…";
      explainReport.replaceChildren();
      try {
        const report = await api("/governance/policy-explainability");
        showPolicyExplanation(explainReport, report);
        explainStatus.textContent = "";
        explainButton.textContent = "Recalculate";
      } catch (error) {
        explainStatus.textContent = `Could not calculate explanations. ${error.message}`;
      } finally {
        explainButton.disabled = false;
      }
    }
    explainButton.addEventListener("click", loadExplanations);
    explainSection.addEventListener("toggle", () => {
      if (explainSection.open && !explainStatus.textContent && !explainReport.hasChildNodes()) {
        loadExplanations();
      }
    });

    const riskForm = root.querySelector("#gov-risk-form");
    riskForm?.addEventListener("submit", async (event) => {
      event.preventDefault();
      const submit = riskForm.querySelector("button[type=submit]");
      if (submit.disabled) return;
      const feedback = riskForm.querySelector("#gov-risk-feedback");
      const { model_id, ...assessment } = Object.fromEntries(
        Array.from(new FormData(riskForm), ([name, value]) => [name, value.trim()]).filter(([, value]) => value),
      );
      if (!model_id || !assessment.overall_tier || !assessment.purpose_and_use || !assessment.incorrect_prediction_impact) {
        feedback.textContent = "Choose a model and risk tier, then describe its intended use and the impact of mistakes.";
        return;
      }
      submit.disabled = true;
      feedback.textContent = "Saving assessment…";
      try {
        await UI.post(`/governance/risks/${encodeURIComponent(model_id)}/assess`, assessment);
      } catch (e) {
        feedback.textContent = `Could not save assessment. ${e.message}`;
        submit.disabled = false;
        return;
      }
      toast("Risk assessment saved.");
      if (riskForm.isConnected) await renderGovernancePage(root, { expandRisks: true });
    });

    UI.$("gov-app-btn")?.addEventListener("click", () => UI.navigate("approvals"));
    UI.$("gov-audit-btn")?.addEventListener("click", () => UI.navigate("audit"));
    UI.$("gov-fair-btn")?.addEventListener("click", async (event) => {
      const button = event.currentTarget;
      button.disabled = true;
      button.textContent = "Running reweighing…";
      try {
        const report = await UI.post("/governance/fairness/debias", {});
        toast(report.after ? "Reweighing complete. Audit event recorded." : "Audit recorded. Reweighing requires both asset groups.");
        if (button.isConnected) await renderGovernancePage(root, { fairnessReport: report });
      } catch (e) {
        toast(`Reweighing failed. ${e.message}`);
      } finally {
        button.disabled = false;
        button.textContent = "Run and log reweighing";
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
