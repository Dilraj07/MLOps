/*
 * MLOps Governance Dashboard Pages (Part 2):
 * - gov_policies: Authoritative Policy Register & Regulatory Frameworks
 * - gov_approvals: Human-in-the-Loop Approval Workflows
 * - gov_risks: Model Risk Assessments & Risk Register
 * - gov_cards: Structured Model Cards & Documentation Completeness
 * - gov_violations: Policy Evaluation & Violations Log
 * - gov_incidents: Monitoring, Drift & Governance Incidents
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;
  const regTab = (id, fn) => window.EnergyGovTabs.registerGovTab(id, fn);

  // ── 7. Policies & Regulatory Frameworks ────────────────────────────
  regTab("gov_policies", async (root) => {
    const res = await UI.api("/governance/policies").catch(() => ({ policies: [] }));
    const policies = res.policies || [];

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Authoritative Sources</p>
          <h1 class="page-header__title">Governance Policies & Regulatory Frameworks</h1>
          <p class="page-header__sub">Each policy records its legal/standard origin, mandatory vs. voluntary status, applicability, technical control, and evidence.</p>
        </div>
      </div>

      <section class="card">
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>ID & Name</th><th>Source Type & Authority</th><th>Jurisdiction</th><th>Status</th><th>Technical Control & Evidence</th></tr></thead>
            <tbody>
              ${policies.map((p) => {
                const badge = p.mandatory_status === "mandatory" ? "badge--bad" : p.mandatory_status === "conditional_mandatory" ? "badge--amber" : "badge--ok";
                return `<tr>
                  <td><strong class="mono">${UI.esc(p.policy_id)}</strong><div style="font-weight:600;">${UI.esc(p.name)}</div><div class="card__sub">${UI.esc(p.description)}</div></td>
                  <td><span class="badge">${UI.esc(p.source_type)}</span><div class="card__sub">${UI.esc(p.issuing_authority)} (${UI.esc(p.section_article)})</div></td>
                  <td>${UI.esc(p.jurisdiction)}<div class="card__sub">v${UI.esc(p.version)}</div></td>
                  <td><span class="badge ${badge}">${UI.esc(p.mandatory_status)}</span><div class="card__sub">${UI.esc(p.applicability_conditions)}</div></td>
                  <td style="font-size:0.82rem;"><strong>Control:</strong> <code>${UI.esc(p.technical_control)}</code><br/><strong>Evidence:</strong> ${UI.esc(p.compliance_evidence)}</td>
                </tr>`;
              }).join("")}
            </tbody>
          </table>
        </div>
      </section>
    `;
  });

  // ── 8. HITL Approval Workflows ─────────────────────────────────────
  regTab("gov_approvals", async (root) => {
    const [appRes, modRes] = await Promise.allSettled([
      UI.api("/governance/approvals"),
      UI.api("/governance/models"),
    ]);
    const approvals = appRes.status === "fulfilled" ? appRes.value.approvals || [] : [];
    const models = modRes.status === "fulfilled" ? modRes.value.models || [] : [];

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Human-in-the-Loop</p>
          <h1 class="page-header__title">Approvals & Release Sign-Off</h1>
          <p class="page-header__sub">Authenticated approval decisions with separation-of-duties enforcement.</p>
        </div>
      </div>

      <section class="card" style="margin-bottom:16px;">
        <div class="card__head"><div><h2 class="card__title">Submit New Approval Request</h2></div></div>
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <select id="ga-req-model" style="height:34px; border-radius:6px; border:1px solid var(--border-strong); padding:0 8px;">
            ${models.map((m) => `<option value="${UI.esc(m.model_id)}">${UI.esc(m.model_id)}</option>`).join("")}
          </select>
          <select id="ga-req-action" style="height:34px; border-radius:6px; border:1px solid var(--border-strong); padding:0 8px;">
            <option value="promote_to_production">Promote to Production</option>
            <option value="promote_to_staging">Promote to Staging</option>
            <option value="deploy_high_risk">Deploy High-Risk Model</option>
            <option value="retire_model">Retire Model</option>
          </select>
          <input id="ga-req-just" type="text" placeholder="Justification…" style="flex:1; min-width:200px; height:34px; padding:4px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
          <button class="btn btn--primary" type="button" id="ga-req-submit">Submit Request</button>
        </div>
      </section>

      <section class="card">
        <div class="table-wrap">
          <table class="data">
            <thead><tr><th>Approval ID</th><th>Model</th><th>Action</th><th>Requester</th><th>Status</th><th>Decision</th><th>Controls</th></tr></thead>
            <tbody>
              ${approvals.map((a) => `
                <tr>
                  <td class="mono">${UI.esc(a.approval_id)}</td>
                  <td class="mono"><strong>${UI.esc(a.model_id)}</strong></td>
                  <td>${UI.esc(a.requested_action)}<div class="card__sub">${UI.esc(a.justification)}</div></td>
                  <td class="mono">${UI.esc(a.requester)}</td>
                  <td><span class="badge ${a.status === "approved" ? "badge--ok" : a.status === "rejected" || a.status === "expired" ? "badge--bad" : "badge--amber"}">${UI.esc(a.status)}</span></td>
                  <td class="mono">${UI.esc(a.decision_by || "–")}<div class="card__sub">${UI.esc(a.decision_comments || "")}</div></td>
                  <td>
                    ${["pending", "escalated", "changes_requested"].includes(a.status) ? `
                      <div style="display:flex; gap:4px; flex-wrap:wrap;">
                        <button class="btn btn--primary btn--sm ga-act-btn" data-id="${UI.esc(a.approval_id)}" data-act="approve">Approve</button>
                        <button class="btn btn--danger btn--sm ga-act-btn" data-id="${UI.esc(a.approval_id)}" data-act="reject">Reject</button>
                        <button class="btn btn--ghost btn--sm ga-act-btn" data-id="${UI.esc(a.approval_id)}" data-act="request_changes">Changes</button>
                        <button class="btn btn--ghost btn--sm ga-act-btn" data-id="${UI.esc(a.approval_id)}" data-act="escalate">Escalate</button>
                      </div>
                    ` : "Finalized"}
                  </td>
                </tr>
              `).join("") || `<tr><td colspan="7" style="text-align:center;">No approval requests yet.</td></tr>`}
            </tbody>
          </table>
        </div>
      </section>
    `;

    UI.$("ga-req-submit")?.addEventListener("click", async () => {
      try {
        await UI.post("/governance/approvals", {
          model_id: UI.$("ga-req-model").value,
          requested_action: UI.$("ga-req-action").value,
          justification: UI.$("ga-req-just").value || "Governance review requested",
        });
        UI.toast("Approval request submitted.");
        window.EnergyGovTabs.refreshTab("gov_approvals");
      } catch (err) {
        UI.toast(`Error: ${err.message}`);
      }
    });

    root.querySelectorAll(".ga-act-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        const act = b.dataset.act;
        try {
          await UI.post(`/governance/approvals/${b.dataset.id}/action`, {
            action: act,
            comments: `Action '${act}' via Governance UI`,
          });
          UI.toast(`Approval ${act} recorded.`);
          window.EnergyGovTabs.refreshTab("gov_approvals");
        } catch (err) {
          UI.toast(`Action blocked: ${err.message}`, 6000);
        }
      });
    });
  });

  // ── 9. Risk Assessments & Risk Register ────────────────────────────
  regTab("gov_risks", async (root) => {
    const [rRes, mRes] = await Promise.allSettled([UI.api("/governance/risks"), UI.api("/governance/models")]);
    const assessments = rRes.status === "fulfilled" ? rRes.value.assessments || [] : [];
    const register = rRes.status === "fulfilled" ? rRes.value.register || [] : [];
    const models = mRes.status === "fulfilled" ? mRes.value.models || [] : [];

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Risk Management</p>
          <h1 class="page-header__title">Model Risk Assessments & Risk Register</h1>
        </div>
      </div>

      <section class="card" style="margin-bottom:16px;">
        <div class="card__head"><div><h2 class="card__title">Submit Model Risk Assessment</h2></div></div>
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <select id="rk-model" style="height:34px; border-radius:6px; border:1px solid var(--border-strong); padding:0 8px;">
            ${models.map((m) => `<option value="${UI.esc(m.model_id)}">${UI.esc(m.model_id)}</option>`).join("")}
          </select>
          <select id="rk-tier" style="height:34px; border-radius:6px; border:1px solid var(--border-strong); padding:0 8px;">
            <option value="low">Low Risk</option>
            <option value="medium" selected>Medium Risk</option>
            <option value="high">High Risk</option>
            <option value="critical">Critical Risk</option>
          </select>
          <input id="rk-purpose" type="text" placeholder="Intended purpose & incorrect prediction impact…" style="flex:1; min-width:220px; height:34px; padding:4px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
          <button class="btn btn--primary" type="button" id="rk-submit">Record Assessment</button>
        </div>
      </section>

      <section class="grid-asymmetric">
        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Assessments (${assessments.length})</h2></div></div>
          <div class="table-wrap"><table class="data"><thead><tr><th>Model</th><th>Tier</th><th>Assessor</th></tr></thead><tbody>
            ${assessments.map((a) => `<tr><td class="mono">${UI.esc(a.model_id)}</td><td><span class="badge ${a.overall_tier === "high" || a.overall_tier === "critical" ? "badge--bad" : "badge--amber"}">${UI.esc(a.overall_tier)}</span></td><td class="mono">${UI.esc(a.assessed_by)}</td></tr>`).join("") || `<tr><td colspan="3">No risk assessments recorded yet.</td></tr>`}
          </tbody></table></div>
        </div>
        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Risk Register (${register.length})</h2></div></div>
          <div class="table-wrap"><table class="data"><thead><tr><th>Model</th><th>Description</th><th>Severity</th><th>Status</th></tr></thead><tbody>
            ${register.map((r) => `<tr><td class="mono">${UI.esc(r.model_id)}</td><td>${UI.esc(r.description)}</td><td><span class="badge badge--bad">${UI.esc(r.severity)}</span></td><td>${UI.esc(r.status)}</td></tr>`).join("") || `<tr><td colspan="4">No risk register items.</td></tr>`}
          </tbody></table></div>
        </div>
      </section>
    `;

    UI.$("rk-submit")?.addEventListener("click", async () => {
      const mid = UI.$("rk-model").value;
      try {
        await UI.post(`/governance/risks/${encodeURIComponent(mid)}/assess`, {
          overall_tier: UI.$("rk-tier").value,
          purpose_and_use: UI.$("rk-purpose").value || "Simulated building energy dispatch",
        });
        UI.toast("Risk assessment saved.");
        window.EnergyGovTabs.refreshTab("gov_risks");
      } catch (err) {
        UI.toast(`Error: ${err.message}`);
      }
    });
  });

  // ── 10. Model Cards & Documentation ────────────────────────────────
  regTab("gov_cards", async (root) => {
    const res = await UI.api("/governance/cards").catch(() => ({ cards: [] }));
    const cards = res.cards || [];

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Documentation</p>
          <h1 class="page-header__title">Model Cards & Completeness</h1>
          <p class="page-header__sub">Models with incomplete documentation (&lt;80%) are blocked from staging and production promotion.</p>
        </div>
      </div>

      <section class="card" style="margin-bottom:16px;">
        <div class="table-wrap"><table class="data"><thead><tr><th>Model ID</th><th>Stage</th><th>Completeness</th><th>Missing Mandatory Fields</th><th>Action</th></tr></thead><tbody>
          ${cards.map((c) => `<tr>
            <td class="mono"><strong>${UI.esc(c.model_id)}</strong></td>
            <td>${UI.esc(c.lifecycle_stage)}</td>
            <td><span class="badge ${c.completeness_score >= 0.8 ? "badge--ok" : "badge--bad"}">${Math.round((c.completeness_score || 0) * 100)}%</span></td>
            <td style="font-size:0.8rem;">${UI.esc((c.missing_fields || []).join(", ") || "None")}</td>
            <td><button class="btn btn--ghost btn--sm gc-edit-btn" data-id="${UI.esc(c.model_id)}">Edit Card</button></td>
          </tr>`).join("")}
        </tbody></table></div>
      </section>

      <section class="card" id="gc-editor" hidden></section>
    `;

    root.querySelectorAll(".gc-edit-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const c = cards.find((x) => x.model_id === btn.dataset.id) || {};
        const ed = UI.$("gc-editor");
        ed.hidden = false;
        ed.innerHTML = `
          <div class="card__head"><div><h2 class="card__title">Edit Model Card: ${UI.esc(c.model_id)}</h2></div></div>
          <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px;">
            <input id="gc-desc" placeholder="Description" value="${UI.esc(c.description || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gc-intended" placeholder="Intended Use" value="${UI.esc(c.intended_use || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gc-oos" placeholder="Out-of-Scope Use" value="${UI.esc(c.out_of_scope_use || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gc-train" placeholder="Training Data" value="${UI.esc(c.training_data || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gc-eval" placeholder="Evaluation Datasets" value="${UI.esc(c.evaluation_datasets || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gc-lim" placeholder="Limitations" value="${UI.esc(c.limitations || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gc-bias" placeholder="Known Biases" value="${UI.esc(c.known_biases || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gc-eth" placeholder="Ethical Considerations" value="${UI.esc(c.ethical_considerations || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gc-sec" placeholder="Security Considerations" value="${UI.esc(c.security_considerations || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gc-dep" placeholder="Deployment Constraints" value="${UI.esc(c.deployment_constraints || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
            <input id="gc-own" placeholder="Owner" value="${UI.esc(c.owner || c.model_owner || "")}" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
          </div>
          <div style="margin-top:12px;"><button class="btn btn--primary" type="button" id="gc-save-btn">Save Model Card</button></div>
        `;
        UI.$("gc-save-btn").addEventListener("click", async () => {
          try {
            await UI.post(`/governance/cards/${encodeURIComponent(c.model_id)}`, {
              description: UI.$("gc-desc").value,
              intended_use: UI.$("gc-intended").value,
              out_of_scope_use: UI.$("gc-oos").value,
              training_data: UI.$("gc-train").value,
              evaluation_datasets: UI.$("gc-eval").value,
              limitations: UI.$("gc-lim").value,
              known_biases: UI.$("gc-bias").value,
              ethical_considerations: UI.$("gc-eth").value,
              security_considerations: UI.$("gc-sec").value,
              deployment_constraints: UI.$("gc-dep").value,
              owner: UI.$("gc-own").value,
            });
            UI.toast("Model Card saved.");
            window.EnergyGovTabs.refreshTab("gov_cards");
          } catch (err) {
            UI.toast(`Error: ${err.message}`);
          }
        });
      });
    });
  });

  // ── 11. Governance Violations ──────────────────────────────────────
  regTab("gov_violations", async (root) => {
    const res = await UI.api("/governance/violations?only_failures=false&limit=100").catch(() => ({ evaluations: [] }));
    const evals = res.evaluations || [];
    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Policy Enforcement</p>
          <h1 class="page-header__title">Governance Policy Evaluations & Violations</h1>
        </div>
      </div>
      <section class="card">
        <div class="table-wrap"><table class="data"><thead><tr><th>Policy</th><th>Resource</th><th>Action</th><th>Result</th><th>Reason / Remediation</th></tr></thead><tbody>
          ${evals.map((e) => `<tr>
            <td class="mono">${UI.esc(e.policy_id)}<div class="card__sub">${UI.esc(e.policy_name || "")}</div></td>
            <td class="mono">${UI.esc(e.resource_id)}</td>
            <td>${UI.esc(e.action)}</td>
            <td><span class="badge ${e.result === "pass" ? "badge--ok" : "badge--bad"}">${UI.esc(e.result)}</span></td>
            <td>${UI.esc(e.failure_reason || e.evidence || "–")}<div class="card__sub">${UI.esc(e.required_remediation || "")}</div></td>
          </tr>`).join("") || `<tr><td colspan="5" style="text-align:center;">No policy evaluations recorded yet.</td></tr>`}
        </tbody></table></div>
      </section>
    `;
  });

  // ── 12. Incidents & Remediation ────────────────────────────────────
  regTab("gov_incidents", async (root) => {
    const [iRes, mRes] = await Promise.allSettled([UI.api("/governance/incidents"), UI.api("/governance/models")]);
    const incidents = iRes.status === "fulfilled" ? iRes.value.incidents || [] : [];
    const models = mRes.status === "fulfilled" ? mRes.value.models || [] : [];

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Monitoring & Feedback</p>
          <h1 class="page-header__title">Governance Incidents & Remediation</h1>
        </div>
      </div>

      <section class="card" style="margin-bottom:16px;">
        <div class="card__head"><div><h2 class="card__title">Create Incident</h2></div></div>
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <select id="gi-type" style="height:34px; border-radius:6px; border:1px solid var(--border-strong); padding:0 8px;">
            <option value="drift">Data / Concept Drift</option>
            <option value="performance_degradation">Performance Degradation</option>
            <option value="policy_violation">Policy Violation</option>
            <option value="security">Security / Unusual Access</option>
          </select>
          <select id="gi-sev" style="height:34px; border-radius:6px; border:1px solid var(--border-strong); padding:0 8px;">
            <option value="medium">Medium</option>
            <option value="high">High</option>
            <option value="critical">Critical</option>
          </select>
          <select id="gi-model" style="height:34px; border-radius:6px; border:1px solid var(--border-strong); padding:0 8px;">
            <option value="">(No specific model)</option>
            ${models.map((m) => `<option value="${UI.esc(m.model_id)}">${UI.esc(m.model_id)}</option>`).join("")}
          </select>
          <input id="gi-title" type="text" placeholder="Incident title…" style="flex:1; min-width:200px; height:34px; padding:4px 10px; border:1px solid var(--border-strong); border-radius:6px;" />
          <button class="btn btn--primary" type="button" id="gi-create">Create Incident</button>
        </div>
      </section>

      <section class="card">
        <div class="table-wrap"><table class="data"><thead><tr><th>Incident</th><th>Type & Severity</th><th>Model</th><th>Status</th><th>Action</th></tr></thead><tbody>
          ${incidents.map((i) => `<tr>
            <td><strong>${UI.esc(i.title)}</strong><div class="card__sub">${UI.esc(i.description)}</div></td>
            <td>${UI.esc(i.incident_type)} <span class="badge ${i.severity === "critical" || i.severity === "high" ? "badge--bad" : "badge--amber"}">${UI.esc(i.severity)}</span></td>
            <td class="mono">${UI.esc(i.model_id || "–")}</td>
            <td><span class="badge ${i.status === "resolved" || i.status === "closed" ? "badge--ok" : "badge--bad"}">${UI.esc(i.status)}</span></td>
            <td>${i.status !== "closed" ? `<button class="btn btn--primary btn--sm gi-res-btn" data-id="${UI.esc(i.incident_id)}">Resolve & Close</button>` : "Closed"}</td>
          </tr>`).join("") || `<tr><td colspan="5" style="text-align:center;">No incidents recorded.</td></tr>`}
        </tbody></table></div>
      </section>
    `;

    UI.$("gi-create")?.addEventListener("click", async () => {
      try {
        await UI.post("/governance/incidents", {
          incident_type: UI.$("gi-type").value,
          severity: UI.$("gi-sev").value,
          model_id: UI.$("gi-model").value || null,
          title: UI.$("gi-title").value || "Manual governance incident",
          description: "Reported from Governance Incidents console.",
        });
        UI.toast("Incident created.");
        window.EnergyGovTabs.refreshTab("gov_incidents");
      } catch (err) {
        UI.toast(`Error: ${err.message}`);
      }
    });

    root.querySelectorAll(".gi-res-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await UI.post(`/governance/incidents/${b.dataset.id}`, {
            status: "closed",
            remediation_notes: "Remediated and closed via Governance Console.",
          });
          UI.toast("Incident closed.");
          window.EnergyGovTabs.refreshTab("gov_incidents");
        } catch (err) {
          UI.toast(`Error: ${err.message}`);
        }
      });
    });
  });
})();
