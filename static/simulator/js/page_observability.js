/*
 * Workspace 3: Monitoring — Live Observability & 5-Signal Drift Detection
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  UI.registerPage("observability", async (root, initialTab) => {
    let activeTab = initialTab === "drift" ? "drift" : "obs";

    const [obsRes, driftRes, catRes, latestRes] = await Promise.allSettled([
      UI.api("/observability/summary"),
      UI.api("/monitor/drift/status"),
      UI.api("/demo/drift/catalogue"),
      UI.api("/demo/drift/latest"),
    ]);

    const obs = obsRes.status === "fulfilled" ? obsRes.value : {};
    let drift = driftRes.status === "fulfilled" ? driftRes.value : {};
    const cat = catRes.status === "fulfilled" ? (catRes.value.modes || []) : [];
    let latest = latestRes.status === "fulfilled" ? latestRes.value : {};

    const health = obs.health || {};
    const active = health.active_model || {};
    const metrics = obs.metrics || {};
    const lat = metrics.latency || {};
    const recent = obs.recent_executions || [];

    const renderSignals = (rep) => {
      const s = rep?.signals || {};
      const pol = rep?.policy || {};
      const items = [
        { name: "Feature Drift", val: `${UI.fmt((rep?.drift_share ?? 0) * 100, 1)}%`, rule: "KS + PSI share ≥ 33%", on: Boolean(s.feature_drift) },
        { name: "Domain AUC", val: UI.fmt(rep?.domain_auc ?? 0.5, 3), rule: "Threshold ≥ 0.70", on: Boolean(s.domain_classifier) },
        { name: "Policy Impact", val: (pol.change >= 0 ? "+" : "") + UI.fmt(pol.change ?? 0, 3), rule: "Cost ratio delta ≥ 0.05", on: Boolean(s.policy_impact) },
        { name: "Data Quality", val: s.data_quality ? "ALERT" : "CLEAN", rule: "Out-of-range / stuck", on: Boolean(s.data_quality) },
        { name: "Evidently", val: rep?.evidently?.available ? (s.evidently ? "DRIFT" : "OK") : "KS/PSI", rule: rep?.evidently?.available ? "Dataset drift" : "Built-in fallback", on: Boolean(s.evidently) },
      ];
      return `<div class="signals-5">
        ${items.map((it) => `<div class="signal-card ${it.on ? "is-on" : ""}">
          <div class="signal-card__name">${UI.esc(it.name)}</div>
          <div class="signal-card__val">${UI.esc(it.val)}</div>
          <div class="signal-card__rule">${UI.esc(it.rule)}</div>
        </div>`).join("")}
      </div>`;
    };

    const renderFeatures = (rep) => {
      const feats = rep?.features || [];
      if (!feats.length) return `<div class="empty-box">Run a drift probe below to inspect per-feature KS &amp; PSI metrics.</div>`;
      return `<div class="table-wrap"><table>
        <thead><tr><th>Feature</th><th class="num">Ref Mean</th><th class="num">Window Mean</th><th class="num">KS Stat</th><th class="num">PSI</th><th>Status</th></tr></thead>
        <tbody>${feats.map((f) => `<tr>
          <td><strong>${UI.esc(f.label || f.feature)}</strong> <span class="mono" style="color:var(--ink-mute);">(${UI.esc(f.unit || "")})</span></td>
          <td class="num">${UI.fmt(f.ref_mean, 3)}</td>
          <td class="num">${UI.fmt(f.cur_mean, 3)}</td>
          <td class="num">${UI.fmt(f.ks_stat, 3)}</td>
          <td class="num">${UI.fmt(f.psi, 3)}</td>
          <td><span class="badge ${f.drifted ? "badge--bad" : "badge--ok"}">${f.drifted ? `DRIFT (${UI.esc(f.psi_band || "major")})` : "OK"}</span></td>
        </tr>`).join("")}</tbody>
      </table></div>`;
    };

    const renderDriftPanel = () => {
      const liveRep = drift.last_report || {};
      const st = String(latest.status || "ok").toLowerCase();
      const badgeCls = st === "alarm" ? "badge--bad" : st === "warning" ? "badge--warn" : "badge--ok";
      const rec = latest.recommendation || {};
      const bufCount = drift.current_buffer_size || 0;
      const minReq = liveRep.min_required || 20;
      const bufStatusText = liveRep.status === "INSUFFICIENT_DATA"
        ? `Warming (${bufCount}/${minReq})`
        : (liveRep.status || "NOMINAL");
      return `
        <div class="kpi-grid" style="margin-bottom:16px;">
          <div class="kpi-card">
            <span class="kpi-card__label">Live Buffer Status</span>
            <span class="kpi-card__value" id="d-buf-status">${UI.esc(bufStatusText)}</span>
            <span class="kpi-card__meta">${drift.background_service_running ? "Background worker active" : "Manual evaluation"}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Window Samples</span>
            <span class="kpi-card__value" id="d-buf-count">${bufCount} / ${drift.window_capacity || 200}</span>
            <span class="kpi-card__meta">Min ${minReq} for live PSI</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Lab Drift Share</span>
            <span class="kpi-card__value" id="d-share">${UI.fmt((latest.drift_share ?? 0) * 100, 1)}%</span>
            <span class="kpi-card__meta">Domain AUC ${UI.fmt(latest.domain_auc ?? 0.5, 3)}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Live Buffer Check</span>
            <div style="margin-top:6px;"><button class="btn btn--primary btn--sm" type="button" id="d-eval-btn">${bufCount < minReq ? "Seed & Evaluate" : "Evaluate Buffer"}</button></div>
          </div>
        </div>

        <div class="card" style="margin-bottom:16px;">
          <div class="card__head">
            <div><h2 class="card__title">5-Signal Drift Detector</h2><p class="card__sub">${UI.esc(rec.title || "Statistical and policy-impact drift indicators")}</p></div>
            <span class="badge ${badgeCls}" id="d-badge">${UI.esc(st.toUpperCase())}</span>
          </div>
          <div id="d-signals">${renderSignals(latest)}</div>
          ${rec.text ? `<p class="card__sub" id="d-rec" style="margin-top:12px;">${UI.esc(rec.text)}</p>` : `<p class="card__sub" id="d-rec" style="margin-top:12px;"></p>`}
        </div>

        <div class="card" style="margin-bottom:16px;">
          <div class="card__head">
            <div><h2 class="card__title">Drift Simulation Lab</h2><p class="card__sub">Inject synthetic distribution shifts to verify detection sensitivity</p></div>
          </div>
          <div class="controls-bar" style="padding:12px;">
            <div class="field">
              <label for="d-scen">Shift Mode</label>
              <select id="d-scen">${cat.map((c) => `<option value="${UI.esc(c.id)}">${UI.esc(c.label || c.id)}</option>`).join("")}</select>
            </div>
            <div class="field">
              <label for="d-sev">Severity: <strong id="d-sev-val">60%</strong></label>
              <input id="d-sev" type="range" min="0" max="1" step="0.05" value="0.6" />
            </div>
            <button class="btn btn--primary" type="button" id="d-run-btn">Run Drift Probe</button>
          </div>
        </div>

        <div class="card">
          <div class="card__head"><div><h2 class="card__title">Per-Feature Distribution Shift</h2><p class="card__sub">Reference (${latest.reference_rows || 336} rows) vs. Window (${latest.window_rows || 168} rows)</p></div></div>
          <div id="d-features">${renderFeatures(latest)}</div>
        </div>
      `;
    };

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Operations</p>
          <h1 class="page-header__title">Monitoring &amp; Drift</h1>
          <p class="page-header__sub">Inference latency, safety projections, and 5-signal statistical drift detection.</p>
        </div>
        <div class="page-header__actions">
          ${UI.can("manage_serving") ? `<button class="btn btn--ghost" type="button" id="m-reload">Reload Model</button>` : ""}
        </div>
      </div>

      <div class="subtabs" role="tablist">
        <button class="subtab ${activeTab === "obs" ? "is-active" : ""}" type="button" data-mtab="obs">Observability</button>
        <button class="subtab ${activeTab === "drift" ? "is-active" : ""}" type="button" data-mtab="drift">Drift Detection</button>
      </div>

      <!-- TAB 1: OBSERVABILITY -->
      <section id="mon-obs" ${activeTab === "obs" ? "" : "hidden"}>
        <div class="kpi-grid" style="margin-bottom:16px;">
          <div class="kpi-card">
            <span class="kpi-card__label">Active Model</span>
            <span class="kpi-card__value">${UI.esc(active.model_id || "unloaded")}</span>
            <span class="kpi-card__meta">${UI.esc(active.algorithm || "SAC")} · ${active.observation_dim || 51} dims</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Latency P95</span>
            <span class="kpi-card__value">${UI.fmt(lat.p95_ms ?? 0, 1)} ms</span>
            <span class="kpi-card__meta">P50 ${UI.fmt(lat.p50_ms ?? 0, 1)} ms · P99 ${UI.fmt(lat.p99_ms ?? 0, 1)} ms</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Total Inferences</span>
            <span class="kpi-card__value">${metrics.total_inferences ?? 0}</span>
            <span class="kpi-card__meta">${metrics.projected_count || 0} projected · ${metrics.fallback_count || 0} fallbacks</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Safety Compliance</span>
            <span class="kpi-card__value">${UI.fmt(metrics.safe_rate_pct ?? 100, 1)}%</span>
            <span class="kpi-card__meta">Fail-closed guardrails active</span>
          </div>
        </div>

        <div class="card">
          <div class="card__head">
            <div><h2 class="card__title">Execution Feed</h2><p class="card__sub">Recent <code>/predict</code> &amp; <code>/shadow/telemetry</code> events</p></div>
          </div>
          ${recent.length ? `<div class="table-wrap"><table>
            <thead><tr><th>Time</th><th>Asset</th><th>Outcome</th><th>Explanation</th><th class="num">Latency</th></tr></thead>
            <tbody>${recent.slice(0, 15).map((r) => `<tr>
              <td class="mono">${UI.esc(UI.relTime(r.timestamp))}</td>
              <td><strong>${UI.esc(String(r.asset_family || "–").replace(/_/g, " "))}</strong></td>
              <td><span class="badge ${r.is_safe ? "badge--ok" : "badge--bad"}">${r.is_safe ? (r.was_projected ? "Projected" : "Safe") : "Fallback"}</span></td>
              <td style="color:var(--ink-soft);">${UI.esc(r.explanation || "–")}</td>
              <td class="num">${UI.fmt(r.latency_ms, 1)} ms</td>
            </tr>`).join("")}</tbody>
          </table></div>` : `<div class="empty-box">No executions recorded yet.</div>`}
        </div>
      </section>

      <!-- TAB 2: DRIFT -->
      <section id="mon-drift" ${activeTab === "drift" ? "" : "hidden"}>
        ${renderDriftPanel()}
      </section>
    `;

    root.querySelectorAll("[data-mtab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTab = btn.dataset.mtab;
        root.querySelectorAll("[data-mtab]").forEach((b) => b.classList.toggle("is-active", b === btn));
        UI.$("mon-obs").hidden = activeTab !== "obs";
        UI.$("mon-drift").hidden = activeTab !== "drift";
      });
    });

    UI.$("m-reload")?.addEventListener("click", async () => {
      try {
        await UI.post("/reload", {});
        UI.toast("Production model reloaded.");
        await UI.refreshTopStatus();
        UI.navigate("observability", false);
      } catch (e) { UI.toast(`Reload failed: ${e.message}`); }
    });

    UI.$("d-sev")?.addEventListener("input", () => { UI.$("d-sev-val").textContent = `${Math.round(Number(UI.$("d-sev").value) * 100)}%`; });
    UI.$("d-eval-btn")?.addEventListener("click", async () => {
      const btn = UI.$("d-eval-btn");
      btn.disabled = true;
      try {
        const cur = drift.current_buffer_size || 0;
        const minReq = drift.last_report?.min_required || 20;
        if (cur < minReq) {
          btn.textContent = "Seeding…";
          const needed = minReq - cur;
          const payload = {
            asset_descriptor: [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
            observation: Array(42).fill(0.5),
            asset_family: "battery_storage",
          };
          await Promise.all(Array.from({ length: needed }, () => UI.post("/predict", payload)));
        }
        const r = await UI.post("/monitor/drift/evaluate", {});
        drift = await UI.api("/monitor/drift/status");
        UI.$("d-buf-status").textContent = r.status || "NOMINAL";
        UI.$("d-buf-count").textContent = `${drift.current_buffer_size || r.n_samples || 0} / ${drift.window_capacity || 200}`;
        btn.textContent = "Evaluate Buffer";
        UI.toast(`Live buffer (${r.n_samples ?? 0} samples): ${r.status || "evaluated"}`);
      } catch (e) {
        UI.toast(`Evaluation failed: ${e.message}`);
      } finally {
        btn.disabled = false;
      }
    });
    UI.$("d-run-btn")?.addEventListener("click", async () => {
      try {
        const r = await UI.post("/demo/drift/run", {
          mode: UI.$("d-scen").value,
          severity: Number(UI.$("d-sev").value),
        });
        latest = r;
        const st = String(r.status || "ok").toLowerCase();
        const badge = UI.$("d-badge");
        badge.className = `badge ${st === "alarm" ? "badge--bad" : st === "warning" ? "badge--warn" : "badge--ok"}`;
        badge.textContent = st.toUpperCase();
        UI.$("d-share").textContent = `${UI.fmt((r.drift_share ?? 0) * 100, 1)}%`;
        UI.$("d-signals").innerHTML = renderSignals(r);
        UI.$("d-features").innerHTML = renderFeatures(r);
        UI.$("d-rec").textContent = r.recommendation?.text || "";
        UI.toast(`Drift probe (${UI.$("d-scen").value}): ${st.toUpperCase()}`);
      } catch (e) { UI.toast(`Drift probe failed: ${e.message}`); }
    });
  });
})();
