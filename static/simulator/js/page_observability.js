/*
 * Workspace 3: Monitoring — Live Observability & Full Drift Detection Lab
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  const pval = (p) => (p < 0.0001 ? "< 0.0001" : Number(p).toFixed(4));

  const SIGNALS = [
    ["evidently", "Evidently DataDrift", (r) => (r.evidently?.available ? `${Math.round(r.evidently.drift_share * 6)}/6 cols` : "Built-in KS/PSI"), (t) => `drift at ≥ ${Math.round((t?.evidently_dataset_share ?? 0.5) * 100)}%`],
    ["feature_drift", "Feature Drift", (r) => `${Math.round((r.drift_share ?? 0) * 6)}/6 features`, (t) => `alarm at ≥ ${Math.round((t?.drift_share_alarm ?? 0.33) * 6)} of 6`],
    ["domain_classifier", "Window vs Ref AUC", (r) => `AUC ${UI.fmt(r.domain_auc, 2)}`, (t) => `warn ≥ ${t?.auc_warning ?? 0.6} · alarm ≥ ${t?.auc_alarm ?? 0.7}`],
    ["data_quality", "Data Quality", (r) => {
      const bad = (r.features || []).filter((f) => f.out_of_range >= (r.thresholds?.quality_alarm ?? 0.05) || f.stuck_increase >= (r.thresholds?.stuck_alarm ?? 0.25));
      return bad.length ? bad.map((f) => f.label).join(", ") : "all in range";
    }, (t) => `alarm ≥ ${Math.round((t?.quality_alarm ?? 0.05) * 100)}% out-of-range`],
    ["policy_impact", "Policy Cost Impact", (r) => (r.policy ? `${r.policy.change >= 0 ? "+" : ""}${UI.fmt(r.policy.change, 3)}` : "no model"), (t) => `alarm if > +${t?.policy_alarm ?? 0.05}`],
  ];

  function drawHist(container, f) {
    if (!container || !f || !f.histogram) return;
    const W = Math.max(280, container.clientWidth || 380);
    const H = container.clientHeight || 220;
    const m = { l: 36, r: 10, t: 12, b: 26 };
    const h = f.histogram;
    const n = h.reference.length;
    const max = Math.max(...h.reference, ...h.window, 0.01);
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    const bw = pw / n;
    const y = (v) => m.t + ph - (v / max) * ph;
    const svg = UI.svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    UI.svgEl("line", { x1: m.l, x2: W - m.r, y1: m.t + ph, y2: m.t + ph, stroke: "var(--ink)" }, svg);
    for (let i = 0; i < n; i++) {
      const x = m.l + i * bw;
      UI.svgEl("rect", { x: x + bw * 0.12, y: y(h.reference[i]), width: bw * 0.36, height: m.t + ph - y(h.reference[i]), fill: "var(--ink)", rx: 1.5 }, svg);
      UI.svgEl("rect", { x: x + bw * 0.50, y: y(h.window[i]), width: bw * 0.36, height: m.t + ph - y(h.window[i]), fill: "var(--c-rbc)", rx: 1.5 }, svg);
      if (i % 3 === 0) UI.svgEl("text", { x, y: H - 8 }, svg).textContent = Number(h.edges[i]).toFixed(Math.abs(h.edges[i]) < 2 ? 2 : 0);
    }
    UI.svgEl("text", { x: m.l - 6, y: m.t + 8, "text-anchor": "end" }, svg).textContent = `${Math.round(max * 100)}%`;
    container.replaceChildren(svg);
  }

  UI.registerPage("observability", async (root, initialTab) => {
    let activeTab = initialTab === "drift" ? "drift" : "obs";
    const canRun = UI.can("run_drift_lab");

    const [obsRes, liveRes, catRes, latestRes, histRes, incRes] = await Promise.allSettled([
      UI.api("/observability/summary"),
      UI.api("/monitor/drift/status"),
      UI.api("/demo/drift/catalogue"),
      UI.api("/demo/drift/latest"),
      UI.api("/demo/drift/history?limit=15"),
      canRun ? UI.api("/alerts/drift/history?limit=25") : Promise.resolve({ incidents: [] }),
    ]);

    const obs = obsRes.status === "fulfilled" ? obsRes.value : {};
    let live = liveRes.status === "fulfilled" ? liveRes.value : {};
    const catalogue = catRes.status === "fulfilled" ? catRes.value : { modes: [] };
    const latest = latestRes.status === "fulfilled" && latestRes.value?.status ? latestRes.value : null;
    const runs = histRes.status === "fulfilled" ? (histRes.value.runs || []) : [];
    const incidents = incRes.status === "fulfilled" ? (incRes.value.incidents || []) : [];

    const health = obs.health || {};
    const active = health.active_model || {};
    const metrics = obs.metrics || {};
    const lat = metrics.latency || {};
    const recent = obs.recent_executions || [];

    const driftState = {
      mode: latest?.injected?.mode || "none",
      report: latest,
      feature: null,
    };

    const renderLiveCard = (d) => {
      const box = UI.$("drift-live-card");
      if (!box) return;
      const rep = d.last_report || {};
      const bufCount = d.current_buffer_size || 0;
      const minReq = rep.min_required || 20;
      const statusText = rep.status === "INSUFFICIENT_DATA" ? `Warming (${bufCount}/${minReq})` : (rep.status || "NOMINAL");
      box.innerHTML = `
        <div class="card__head">
          <div>
            <h2 class="card__title">Continuous Live Traffic Buffer</h2>
            <p class="card__sub">Streaming observations from <code>POST /predict</code> checked against baseline via PSI &amp; KS</p>
          </div>
          ${canRun
            ? `<button class="btn btn--ghost btn--sm" type="button" id="drift-eval-live">${bufCount < minReq ? "Seed &amp; Evaluate Buffer" : "Evaluate Buffer Now"}</button>`
            : `<span class="badge">Read-only (${UI.esc(UI.effectiveRole())})</span>`}
        </div>
        <div class="kpi-grid">
          <div class="kpi-card">
            <span class="kpi-card__label">Monitor Status</span>
            <span class="kpi-card__value">${UI.esc(statusText)}</span>
            <span class="kpi-card__meta">Worker: ${d.background_service_running ? "Running" : "Stopped"}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Rolling Buffer</span>
            <span class="kpi-card__value">${bufCount} / ${d.window_capacity || 200}</span>
            <span class="kpi-card__meta">Total recorded: ${d.total_inferences_recorded || 0}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Mean / Max PSI</span>
            <span class="kpi-card__value">${UI.fmt(rep.mean_psi ?? 0, 3)} / ${UI.fmt(rep.max_psi ?? 0, 3)}</span>
            <span class="kpi-card__meta">Threshold: 0.200</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Drifted Features</span>
            <span class="kpi-card__value">${(rep.drifted_features || []).length}</span>
            <span class="kpi-card__meta">${(rep.drifted_features || []).slice(0, 3).join(", ") || "None"}</span>
          </div>
        </div>`;

      UI.$("drift-eval-live")?.addEventListener("click", async () => {
        const btn = UI.$("drift-eval-live");
        btn.disabled = true;
        try {
          if ((d.current_buffer_size || 0) < minReq) {
            btn.textContent = "Seeding…";
            const needed = minReq - (d.current_buffer_size || 0);
            const payload = {
              asset_descriptor: [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
              observation: Array(42).fill(0.5),
              asset_family: "battery_storage",
            };
            await Promise.all(Array.from({ length: needed }, () => UI.post("/predict", payload)));
          }
          const r = await UI.post("/monitor/drift/evaluate", {});
          UI.toast(`Live drift evaluation: ${r.status}`);
          live = await UI.api("/monitor/drift/status");
          renderLiveCard(live);
        } catch (e) {
          UI.toast(`Evaluation failed: ${e.message}`);
        } finally {
          btn.disabled = false;
        }
      });
    };

    const renderReport = () => {
      const box = UI.$("drift-lab-out");
      if (!box) return;
      const r = driftState.report;
      if (!r) {
        box.innerHTML = `<div class="empty-box">No Drift Lab report yet. Select a scenario above and click Run Drift Detection.</div>`;
        return;
      }
      const inj = r.injected || {};
      const feats = r.features || [];
      const feat = driftState.feature || (feats.find((f) => f.drifted) || feats[0])?.feature;
      driftState.feature = feat;
      const badgeCls = r.status === "stable" ? "badge--ok" : r.status === "warning" ? "badge--warn" : "badge--bad";
      box.innerHTML = `
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:12px; padding:14px 0; border-bottom:1px solid var(--border); margin-bottom:14px;">
          <div>
            <span class="badge ${badgeCls}" style="font-size:0.84rem; padding:4px 12px;">${UI.esc(String(r.status).toUpperCase())}</span>
            <span class="mono" style="margin-left:10px; color:var(--ink-mute);">${r.window_rows} window rows vs ${r.reference_rows} ref rows · seed ${inj.seed ?? 42}</span>
          </div>
          <div style="border-left:3px solid var(--lavender-ink); padding-left:12px; max-width:520px;">
            <div class="mono" style="font-size:0.7rem; text-transform:uppercase; color:var(--lavender-ink);">Recommended · ${UI.esc(String(r.recommendation?.action || "").replace(/_/g, " "))}</div>
            <strong>${UI.esc(r.recommendation?.title || "")}</strong>
            <p class="card__sub">${UI.esc(r.recommendation?.text || "")}</p>
          </div>
        </div>
        <div class="signals-5">
          ${SIGNALS.map(([k, name, val, rule]) => `
            <div class="signal-card ${r.signals?.[k] ? "is-on" : ""}">
              <div class="signal-card__name">${UI.esc(name)}</div>
              <div class="signal-card__val">${UI.esc(val(r))}</div>
              <div class="signal-card__rule">${UI.esc(rule(r.thresholds))}</div>
            </div>`).join("")}
        </div>
        <div class="grid-asymmetric" style="margin-top:16px;">
          <div class="table-wrap">
            <div class="card__head">
              <span class="card__title" style="font-size:0.92rem;">Per-Feature KS &amp; PSI (click row to inspect)</span>
              ${r.evidently?.available && canRun ? `<a class="btn btn--ghost btn--sm" href="/demo/drift/evidently-report" target="_blank" rel="noopener">Evidently Report ↗</a>` : ""}
            </div>
            <table>
              <thead><tr><th>Feature</th><th class="num">Ref Mean</th><th class="num">Win Mean</th><th class="num">KS p</th><th class="num">PSI</th><th>Verdict</th></tr></thead>
              <tbody>
                ${feats.map((f) => `<tr data-feat="${f.feature}" style="cursor:pointer; ${f.feature === feat ? "background:var(--mint);" : ""}">
                  <td><strong>${UI.esc(f.label)}</strong></td>
                  <td class="num">${UI.fmt(f.ref_mean, 2)}</td>
                  <td class="num">${UI.fmt(f.cur_mean, 2)}</td>
                  <td class="num">${pval(f.ks_p)}</td>
                  <td class="num">${UI.fmt(f.psi, 3)}</td>
                  <td><span class="badge ${f.drifted ? "badge--bad" : "badge--ok"}">${f.drifted ? f.psi_band : "stable"}</span></td>
                </tr>`).join("")}
              </tbody>
            </table>
          </div>
          <div>
            <h3 class="card__title" style="font-size:0.92rem; margin-bottom:8px;" id="drift-hist-lbl"></h3>
            <div class="chart" id="drift-hist-chart"></div>
            <div class="legend" style="margin-top:6px;">
              <span><i class="box" style="background:var(--ink)"></i>Reference</span>
              <span><i class="box" style="background:var(--c-rbc)"></i>Monitoring Window</span>
            </div>
          </div>
        </div>
        <details style="margin-top:14px; border-top:1px solid var(--border); padding-top:10px;">
          <summary class="mono" style="cursor:pointer; font-size:0.76rem; color:var(--ink-soft);">Injected Ground Truth (hidden from detector)</summary>
          <p class="card__sub" style="margin-top:8px;"><strong>${UI.esc(inj.label || "")}</strong> (${Math.round((inj.severity ?? 0) * 100)}% of window): ${UI.esc(inj.simulates || "")} — ${UI.esc(inj.real_cause || "")}</p>
        </details>`;

      box.querySelectorAll("tr[data-feat]").forEach((tr) =>
        tr.addEventListener("click", () => {
          driftState.feature = tr.dataset.feat;
          renderReport();
        })
      );
      const chosen = feats.find((f) => f.feature === feat);
      if (chosen) {
        UI.$("drift-hist-lbl").textContent = `${chosen.label} (${chosen.unit})`;
        drawHist(UI.$("drift-hist-chart"), chosen);
      }
    };

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Operations</p>
          <h1 class="page-header__title">Monitoring &amp; Drift</h1>
          <p class="page-header__sub">Inference latency, safety projections, live traffic buffer, and controlled drift lab.</p>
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

      <!-- TAB 2: DRIFT DETECTION -->
      <section id="mon-drift" class="stack-16" ${activeTab === "drift" ? "" : "hidden"}>
        <section class="card" id="drift-live-card"></section>

        <section class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Controlled Drift Lab</h2>
              <p class="card__sub">Evaluate how the detector classifies 7-day telemetry windows against the 14-day reference</p>
            </div>
            ${!canRun ? `<span class="badge badge--warn">Auditor role required</span>` : ""}
          </div>
          <form class="controls-bar" id="drift-run-form">
            <div class="field" style="flex:1 1 340px;">
              <label>Drift Scenario</label>
              <div class="segmented" id="drift-mode-seg" style="flex-wrap:wrap;">
                ${(catalogue.modes || []).map((m) => `<button type="button" data-mode="${m.id}" class="${m.id === driftState.mode ? "on" : ""}">${UI.esc(m.label)}</button>`).join("")}
              </div>
            </div>
            <div class="field">
              <label for="drift-sev-in">Severity: <strong id="drift-sev-val">60%</strong></label>
              <input id="drift-sev-in" type="range" min="0" max="1" step="0.05" value="0.6" ${canRun ? "" : "disabled"} />
            </div>
            <div class="field" style="min-width:84px;">
              <label for="drift-seed-in">Seed</label>
              <input id="drift-seed-in" type="number" min="0" value="42" style="width:84px;" ${canRun ? "" : "disabled"} />
            </div>
            <button class="btn btn--primary" type="submit" id="drift-go-btn" ${canRun ? "" : "disabled"}>Run Drift Detection</button>
          </form>
          <div id="drift-lab-out"></div>
        </section>

        <section class="grid-2">
          <div class="card">
            <div class="card__head"><h2 class="card__title">Drift Lab Run History</h2></div>
            <div class="table-wrap" style="max-height:260px; overflow:auto;">
              <table>
                <thead><tr><th>Mode</th><th class="num">Severity</th><th>Status</th><th class="num">AUC</th><th>Action</th></tr></thead>
                <tbody id="drift-hist-body">
                  ${runs.length
                    ? runs.slice(0, 15).map((r) => `<tr><td>${UI.esc(r.mode.replace(/_/g, " "))}</td><td class="num">${Math.round(r.severity * 100)}%</td><td><span class="badge">${UI.esc(r.status)}</span></td><td class="num">${UI.fmt(r.domain_auc, 2)}</td><td>${UI.esc(r.action.replace(/_/g, " "))}</td></tr>`).join("")
                    : `<tr><td colspan="5" style="text-align:center; color:var(--ink-mute);">No drift lab runs yet.</td></tr>`}
                </tbody>
              </table>
            </div>
          </div>
          <div class="card">
            <div class="card__head"><h2 class="card__title">Drift Alert Incidents</h2></div>
            <div class="table-wrap" style="max-height:260px; overflow:auto;">
              ${canRun
                ? `<table>
                    <thead><tr><th>Time</th><th>Source</th><th>Severity</th><th>Action Taken</th></tr></thead>
                    <tbody>
                      ${incidents.length
                        ? incidents.slice(-15).reverse().map((i) => `<tr><td class="mono">${UI.esc((i.timestamp_iso || "").slice(11, 19))}</td><td>${UI.esc(i.source || i.dataset_name || "–")}</td><td>${UI.esc(i.severity || "–")}</td><td>${UI.esc(i.action_taken || i.status || "–")}</td></tr>`).join("")
                        : `<tr><td colspan="4" style="text-align:center; color:var(--ink-mute);">No drift incidents logged.</td></tr>`}
                    </tbody>
                  </table>`
                : `<div class="empty-box">Drift incident audit records require the Auditor or Approver role.</div>`}
            </div>
          </div>
        </section>
      </section>
    `;

    renderLiveCard(live);
    renderReport();

    root.querySelectorAll("[data-mtab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTab = btn.dataset.mtab;
        root.querySelectorAll("[data-mtab]").forEach((b) => b.classList.toggle("is-active", b === btn));
        UI.$("mon-obs").hidden = activeTab !== "obs";
        UI.$("mon-drift").hidden = activeTab !== "drift";
        if (activeTab === "drift") renderReport();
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

    UI.$("drift-mode-seg")?.querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        driftState.mode = b.dataset.mode;
        UI.$("drift-mode-seg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      })
    );
    UI.$("drift-sev-in")?.addEventListener("input", () => {
      UI.$("drift-sev-val").textContent = `${Math.round(UI.$("drift-sev-in").value * 100)}%`;
    });
    UI.$("drift-run-form")?.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      if (!canRun) return;
      const btn = UI.$("drift-go-btn");
      btn.disabled = true;
      btn.textContent = "Detecting…";
      try {
        driftState.report = await UI.post("/demo/drift/run", {
          mode: driftState.mode,
          severity: Number(UI.$("drift-sev-in").value),
          seed: Number(UI.$("drift-seed-in").value) || 0,
        });
        driftState.feature = null;
        renderReport();
        const h = await UI.api("/demo/drift/history?limit=15");
        UI.$("drift-hist-body").innerHTML = (h.runs || [])
          .map((r) => `<tr><td>${UI.esc(r.mode.replace(/_/g, " "))}</td><td class="num">${Math.round(r.severity * 100)}%</td><td><span class="badge">${UI.esc(r.status)}</span></td><td class="num">${UI.fmt(r.domain_auc, 2)}</td><td>${UI.esc(r.action.replace(/_/g, " "))}</td></tr>`)
          .join("");
      } catch (e) {
        UI.toast(`Drift run failed: ${e.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Drift Detection";
      }
    });
  });
})();
