/*
 * Page 4: Drift & Data Monitoring
 * Combines the Live Continuous Traffic Drift Monitor (/monitor/drift/*) and the Drift Lab (/demo/drift/*).
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  const pval = (p) => (p < 0.0001 ? "< 0.0001" : Number(p).toFixed(4));

  const SIGNALS = [
    ["evidently", "Evidently DataDrift", (r) => (r.evidently?.available ? `${Math.round(r.evidently.drift_share * 6)}/6 cols` : "not installed"), (t) => `drift at ≥ ${t.evidently_dataset_share * 100}%`],
    ["feature_drift", "Feature Drift", (r) => `${Math.round(r.drift_share * 6)}/6 features`, (t) => `alarm at ≥ ${Math.round(t.drift_share_alarm * 6)} of 6`],
    ["domain_classifier", "Window vs Ref AUC", (r) => `AUC ${UI.fmt(r.domain_auc, 2)}`, (t) => `warn ≥ ${t.auc_warning} · alarm ≥ ${t.auc_alarm}`],
    ["data_quality", "Data Quality", (r) => { const bad = r.features.filter((f) => f.out_of_range >= r.thresholds.quality_alarm || f.stuck_increase >= r.thresholds.stuck_alarm); return bad.length ? bad.map((f) => f.label).join(", ") : "all in range"; }, (t) => `alarm ≥ ${t.quality_alarm * 100}% out-of-range`],
    ["policy_impact", "Policy Cost Impact", (r) => (r.policy ? `${r.policy.change >= 0 ? "+" : ""}${UI.fmt(r.policy.change, 3)}` : "no model"), (t) => `alarm if > +${t.policy_alarm}`],
  ];

  function drawHist(container, f) {
    if (!container || !f) return;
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
      UI.svgEl("rect", { x: x + bw * 0.12, y: y(h.reference[i]), width: bw * 0.36, height: m.t + ph - y(h.reference[i]), fill: "var(--ink)" }, svg);
      UI.svgEl("rect", { x: x + bw * 0.50, y: y(h.window[i]), width: bw * 0.36, height: m.t + ph - y(h.window[i]), fill: "var(--amber)", stroke: "var(--amber-ink)" }, svg);
      if (i % 3 === 0) UI.svgEl("text", { x, y: H - 8 }, svg).textContent = Number(h.edges[i]).toFixed(Math.abs(h.edges[i]) < 2 ? 2 : 0);
    }
    UI.svgEl("text", { x: m.l - 6, y: m.t + 8, "text-anchor": "end" }, svg).textContent = `${Math.round(max * 100)}%`;
    container.replaceChildren(svg);
  }

  UI.registerPage("drift", async (root) => {
    const canRun = UI.can("run_drift_lab");
    const [liveRes, catRes, latestRes, histRes, incRes] = await Promise.allSettled([
      UI.api("/monitor/drift/status"),
      UI.api("/demo/drift/catalogue"),
      UI.api("/demo/drift/latest"),
      UI.api("/demo/drift/history?limit=100"),
      canRun ? UI.api("/alerts/drift/history?limit=25") : Promise.resolve({ incidents: [] }),
    ]);

    const live = liveRes.status === "fulfilled" ? liveRes.value : {};
    const catalogue = catRes.status === "fulfilled" ? catRes.value : { modes: [] };
    const latest = latestRes.status === "fulfilled" && latestRes.value?.status ? latestRes.value : null;
    const runs = histRes.status === "fulfilled" ? histRes.value.runs || [] : [];
    const incidents = incRes.status === "fulfilled" ? incRes.value.incidents || [] : [];

    const state = {
      mode: latest?.injected?.mode || "none",
      report: latest,
      feature: null,
    };

    const renderLiveCard = (d) => {
      const box = UI.$("drift-live-card");
      if (!box) return;
      const rep = d.last_report || {};
      box.innerHTML = `
        <div class="card__head">
          <div>
            <h2 class="card__title">Continuous Live Traffic Buffer</h2>
            <p class="card__sub">Streaming observations from <code>POST /predict</code> checked against baseline via PSI & KS</p>
          </div>
          ${
            canRun
              ? `<button class="btn btn--ghost btn--sm" type="button" id="drift-eval-live">Evaluate Buffer Now</button>`
              : `<span class="badge">Read-only (${UI.esc(UI.effectiveRole())})</span>`
          }
        </div>
        <div class="kpi-grid" style="margin-bottom:0;">
          <div class="kpi-card">
            <span class="kpi-card__label">Monitor Status</span>
            <span class="kpi-card__value">${UI.esc(rep.status || "UNINITIALIZED")}</span>
            <span class="kpi-card__meta">Background worker: ${d.background_service_running ? "Running" : "Stopped"}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Rolling Buffer</span>
            <span class="kpi-card__value">${d.current_buffer_size || 0} / ${d.window_capacity || 200}</span>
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
        try {
          const r = await UI.post("/monitor/drift/evaluate", {});
          UI.toast(`Live drift evaluation: ${r.status}`);
          const updated = await UI.api("/monitor/drift/status");
          renderLiveCard(updated);
        } catch (e) {
          UI.toast(`Evaluation failed: ${e.message}`);
        }
      });
    };

    const renderReport = () => {
      const box = UI.$("drift-lab-out");
      if (!box) return;
      const r = state.report;
      if (!r) {
        box.innerHTML = `<div class="empty-box">No Drift Lab report yet. ${canRun ? "Select a scenario above and click Run Drift Detection." : "An Auditor or Approver must trigger a run first."}</div>`;
        return;
      }
      const inj = r.injected;
      const feat = state.feature || (r.features.find((f) => f.drifted) || r.features[0]).feature;
      state.feature = feat;
      const badgeCls = r.status === "stable" ? "badge--ok" : r.status === "warning" ? "badge--warn" : "badge--bad";
      box.innerHTML = `
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:12px; padding-bottom:12px; border-bottom:1px solid var(--border); margin-bottom:12px;">
          <div>
            <span class="badge ${badgeCls}" style="font-size:0.85rem; padding:5px 12px;">${UI.esc(r.status.toUpperCase())}</span>
            <span class="mono" style="margin-left:10px; color:var(--ink-mute);">${r.window_rows} window rows vs ${r.reference_rows} ref rows · seed ${inj.seed}</span>
          </div>
          <div style="border-left:3px solid var(--amber); padding-left:12px; max-width:520px;">
            <div class="mono" style="font-size:0.7rem; text-transform:uppercase; color:var(--amber-ink);">Recommended · ${UI.esc(r.recommendation.action.replace(/_/g, " "))}</div>
            <strong>${UI.esc(r.recommendation.title)}</strong>
            <p class="card__sub">${UI.esc(r.recommendation.text)}</p>
          </div>
        </div>
        <div class="signals-5">
          ${SIGNALS.map(
            ([k, name, val, rule]) => `
            <div class="signal-card ${r.signals[k] ? "is-on" : ""}">
              <div class="signal-card__name">${UI.esc(name)}</div>
              <div class="signal-card__val">${UI.esc(val(r))}</div>
              <div class="signal-card__rule">${UI.esc(rule(r.thresholds))}</div>
            </div>`
          ).join("")}
        </div>
        <div class="grid-asymmetric" style="margin-top:14px;">
          <div class="table-wrap">
            <div class="card__head">
              <span class="card__title" style="font-size:0.92rem;">Per-Feature KS & PSI (click row to inspect)</span>
              ${r.evidently?.available && canRun ? `<a class="btn btn--ghost btn--sm" href="/demo/drift/evidently-report" target="_blank" rel="noopener">Evidently Report ↗</a>` : ""}
            </div>
            <table class="data">
              <thead><tr><th>Feature</th><th class="num">Ref Mean</th><th class="num">Win Mean</th><th class="num">KS p</th><th class="num">PSI</th><th>Verdict</th></tr></thead>
              <tbody>
                ${r.features
                  .map(
                    (f) => `<tr data-feat="${f.feature}" class="${f.feature === feat ? "is-pick" : ""}" style="cursor:pointer;">
                    <td>${UI.esc(f.label)}</td>
                    <td class="num">${UI.fmt(f.ref_mean, 2)}</td>
                    <td class="num">${UI.fmt(f.cur_mean, 2)}</td>
                    <td class="num">${pval(f.ks_p)}</td>
                    <td class="num">${UI.fmt(f.psi, 3)}</td>
                    <td><span class="badge ${f.drifted ? "badge--bad" : "badge--ok"}">${f.drifted ? f.psi_band : "stable"}</span></td>
                  </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
          <div>
            <h3 class="card__title" style="font-size:0.92rem; margin-bottom:8px;" id="drift-hist-lbl"></h3>
            <div class="chart" id="drift-hist-chart"></div>
            <div class="legend" style="margin-top:6px;">
              <span><i class="box" style="background:var(--ink)"></i>Reference</span>
              <span><i class="box" style="background:var(--amber)"></i>Monitoring Window</span>
            </div>
          </div>
        </div>
        <details style="margin-top:14px; border-top:1px solid var(--border); padding-top:10px;">
          <summary class="mono" style="cursor:pointer; font-size:0.76rem; color:var(--ink-soft);">Injected Ground Truth (hidden from detector)</summary>
          <p class="card__sub" style="margin-top:8px;"><strong>${UI.esc(inj.label)}</strong> (${Math.round(inj.severity * 100)}% of window): ${UI.esc(inj.simulates)} — ${UI.esc(inj.real_cause)}</p>
        </details>`;

      box.querySelectorAll("tr[data-feat]").forEach((tr) =>
        tr.addEventListener("click", () => {
          state.feature = tr.dataset.feat;
          renderReport();
        })
      );
      const chosen = r.features.find((f) => f.feature === feat);
      UI.$("drift-hist-lbl").textContent = `${chosen.label} (${chosen.unit})`;
      drawHist(UI.$("drift-hist-chart"), chosen);
    };

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Drift & Data Monitoring</p>
          <h1 class="page-header__title">Live Traffic Monitor & Drift Lab</h1>
          <p class="page-header__sub">Detect covariate shift, tariff changes, and sensor faults using KS tests, PSI, domain classifier AUC, and Evidently.</p>
        </div>
      </div>

      <section class="card" id="drift-live-card" style="margin-bottom:16px;"></section>

      <section class="card" style="margin-bottom:16px;">
        <div class="card__head">
          <div>
            <h2 class="card__title">Controlled Drift Lab</h2>
            <p class="card__sub">Evaluate how the detector classifies 7-day telemetry windows against the 14-day reference</p>
          </div>
          ${!canRun ? `<span class="badge badge--warn">Auditor role required to induce drift runs</span>` : ""}
        </div>
        <form class="controls-bar" id="drift-run-form">
          <div class="field" style="flex:1 1 360px;">
            <label>Drift Scenario</label>
            <div class="segmented" id="drift-mode-seg">
              ${catalogue.modes.map((m) => `<button type="button" data-mode="${m.id}" class="${m.id === state.mode ? "on" : ""}">${UI.esc(m.label)}</button>`).join("")}
            </div>
          </div>
          <div class="field">
            <label>Severity <span id="drift-sev-val">60%</span></label>
            <input id="drift-sev-in" type="range" min="0" max="1" step="0.05" value="0.6" ${canRun ? "" : "disabled"} />
          </div>
          <div class="field" style="min-width:90px;">
            <label>Seed</label>
            <input id="drift-seed-in" type="number" min="0" value="42" ${canRun ? "" : "disabled"} />
          </div>
          <button class="btn btn--primary" type="submit" id="drift-go-btn" ${canRun ? "" : "disabled"}>Run Drift Detection</button>
        </form>
        <div id="drift-lab-out"></div>
      </section>

      <section class="grid-2">
        <div class="card">
          <div class="card__head"><h2 class="card__title">Drift Lab Run History</h2></div>
          <div class="table-wrap" style="max-height:260px; overflow:auto;">
            <table class="data">
              <thead><tr><th>Mode</th><th class="num">Severity</th><th>Status</th><th class="num">AUC</th><th>Action</th></tr></thead>
              <tbody id="drift-hist-body">
                ${
                  runs.length
                    ? runs.slice(0, 15).map((r) => `<tr><td>${UI.esc(r.mode.replace(/_/g, " "))}</td><td class="num">${Math.round(r.severity * 100)}%</td><td><span class="badge">${UI.esc(r.status)}</span></td><td class="num">${UI.fmt(r.domain_auc, 2)}</td><td>${UI.esc(r.action.replace(/_/g, " "))}</td></tr>`).join("")
                    : `<tr><td colspan="5" style="text-align:center; color:var(--ink-mute);">No drift lab runs yet.</td></tr>`
                }
              </tbody>
            </table>
          </div>
        </div>
        <div class="card">
          <div class="card__head"><h2 class="card__title">Drift Alert Incidents</h2></div>
          <div class="table-wrap" style="max-height:260px; overflow:auto;">
            ${
              canRun
                ? `<table class="data">
                    <thead><tr><th>Time</th><th>Source</th><th>Severity</th><th>Action Taken</th></tr></thead>
                    <tbody>
                      ${
                        incidents.length
                          ? incidents.slice(-15).reverse().map((i) => `<tr><td class="mono">${UI.esc((i.timestamp_iso || "").slice(11, 19))}</td><td>${UI.esc(i.source || i.dataset_name || "–")}</td><td>${UI.esc(i.severity || "–")}</td><td>${UI.esc(i.action_taken || i.status || "–")}</td></tr>`).join("")
                          : `<tr><td colspan="4" style="text-align:center; color:var(--ink-mute);">No drift incidents logged.</td></tr>`
                      }
                    </tbody>
                  </table>`
                : `<div class="empty-box">Drift incident audit records require the Auditor or Approver role.</div>`
            }
          </div>
        </div>
      </section>
    `;

    renderLiveCard(live);
    renderReport();

    UI.$("drift-mode-seg")?.querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        state.mode = b.dataset.mode;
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
        state.report = await UI.post("/demo/drift/run", {
          mode: state.mode,
          severity: Number(UI.$("drift-sev-in").value),
          seed: Number(UI.$("drift-seed-in").value) || 0,
        });
        state.feature = null;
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

