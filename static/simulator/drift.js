/*
 * Drift lab chapter. Talks to /demo/drift/*. The verdict and evidence come from the detector;
 * the "what was injected" box is the ground truth, shown separately after detection.
 */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fmt = (v, d = 3) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
  const pval = (p) => (p < 0.0001 ? "< 0.0001" : Number(p).toFixed(4));
  const state = { mode: "none", catalogue: null, report: null, feature: null };

  async function api(path, opts) {
    const r = await fetch(path, { headers: { "Content-Type": "application/json" }, cache: "no-store", ...opts });
    const body = await r.json();
    if (!r.ok) throw new Error(body.detail || r.statusText);
    return body;
  }

  function renderModes() {
    $("drift-modes").innerHTML = state.catalogue.modes.map((m) =>
      `<button type="button" role="radio" aria-checked="${m.id === state.mode}" data-mode="${m.id}">${esc(m.label)}</button>`).join("");
    $("drift-modes").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      state.mode = b.dataset.mode;
      renderModes();
    }));
  }

  const SIGNALS = [
    ["evidently", "Evidently DataDriftPreset", (r) => (r.evidently && r.evidently.available ? `${Math.round(r.evidently.drift_share * 6)}/6 columns` : "not installed"), (t) => `dataset drift at ≥ ${t.evidently_dataset_share * 100}% of columns`],
    ["feature_drift", "Feature drift", (r) => `${Math.round(r.drift_share * 6)}/6 features`, (t) => `alarm at ≥ ${Math.round(t.drift_share_alarm * 6)} of 6`],
    ["domain_classifier", "Window vs reference", (r) => `AUC ${fmt(r.domain_auc, 2)}`, (t) => `warn ≥ ${t.auc_warning} · alarm ≥ ${t.auc_alarm}`],
    ["data_quality", "Data quality", (r) => { const bad = r.features.filter((f) => f.out_of_range >= r.thresholds.quality_alarm || f.stuck_increase >= r.thresholds.stuck_alarm); return bad.length ? bad.map((f) => f.label).join(", ") : "all in range"; }, (t) => `alarm at ≥ ${t.quality_alarm * 100}% impossible or stuck`],
    ["policy_impact", "Policy cost on these conditions", (r) => (r.policy ? `${r.policy.change >= 0 ? "+" : ""}${fmt(r.policy.change)} vs reference` : "no model loaded"), (t) => `alarm if worse by > ${t.policy_alarm}`],
  ];

  function renderReport() {
    const r = state.report;
    const inj = r.injected;
    const word = { stable: "Stable", warning: "Warning", drift: "Drift" }[r.status];
    const feat = state.feature || (r.features.find((f) => f.drifted) || r.features[0]).feature;
    state.feature = feat;
    $("drift-result").innerHTML = `
      <div class="verdict">
        <div>
          <p class="verdict__word">${word}</p>
          <p class="verdict__meta mono">${r.window_rows} hourly rows vs ${r.reference_rows}-row reference · seed ${inj.seed}</p>
        </div>
        <div class="action">
          <p class="action__label h3">Recommended action · ${esc(r.recommendation.action.replace(/_/g, " "))}</p>
          <strong>${esc(r.recommendation.title)}</strong>
          <p>${esc(r.recommendation.text)}</p>
        </div>
      </div>
      <div class="signals signals--5">${SIGNALS.map(([k, name, val, rule]) => `
        <div class="signal ${r.signals[k] ? "is-on" : ""}">
          <p class="signal__name">${name}</p>
          <p class="signal__val">${esc(val(r))}</p>
          <p class="signal__rule mono">${esc(rule(r.thresholds))}</p>
        </div>`).join("")}</div>
      <div class="split">
        <div>
          <div class="panel-head"><h3 class="h3">Per-feature evidence <span class="hash">click a row for its distribution</span></h3>
            ${r.evidently && r.evidently.available ? `<a class="btn btn--ghost btn--sm" href="/demo/drift/evidently-report" target="_blank" rel="noopener">Open Evidently report ↗</a>` : ""}</div>
          <table class="data">
            <thead><tr><th>Feature</th><th class="num">Reference mean</th><th class="num">Window mean</th><th class="num">KS p</th><th class="num">PSI</th><th>Verdict</th><th>Evidently</th></tr></thead>
            <tbody>${r.features.map((f) => `
              <tr data-feature="${f.feature}" class="${f.feature === feat ? "is-pick" : ""}">
                <td>${esc(f.label)} <span class="hash">${esc(f.unit)}</span></td>
                <td class="num">${fmt(f.ref_mean, 2)}</td><td class="num">${fmt(f.cur_mean, 2)}</td>
                <td class="num">${pval(f.ks_p)}</td><td class="num">${fmt(f.psi, 3)}</td>
                <td>${f.drifted ? `<strong>drifted</strong> · ${f.psi_band}` : f.psi_band === "none" ? "stable" : `${f.psi_band}, not significant`}</td>
                <td>${f.evidently ? `${f.evidently.drifted ? "<strong>drift</strong>" : "no drift"} <span class="hash">${esc(f.evidently.method)} ${pval(f.evidently.score)}</span>` : "–"}</td>
              </tr>`).join("")}</tbody>
          </table>
        </div>
        <aside>
          <h3 class="h3" id="drift-hist-title"></h3>
          <div class="chart" id="drift-hist"></div>
          <div class="legend"><span class="is-solid">reference</span><span>drifted window</span></div>
        </aside>
      </div>
      <details class="more" open>
        <summary>What was injected (ground truth, hidden from the detector)</summary>
        <div class="injected">
          <p><strong>${esc(inj.label)}</strong> on ${Math.round(inj.severity * 100)}% of the window. ${esc(inj.simulates)}</p>
          ${inj.changes.length ? `<ul>${inj.changes.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>` : ""}
          <p><b>Real-world cause:</b> ${esc(inj.real_cause)}</p>
          <p><b>What detection should see:</b> ${esc(inj.expected)}</p>
        </div>
      </details>`;
    $("drift-result").querySelectorAll("tr[data-feature]").forEach((tr) => tr.addEventListener("click", () => {
      state.feature = tr.dataset.feature;
      renderReport();
    }));
    drawHistogram(r.features.find((f) => f.feature === feat));
  }

  function drawHistogram(f) {
    $("drift-hist-title").textContent = `${f.label} (${f.unit})`;
    const box = $("drift-hist");
    const NS = "http://www.w3.org/2000/svg";
    const W = Math.max(280, box.clientWidth), H = box.clientHeight || 240;
    const m = { l: 34, r: 8, t: 10, b: 28 };
    const h = f.histogram, n = h.reference.length;
    const max = Math.max(...h.reference, ...h.window, 0.01);
    const pw = W - m.l - m.r, ph = H - m.t - m.b, bw = pw / n;
    const y = (v) => m.t + ph - (v / max) * ph;
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const add = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v)); if (text !== undefined) e.textContent = text; svg.appendChild(e); };
    add("line", { x1: m.l, x2: W - m.r, y1: m.t + ph, y2: m.t + ph, stroke: "var(--ink)" });
    for (let i = 0; i < n; i++) {
      const x = m.l + i * bw;
      add("rect", { x: x + bw * 0.12, y: y(h.reference[i]), width: bw * 0.38, height: m.t + ph - y(h.reference[i]), fill: "var(--ink)" });
      add("rect", { x: x + bw * 0.5, y: y(h.window[i]), width: bw * 0.38, height: m.t + ph - y(h.window[i]), fill: "var(--amber)", stroke: "var(--amber-ink)" });
      if (i % 3 === 0) add("text", { x, y: H - 10 }, Number(h.edges[i]).toFixed(Math.abs(h.edges[i]) < 2 ? 2 : 0));
    }
    add("text", { x: m.l - 6, y: m.t + 8, "text-anchor": "end" }, `${Math.round(max * 100)}%`);
    box.replaceChildren(svg);
  }

  async function renderSummary() {
    try {
      const { runs } = await api("/demo/drift/history?limit=200");
      const byMode = {};
      runs.forEach((r) => { if (!byMode[r.mode]) byMode[r.mode] = r; });
      const rows = state.catalogue.modes.map((m) => byMode[m.id] ? { ...byMode[m.id], label: m.label } : { label: m.label });
      $("drift-summary").innerHTML = `<table class="data">
        <thead><tr><th>Injected</th><th class="num">Severity</th><th>Verdict</th><th>Drifted features</th><th class="num">AUC</th><th class="num">Policy cost change</th><th>Action</th><th>When</th></tr></thead>
        <tbody>${rows.map((r) => r.status ? `<tr>
          <td>${esc(r.label)}</td><td class="num">${Math.round(r.severity * 100)}%</td><td><strong>${esc(r.status)}</strong></td>
          <td>${r.drifted.length ? esc(r.drifted.join(", ").replace(/_/g, " ")) : "none"}</td>
          <td class="num">${fmt(r.domain_auc, 2)}</td><td class="num">${r.policy_change === null || r.policy_change === undefined ? "–" : (r.policy_change >= 0 ? "+" : "") + fmt(r.policy_change)}</td>
          <td>${esc(r.action.replace(/_/g, " "))}</td><td class="hash">${new Date(r.timestamp * 1000).toLocaleTimeString()}</td></tr>`
          : `<tr><td>${esc(r.label)}</td><td colspan="7" class="hash">not run yet</td></tr>`).join("")}</tbody></table>`;
      const last = runs[0];
      if (last) $("led-drift").innerHTML = `${esc(last.status.toUpperCase())}<small>${esc(last.mode.replace(/_/g, " "))} · ${Math.round(last.severity * 100)}%</small>`;
    } catch (e) {
      $("drift-summary").innerHTML = `<p class="empty">Could not load history: ${esc(e.message)}</p>`;
    }
  }

  async function run(ev) {
    ev.preventDefault();
    const btn = $("drift-run");
    btn.disabled = true;
    btn.textContent = "Running…";
    try {
      state.report = await api("/demo/drift/run", {
        method: "POST",
        body: JSON.stringify({ mode: state.mode, severity: Number($("severity").value), seed: Number($("drift-seed").value) || 0 }),
      });
      state.feature = null;
      renderReport();
      renderSummary();
    } catch (e) {
      $("drift-result").innerHTML = `<p class="empty">Drift run failed: ${esc(e.message)}</p>`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Induce and detect";
    }
  }

  $("severity").addEventListener("input", () => ($("sev-out").textContent = `${Math.round($("severity").value * 100)}%`));
  $("drift-form").addEventListener("submit", run);

  (async () => {
    try {
      state.catalogue = await api("/demo/drift/catalogue");
      renderModes();
      const latest = await api("/demo/drift/latest");
      if (latest && latest.status) { state.report = latest; state.mode = latest.injected.mode; renderModes(); renderReport(); }
      renderSummary();
    } catch (e) {
      $("drift-result").innerHTML = `<p class="empty">Drift lab unavailable: ${esc(e.message)}</p>`;
    }
  })();
})();
