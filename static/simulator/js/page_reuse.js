/*
 * Page: Model Visibility & Reusability
 * A dedicated model-intelligence workspace. Four sections:
 *   1. Model Landscape        -> /intel/landscape, /intel/model/{id}
 *   2. Model Utilization      -> /intel/utilization
 *   3. Asset Compatibility    -> /intel/assets, /intel/compatibility (live checker)
 *   4. Transfer Learning Studio -> /intel/transfer/evidence, /register, /transfers
 * Every number comes from the backend's real artifacts; nothing is fabricated here.
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;
  const { esc, fmt, api, post, toast } = UI;

  const VERDICT = {
    direct_transfer: { label: "Direct compatibility", cls: "badge--ok", color: "var(--good)" },
    adapter_based_transfer: { label: "Compatible after preprocessing", cls: "badge--amber", color: "var(--amber-ink)" },
    few_shot_adaptation: { label: "Needs fine-tuning", cls: "badge--warn", color: "var(--warn)" },
    rejected: { label: "Incompatible", cls: "badge--bad", color: "var(--bad)" },
  };
  const DIM_LABEL = {
    observation: "Observation space",
    action_space: "Action space",
    dynamics: "Asset dynamics",
    constraints: "Constraints",
    timescale: "Response timescale",
  };
  const TIER = {
    active: { label: "Active", cls: "badge--ok" },
    standby: { label: "Standby", cls: "badge--amber" },
    low: { label: "Low use", cls: "badge--warn" },
    dormant: { label: "Dormant", cls: "badge--bad" },
  };

  const pctSign = (v) => (v === null || v === undefined ? "–" : `${v >= 0 ? "+" : ""}${v}%`);
  const ratioCls = (r) => (r === null || r === undefined ? "" : r < 1 ? "badge--ok" : r > 1.001 ? "badge--bad" : "badge--amber");

  // ── Compatibility gauge (semicircle) ─────────────────────────────────────────
  function drawGauge(container, score, verdict) {
    if (!container) return;
    const W = 220, H = 136, cx = 110, cy = 118, R = 88;
    const svg = UI.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "compatibility score" });
    const pt = (v, r) => { const a = Math.PI * (1 - v); return [cx + r * Math.cos(a), cy - r * Math.sin(a)]; };
    const arc = (a, b, opacity) => {
      const [x0, y0] = pt(a, R), [x1, y1] = pt(b, R);
      UI.svgEl("path", { d: `M${x0},${y0} A${R},${R} 0 0 1 ${x1},${y1}`, stroke: "var(--ink)", "stroke-width": 10, fill: "none", opacity }, svg);
    };
    arc(0, 0.345, 0.12); arc(0.355, 0.595, 0.3); arc(0.605, 0.795, 0.55); arc(0.805, 1.0, 0.92);
    const s = Math.max(0, Math.min(1, score));
    const [nx, ny] = pt(s, R - 20);
    UI.svgEl("line", { x1: cx, y1: cy, x2: nx, y2: ny, stroke: "var(--ink)", "stroke-width": 3, "stroke-linecap": "round" }, svg);
    UI.svgEl("circle", { cx, cy, r: 5, fill: "var(--ink)" }, svg);
    const v = VERDICT[verdict] || { label: verdict, color: "var(--ink)" };
    UI.svgEl("text", { x: cx, y: cy - 28, "text-anchor": "middle", "font-size": 26, "font-weight": 700, fill: "var(--ink)" }, svg).textContent = fmt(score, 2);
    UI.svgEl("text", { x: cx, y: H - 2, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: v.color }, svg).textContent = v.label;
    container.replaceChildren(svg);
  }

  function dimBars(scores) {
    return Object.entries(scores).map(([k, v]) => {
      const pctv = Math.round(v * 100);
      const color = v >= 0.8 ? "var(--good)" : v >= 0.5 ? "var(--amber-ink)" : "var(--bad)";
      return `<div style="margin-bottom:10px;">
        <div style="display:flex; justify-content:space-between; font-size:0.78rem; margin-bottom:3px;">
          <span>${esc(DIM_LABEL[k] || k)}</span><span style="font-family:var(--mono); color:${color};">${fmt(v, 2)}</span>
        </div>
        <div style="height:6px; background:var(--surface-alt); border-radius:3px; overflow:hidden;">
          <div style="height:100%; width:${pctv}%; background:${color}; transition:width .5s;"></div>
        </div></div>`;
    }).join("");
  }

  // Scatter: performance (x = cost savings %) vs utilization (y = value score)
  function drawScatter(container, models) {
    if (!container) return;
    const W = Math.max(320, container.clientWidth || 460), H = 240;
    const m = { l: 44, r: 16, t: 16, b: 40 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const svg = UI.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "performance vs utilization" });
    const xs = models.map((d) => d.cost_savings_pct || 0);
    const xmax = Math.max(20, Math.ceil(Math.max(...xs, 1) / 5) * 5);
    const x = (v) => m.l + (v / xmax) * pw;
    const y = (v) => m.t + ph - v * ph;
    for (let k = 0; k <= 4; k++) {
      const gy = m.t + (ph * k) / 4;
      UI.svgEl("line", { x1: m.l, x2: m.l + pw, y1: gy, y2: gy, stroke: "var(--border)", "stroke-width": 1 }, svg);
      UI.svgEl("text", { x: m.l - 7, y: gy + 4, "text-anchor": "end", "font-size": 10, fill: "var(--ink-mute)" }, svg).textContent = (1 - k / 4).toFixed(2);
    }
    UI.svgEl("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle", "font-size": 10, fill: "var(--ink-mute)" }, svg).textContent = "Cost savings vs baseline (%)";
    UI.svgEl("text", { x: 6, y: 10, "font-size": 10, fill: "var(--ink-mute)" }, svg).textContent = "value score";
    models.forEach((d) => {
      const cx = x(d.cost_savings_pct || 0), cy = y(d.value_score);
      const col = d.is_production ? "var(--amber)" : "var(--c-rl, var(--ink))";
      UI.svgEl("circle", { cx, cy, r: d.is_production ? 7 : 5, fill: col, opacity: 0.85 }, svg);
    });
    container.replaceChildren(svg);
  }

  // ── Section 1: Model Landscape ───────────────────────────────────────────────
  function renderLandscape(root, data) {
    const prod = data.production || {};
    const best = data.ranking[0];
    const families = new Set();
    data.models.forEach((m) => (m.training_assets || []).forEach((f) => families.add(f)));
    const kpis = `
      <section class="kpi-grid kpi-grid--6" style="margin-bottom:16px;">
        <div class="kpi-card is-highlight"><div class="kpi-card__label">Models owned</div><div class="kpi-card__value">${data.models.length}</div><div class="kpi-card__meta">${data.ranking.length} gate-passing</div></div>
        <div class="kpi-card"><div class="kpi-card__label">Production</div><div class="kpi-card__value" style="font-size:1rem;">${esc(prod.model_id || "none")}</div><div class="kpi-card__meta">${esc(prod.algorithm || "SAC")}</div></div>
        <div class="kpi-card"><div class="kpi-card__label">Best cost ratio</div><div class="kpi-card__value">${best ? fmt(best.cost_total, 3) : "–"}</div><div class="kpi-card__meta">lower is better (NoControl=1.0)</div></div>
        <div class="kpi-card"><div class="kpi-card__label">Asset families</div><div class="kpi-card__value">${families.size}</div><div class="kpi-card__meta">${[...families].join(", ")}</div></div>
        <div class="kpi-card"><div class="kpi-card__label">Registry history</div><div class="kpi-card__value">${data.registry.history_entries}</div><div class="kpi-card__meta">${data.registry.staged_candidates} staged</div></div>
        <div class="kpi-card"><div class="kpi-card__label">Serving traffic</div><div class="kpi-card__value">${data.serving_traffic_logged}</div><div class="kpi-card__meta">evaluator inferences logged</div></div>
      </section>`;

    const ranking = data.ranking.map((r) => `
      <tr>
        <td class="num">#${r.rank}</td>
        <td>${esc(r.model_id)} ${r.is_production ? '<span class="badge badge--amber">PROD</span>' : ""}</td>
        <td class="num">${fmt(r.cost_total, 4)}</td>
        <td class="num">${fmt(r.daily_peak_average, 4)}</td>
      </tr>`).join("");

    const rows = data.models.map((m) => {
      const k = m.kpis || {};
      return `<tr class="intel-model-row" data-model="${esc(m.model_id)}" style="cursor:pointer;">
        <td>${esc(m.model_id)}</td>
        <td>${esc(m.version)}</td>
        <td>${esc(m.algorithm)}</td>
        <td class="num">${fmt(k.cost_total, 3)}</td>
        <td class="num">${m.asset_coverage}</td>
        <td><span class="badge ${m.deployment_status === "Production" ? "badge--amber" : m.gate_decision === "PASS" ? "badge--ok" : "badge--warn"}">${esc(m.deployment_status)}</span></td>
        <td>${esc(m.last_evaluation || "–")}</td>
      </tr>`;
    }).join("");

    root.innerHTML = `
      ${kpis}
      <div class="grid-2" style="align-items:start;">
        <div class="card">
          <div class="card__head"><div><div class="card__title">All models</div><div class="card__sub">Select a model to inspect its profile. Status, performance and last-evaluation are read from evaluation files and the registry.</div></div></div>
          <div class="table-wrap"><table class="data">
            <thead><tr><th>Model</th><th>Version</th><th>Algorithm</th><th class="num">Cost</th><th class="num">Assets</th><th>Status</th><th>Last eval</th></tr></thead>
            <tbody>${rows}</tbody>
          </table></div>
        </div>
        <div class="card">
          <div class="card__head"><div><div class="card__title">Performance ranking</div><div class="card__sub">By economic cost ratio (measured, gate-passing only).</div></div></div>
          <div class="table-wrap"><table class="score">
            <thead><tr><th class="num">Rank</th><th>Model</th><th class="num">Cost</th><th class="num">Peak</th></tr></thead>
            <tbody>${ranking}</tbody>
          </table></div>
        </div>
      </div>
      <div class="card" id="intel-profile" style="margin-top:16px;">
        <div class="card__head"><div><div class="card__title">Model profile</div><div class="card__sub">Select a model above to inspect its detailed per-asset performance.</div></div></div>
        <div class="empty-box">No model selected.</div>
      </div>`;

    root.querySelectorAll(".intel-model-row").forEach((tr) => {
      tr.addEventListener("click", () => loadProfile(root, tr.dataset.model));
    });
  }

  async function loadProfile(root, modelId) {
    const panel = root.querySelector("#intel-profile");
    if (!panel) return;
    panel.querySelector(".empty-box, .intel-profile-body")?.replaceWith(Object.assign(document.createElement("div"), { className: "empty-box", textContent: "Loading profile…" }));
    try {
      const p = await api(`/intel/model/${encodeURIComponent(modelId)}`);
      const sac = p.sac || {};
      const perAsset = Object.entries(p.per_asset || {}).map(([fam, v]) => `
        <tr><td>${esc(fam)}</td>
          <td class="num"><span class="badge ${ratioCls(v.cost_ratio)}">${fmt(v.cost_ratio, 3)}</span></td>
          <td class="num"><span class="badge ${ratioCls(v.peak_ratio)}">${fmt(v.peak_ratio, 3)}</span></td>
          <td class="num">${fmt(v.cost_policy, 1)}</td><td class="num">${fmt(v.cost_reference, 1)}</td></tr>`).join("");
      const body = document.createElement("div");
      body.className = "intel-profile-body";
      body.innerHTML = `
        <div class="grid-3" style="margin-bottom:12px;">
          <div class="kpi-card"><div class="kpi-card__label">Cost ratio</div><div class="kpi-card__value">${fmt(p.kpis.cost_total, 3)}</div><div class="kpi-card__meta">peak ${fmt(p.kpis.daily_peak_average, 3)}</div></div>
          <div class="kpi-card"><div class="kpi-card__label">Safety</div><div class="kpi-card__value" style="font-size:1rem;">${(p.violations || []).length === 0 ? "0 violations" : (p.violations.length + " violations")}</div><div class="kpi-card__meta">gate ${esc(p.gate_decision || "–")}</div></div>
          <div class="kpi-card"><div class="kpi-card__label">Training</div><div class="kpi-card__value" style="font-size:1rem;">${p.steps ? p.steps.toLocaleString() : "–"} steps</div><div class="kpi-card__meta">buffer ${sac.buffer_size || "–"} · batch ${sac.batch_size || "–"} · seed ${p.seed}</div></div>
        </div>
        <div class="card__sub" style="margin-bottom:6px;">Architecture: ${esc(p.architecture)} · ${esc(p.action_space)} · obs ${p.observation_dim}-dim · env ${esc(p.training_env)}</div>
        <div class="table-wrap"><table class="data">
          <thead><tr><th>Asset family</th><th class="num">Cost ratio</th><th class="num">Peak ratio</th><th class="num">Cost (policy)</th><th class="num">Cost (ref)</th></tr></thead>
          <tbody>${perAsset || '<tr><td colspan="5">No per-asset evaluation recorded.</td></tr>'}</tbody>
        </table></div>
        <div class="card__sub" style="margin-top:8px;">Deployment: <strong>${esc(p.deployment_status)}</strong> · Weights on disk: ${p.weights_present ? "yes" : "no (DVC/W&B-managed)"} · Inference requests logged: ${p.inference_requests}</div>`;
      panel.querySelector(".empty-box, .intel-profile-body")?.replaceWith(body);
      panel.querySelector(".card__sub").textContent = `${modelId} — per-asset performance from its evaluation file.`;
    } catch (e) {
      toast(`Could not load profile: ${e.message}`);
    }
  }

  // ── Section 2: Model Utilization ─────────────────────────────────────────────
  function renderUtilization(root, data) {
    const topCards = data.most_valuable.map((m, i) => `
      <div class="kpi-card ${i === 0 ? "is-highlight" : ""}">
        <div class="kpi-card__label">#${i + 1} ${esc(m.model_id)}</div>
        <div class="kpi-card__value">${fmt(m.value_score, 2)}</div>
        <div class="kpi-card__meta">${pctSign(m.cost_savings_pct)} savings · ${m.asset_coverage} assets · <span class="badge ${(TIER[m.tier] || {}).cls || ""}">${(TIER[m.tier] || {}).label || m.tier}</span></div>
      </div>`).join("");

    const rows = data.models.map((m) => `
      <tr>
        <td>${esc(m.model_id)}${m.is_production ? ' <span class="badge badge--amber">PROD</span>' : ""}</td>
        <td class="num">${fmt(m.value_score, 3)}</td>
        <td><span class="badge ${(TIER[m.tier] || {}).cls || ""}">${(TIER[m.tier] || {}).label || m.tier}</span></td>
        <td class="num">${fmt(m.cost_total, 3)}</td>
        <td class="num">${pctSign(m.cost_savings_pct)}</td>
        <td class="num">${m.asset_coverage}</td>
        <td class="num">${m.inference_requests}</td>
      </tr>`).join("");

    const lowRows = data.low_or_no_utilization.length
      ? data.low_or_no_utilization.map((m) => `<li>${esc(m.model_id)} — <span class="badge ${(TIER[m.tier] || {}).cls || ""}">${(TIER[m.tier] || {}).label || m.tier}</span> (value ${fmt(m.value_score, 2)})</li>`).join("")
      : "<li>No under-utilized models — every gate-passing model carries value.</li>";

    const timeline = data.usage_over_time.slice(-10).reverse().map((t) => `
      <tr><td>${esc(t.promoted_at_iso || "–")}</td><td>${esc(t.model_id || "–")}</td><td>${esc(t.reason || "–")}</td></tr>`).join("");

    root.innerHTML = `
      <div class="card" style="margin-bottom:16px;">
        <div class="card__head"><div><div class="card__title">Most value delivered</div><div class="card__sub">Value = measured cost savings × breadth of use × deployment. Model-level usefulness, not server metrics.</div></div></div>
        <section class="kpi-grid kpi-grid--6">${topCards}</section>
      </div>
      <div class="grid-2" style="align-items:start;">
        <div class="card">
          <div class="card__head"><div><div class="card__title">Model value & usage</div></div></div>
          <div class="table-wrap"><table class="data">
            <thead><tr><th>Model</th><th class="num">Value</th><th>Tier</th><th class="num">Cost</th><th class="num">Savings</th><th class="num">Assets</th><th class="num">Inferences</th></tr></thead>
            <tbody>${rows}</tbody>
          </table></div>
        </div>
        <div class="card">
          <div class="card__head"><div><div class="card__title">Performance vs utilization</div><div class="card__sub">Each point is a model (gold = production).</div></div></div>
          <div id="intel-scatter" style="height:240px;"></div>
        </div>
      </div>
      <div class="grid-2" style="align-items:start; margin-top:16px;">
        <div class="card">
          <div class="card__head"><div><div class="card__title">Low / no utilization</div></div></div>
          <ul style="margin:0; padding-left:18px; font-size:0.85rem; line-height:1.8;">${lowRows}</ul>
        </div>
        <div class="card">
          <div class="card__head"><div><div class="card__title">Usage over time</div><div class="card__sub">Registry promotion events (most recent first). Live /predict traffic: ${data.live_traffic.evaluator_inferences_logged} logged.</div></div></div>
          <div class="table-wrap" style="max-height:260px; overflow:auto;"><table class="data">
            <thead><tr><th>When</th><th>Model</th><th>Reason</th></tr></thead><tbody>${timeline}</tbody>
          </table></div>
        </div>
      </div>`;
    drawScatter(root.querySelector("#intel-scatter"), data.models);
  }

  // ── Section 3: Asset Compatibility Explorer ──────────────────────────────────
  function renderExplorer(root, assetData) {
    const cards = assetData.assets.map((a) => `
      <button type="button" class="intel-asset-card" data-path="${esc(a.descriptor_path)}" data-family="${esc(a.family)}"
        style="text-align:left; border:1px solid var(--border); border-radius:8px; padding:10px 12px; background:var(--surface); cursor:pointer; display:block; width:100%;">
        <div style="font-weight:600; font-size:0.88rem;">${esc(a.label)}</div>
        <div style="font-size:0.74rem; color:var(--ink-mute); margin-top:2px;">${esc(a.category)} · ${esc(a.family)}</div>
        <div style="font-size:0.72rem; color:var(--ink-soft); margin-top:4px;">${a.in_training_set ? '<span class="badge badge--ok">in training set</span>' : '<span class="badge badge--amber">unseen</span>'}${a.exact ? "" : ' <span class="badge badge--warn">proxy</span>'}</div>
      </button>`).join("");

    const modelOpts = assetData.models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");

    root.innerHTML = `
      <div class="controls-bar" style="margin-bottom:12px;">
        <div class="field"><label for="intel-model-sel">Reuse model</label><select id="intel-model-sel">${modelOpts}</select></div>
        <div class="field" style="flex:1;"><label>Selected target</label><div id="intel-sel-label" style="font-family:var(--mono); font-size:0.85rem; padding-top:8px;">— pick an asset card —</div></div>
      </div>
      <div class="transfer-grid">
        <div class="card" style="padding:12px;">
          <div class="card__title" style="margin-bottom:8px;">Target assets</div>
          <div style="display:flex; flex-direction:column; gap:8px;">${cards}</div>
        </div>
        <div class="card" id="intel-report">
          <div class="card__head"><div><div class="card__title">Compatibility report</div><div class="card__sub">Select a target asset to run the live 5-dimension compatibility check.</div></div></div>
          <div class="empty-box">No asset selected.</div>
        </div>
      </div>`;

    root.querySelectorAll(".intel-asset-card").forEach((btn) => {
      btn.addEventListener("click", async () => {
        root.querySelectorAll(".intel-asset-card").forEach((b) => (b.style.outline = "none"));
        btn.style.outline = "2px solid var(--amber)";
        root.querySelector("#intel-sel-label").textContent = btn.querySelector("div").textContent;
        await runCompatibility(root, btn.dataset.path);
      });
    });
  }

  async function runCompatibility(root, descriptorPath) {
    const panel = root.querySelector("#intel-report");
    const modelId = root.querySelector("#intel-model-sel").value;
    panel.querySelector(".empty-box, .intel-report-body")?.replaceWith(Object.assign(document.createElement("div"), { className: "empty-box", textContent: "Running live compatibility checker…" }));
    try {
      const rep = await post("/intel/compatibility", { descriptor_path: descriptorPath, model_id: modelId });
      const v = VERDICT[rep.verdict] || { label: rep.verdict, cls: "" };
      const mods = (rep.required_modifications || []).concat(rep.warnings || []);
      const modsHtml = mods.length ? mods.map((w) => `<li>${esc(w)}</li>`).join("") : "<li>None — no modifications required.</li>";
      const ds = (rep.suitable_datasets || []).map((d) => `
        <tr><td>${esc(d.scenario)}</td><td>${esc(d.dataset)}</td>
          <td><span class="badge ${d.fit === "direct" ? "badge--ok" : "badge--amber"}">${esc(d.fit)}</span></td>
          <td style="font-size:0.78rem;">${esc(d.why)}</td></tr>`).join("");
      const st = rep.transfer_strategy || {};
      const body = document.createElement("div");
      body.className = "intel-report-body";
      body.innerHTML = `
        <div class="grid-2" style="align-items:center;">
          <div style="text-align:center;"><div id="intel-gauge"></div>
            <div style="margin-top:6px;"><span class="badge ${v.cls}">${esc(rep.verdict_label || v.label)}</span></div>
            <div class="card__sub" style="margin-top:6px;">Nearest trained asset: <strong>${esc(rep.nearest_train_asset)}</strong><br/>Predicted transfer gap: ${fmt(rep.predicted_transfer_gap, 3)} · confidence ${fmt(rep.confidence_score, 2)}</div>
          </div>
          <div>${dimBars(rep.dimension_scores)}</div>
        </div>
        <div class="grid-2" style="margin-top:14px; align-items:start;">
          <div><div class="card__title" style="font-size:0.9rem; margin-bottom:6px;">Required modifications</div>
            <ul style="margin:0; padding-left:18px; font-size:0.83rem; line-height:1.7;">${modsHtml}</ul></div>
          <div><div class="card__title" style="font-size:0.9rem; margin-bottom:6px;">Transfer strategy — ${esc(st.name || "")}</div>
            <p class="card__sub" style="margin:0 0 6px;">${esc(st.summary || "")}</p>
            <div style="font-size:0.78rem; font-family:var(--mono); color:var(--ink-soft);">reuse actor: ${st.reuse_actor} · reuse critic: ${st.reuse_critic} · frozen: ${esc(st.frozen_layers || "")} · trainable: ${esc(st.trainable || "")} · ≤${st.max_env_steps} steps</div></div>
        </div>
        <div style="margin-top:14px;"><div class="card__title" style="font-size:0.9rem; margin-bottom:6px;">Suitable datasets for this asset</div>
          <div class="table-wrap"><table class="data">
            <thead><tr><th>Scenario</th><th>Dataset</th><th>Fit</th><th>Why</th></tr></thead><tbody>${ds || '<tr><td colspan="4">No matching dataset.</td></tr>'}</tbody>
          </table></div></div>
        <div class="card__sub" style="margin-top:8px;">Live assessment from the real CompatibilityChecker (${esc(rep.provenance)}). Overall ${fmt(rep.overall_score, 3)}.</div>`;
      panel.querySelector(".empty-box, .intel-report-body")?.replaceWith(body);
      drawGauge(body.querySelector("#intel-gauge"), rep.overall_score, rep.verdict);
      // hand off to the Transfer Studio
      STATE.selected = { descriptor_path: descriptorPath, model_id: modelId, report: rep };
    } catch (e) {
      toast(`Compatibility check failed: ${e.message}`);
    }
  }

  // ── Section 4: Transfer Learning Studio ──────────────────────────────────────
  function renderStudio(root, assetData) {
    const assetOpts = assetData.assets.map((a) => `<option value="${esc(a.descriptor_path)}">${esc(a.label)} (${esc(a.family)})</option>`).join("");
    const modelOpts = assetData.models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
    const sel = STATE.selected || {};
    root.innerHTML = `
      <div class="stepper" aria-label="Transfer workflow">
        <div class="step-pill is-active"><span class="step-pill__num">1</span><div><div class="step-pill__title">Source & target</div><div class="step-pill__desc">Model, asset, dataset</div></div></div>
        <div class="step-pill"><span class="step-pill__num">2</span><div><div class="step-pill__title">Review compatibility</div><div class="step-pill__desc">Verdict & strategy</div></div></div>
        <div class="step-pill"><span class="step-pill__num">3</span><div><div class="step-pill__title">Execute transfer</div><div class="step-pill__desc">Recorded empirical run</div></div></div>
        <div class="step-pill"><span class="step-pill__num">4</span><div><div class="step-pill__title">Compare & save</div><div class="step-pill__desc">Before vs after</div></div></div>
      </div>
      <div class="controls-bar" style="margin:12px 0;">
        <div class="field"><label for="st-model">Source model</label><select id="st-model">${modelOpts}</select></div>
        <div class="field" style="flex:1;"><label for="st-asset">Target asset</label><select id="st-asset">${assetOpts}</select></div>
        <div class="field"><label>&nbsp;</label><button class="btn btn--primary" id="st-run" type="button">Execute transfer</button></div>
      </div>
      <div id="st-result"><div class="empty-box">Choose a source model and target asset, then execute. Results come from recorded empirical runs (E2 zero-shot / E3 few-shot); a fresh fine-tune runs only when the training stack is present.</div></div>
      <div class="card" style="margin-top:16px;">
        <div class="card__head"><div><div class="card__title">Saved transferred models</div><div class="card__sub">Lineage records referencing source model + target dataset.</div></div></div>
        <div id="st-transfers"><div class="empty-box">None yet.</div></div>
      </div>`;
    if (sel.descriptor_path) root.querySelector("#st-asset").value = sel.descriptor_path;
    if (sel.model_id) root.querySelector("#st-model").value = sel.model_id;
    root.querySelector("#st-run").addEventListener("click", () => runTransfer(root));
    loadTransfers(root);
  }

  async function runTransfer(root) {
    const descriptorPath = root.querySelector("#st-asset").value;
    const modelId = root.querySelector("#st-model").value;
    const panel = root.querySelector("#st-result");
    panel.innerHTML = '<div class="empty-box">Assembling transfer evidence…</div>';
    try {
      const ev = await post("/intel/transfer/evidence", { descriptor_path: descriptorPath });
      const cmp = ev.comparison;
      const live = ev.live_training || {};
      const curve = ev.few_shot_curve || [];

      const compRows = cmp ? `
        <tr><td>Cost ratio (vs baseline)</td>
          <td class="num"><span class="badge ${ratioCls(cmp.original_zero_shot.cost_ratio)}">${fmt(cmp.original_zero_shot.cost_ratio, 3)}</span></td>
          <td class="num"><span class="badge ${ratioCls(cmp.fine_tuned.cost_ratio)}">${fmt(cmp.fine_tuned.cost_ratio, 3)}</span></td></tr>
        <tr><td>Transfer gap</td><td class="num">${fmt(cmp.original_zero_shot.transfer_gap, 3)}</td><td class="num">${fmt(cmp.fine_tuned.gap_closure_ratio, 3)} closed</td></tr>
        <tr><td>Unserved energy (kWh)</td><td class="num">${fmt(cmp.original_zero_shot.unserved_energy_kwh, 1)}</td><td class="num">—</td></tr>
        <tr><td>Training steps required</td><td class="num">0 (zero-shot)</td><td class="num">${cmp.fine_tuned.step_budget}</td></tr>
        <tr><td>Verdict</td><td><span class="badge ${(VERDICT[cmp.original_zero_shot.verdict] || {}).cls || ""}">${esc(cmp.original_zero_shot.verdict || "–")}</span></td><td>${cmp.fine_tuned.h2_satisfied ? '<span class="badge badge--ok">H2 met</span>' : "–"}</td></tr>`
        : '<tr><td colspan="3">No recorded transfer run for this asset family.</td></tr>';

      const improve = cmp ? cmp.improvement : {};
      panel.innerHTML = `
        <div class="grid-2" style="align-items:start;">
          <div class="card">
            <div class="card__head"><div><div class="card__title">Original vs transferred (recorded)</div><div class="card__sub">Zero-shot → few-shot. Source: ${esc((ev.sources || []).join(", "))}</div></div></div>
            <div class="table-wrap"><table class="data">
              <thead><tr><th>Evaluation</th><th class="num">Original (zero-shot)</th><th class="num">Fine-tuned</th></tr></thead>
              <tbody>${compRows}</tbody>
            </table></div>
            <div class="card__sub" style="margin-top:8px;">Gap closed: <strong>${improve && improve.gap_closed_pct != null ? improve.gap_closed_pct + "%" : "–"}</strong> · additional training needed: <strong>${improve && improve.additional_training_required ? "yes" : "no"}</strong> · final suitability: <span class="badge ${(VERDICT[ev.final_suitability] || {}).cls || ""}">${esc(ev.final_suitability || "–")}</span></div>
          </div>
          <div class="card">
            <div class="card__head"><div><div class="card__title">Few-shot adaptation curve</div><div class="card__sub">Gap closure vs environment-step budget (recorded E3).</div></div></div>
            <div id="st-curve" style="height:220px;"></div>
            <div id="st-curve-legend" class="legend" style="margin-top:6px;"></div>
          </div>
        </div>
        <div class="card" style="margin-top:14px;">
          <div class="card__head"><div><div class="card__title">Execution mode</div></div>
            <span class="badge ${live.available ? "badge--ok" : "badge--amber"}">${live.available ? "live fine-tune ready" : "recorded empirical runs"}</span></div>
          <p class="card__sub" style="margin:0;">${esc(live.reason || "")} (weights present: ${live.production_weights_present ? "yes" : "no"} · sb3: ${live.stable_baselines3_installed ? "yes" : "no"} · citylearn: ${live.citylearn_installed ? "yes" : "no"})</p>
          <div style="margin-top:10px;"><button class="btn btn--primary" id="st-save" type="button">Save as new version</button></div>
        </div>`;

      if (curve.length) {
        UI.drawChart(root.querySelector("#st-curve"), {
          hours: curve.map((c) => c.step_budget),
          series: [
            { values: curve.map((c) => c.gap_closure_ratio), color: "var(--c-rl, #2563eb)", type: "line", dots: true, axis: "left" },
            { values: curve.map((c) => c.cost_ratio), color: "var(--amber-ink, #b45309)", type: "line", dots: true, axis: "right" },
          ],
          yRange: [0, 1], leftLabel: "gap closed", rightLabel: "cost ratio",
          yFmt: (d) => d.toFixed(2), y2Fmt: (d) => d.toFixed(2), includeZero: true,
        });
        UI.legend(root.querySelector("#st-curve-legend"), [
          { label: "Gap closure", color: "var(--c-rl, #2563eb)" },
          { label: "Cost ratio", color: "var(--amber-ink, #b45309)", dash: true },
        ]);
      }

      const strategy = (STATE.selected && STATE.selected.report && STATE.selected.report.transfer_strategy && STATE.selected.report.transfer_strategy.name)
        || (cmp && cmp.original_zero_shot.verdict) || "few_shot_adaptation";
      root.querySelector("#st-save").addEventListener("click", () => saveTransfer(root, modelId, descriptorPath, strategy, cmp ? cmp.fine_tuned.step_budget : 0));
    } catch (e) {
      panel.innerHTML = `<div class="empty-box">Transfer evidence failed: ${esc(e.message)}</div>`;
    }
  }

  async function saveTransfer(root, modelId, descriptorPath, strategy, steps) {
    const res = await UI.confirmModal({
      eyebrow: "Save transferred model",
      title: "Register this transfer as a new version?",
      body: `A lineage record for ${modelId} → ${descriptorPath.split("/").pop()} will be saved, referencing its source model and target dataset.`,
      okLabel: "Save version",
    });
    if (!res.confirmed) return;
    try {
      const rec = await post("/intel/transfer/register", {
        source_model_id: modelId, descriptor_path: descriptorPath, strategy: String(strategy), fine_tune_steps: steps || 0,
      });
      toast(`Saved ${rec.model_id}`);
      loadTransfers(root);
    } catch (e) {
      toast(`Save failed: ${e.message}`);
    }
  }

  async function loadTransfers(root) {
    const el = root.querySelector("#st-transfers");
    if (!el) return;
    try {
      const { transfers } = await api("/intel/transfers");
      if (!transfers.length) { el.innerHTML = '<div class="empty-box">None yet.</div>'; return; }
      el.innerHTML = `<div class="table-wrap"><table class="data">
        <thead><tr><th>New version</th><th>Source model</th><th>Target</th><th>Strategy</th><th>Verdict</th><th>Provenance</th></tr></thead>
        <tbody>${transfers.map((t) => `<tr>
          <td>${esc(t.model_id)}</td><td>${esc(t.source_model_id)}</td>
          <td>${esc((t.target_asset || {}).asset_id || "")}</td><td>${esc(t.transfer_strategy)}</td>
          <td><span class="badge ${(VERDICT[t.compatibility_verdict] || {}).cls || ""}">${esc(t.compatibility_verdict)}</span></td>
          <td style="font-size:0.76rem;">${esc(t.provenance)}</td></tr>`).join("")}</tbody>
      </table></div>`;
    } catch (e) {
      el.innerHTML = `<div class="empty-box">Could not load: ${esc(e.message)}</div>`;
    }
  }

  // ── Page shell & tab routing ─────────────────────────────────────────────────
  const STATE = { tab: "landscape", landscape: null, utilization: null, assets: null, selected: null };

  UI.registerPage("reuse", async (root) => {
    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Model Intelligence Workspace</p>
          <h1 class="page-header__title">Model Visibility &amp; Reusability</h1>
          <p class="page-header__sub">What intelligence the platform owns, how it is used, which assets can reuse it, and the empirical evidence that transfer works. All figures are read from evaluation files, the registry and recorded experiments, or computed live by the compatibility engine.</p>
        </div>
      </div>
      <div class="subtabs" role="tablist">
        <button class="subtab is-active" type="button" data-tab="landscape">1 · Model Landscape</button>
        <button class="subtab" type="button" data-tab="utilization">2 · Utilization</button>
        <button class="subtab" type="button" data-tab="explorer">3 · Asset Compatibility</button>
        <button class="subtab" type="button" data-tab="studio">4 · Transfer Studio</button>
      </div>
      <div id="intel-body"><div class="empty-box">Loading…</div></div>`;

    const body = root.querySelector("#intel-body");
    const show = async (tab) => {
      STATE.tab = tab;
      root.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("is-active", b.dataset.tab === tab));
      body.innerHTML = '<div class="empty-box">Loading…</div>';
      try {
        if (tab === "landscape") {
          STATE.landscape = STATE.landscape || (await api("/intel/landscape"));
          renderLandscape(body, STATE.landscape);
        } else if (tab === "utilization") {
          STATE.utilization = await api("/intel/utilization");
          renderUtilization(body, STATE.utilization);
        } else if (tab === "explorer") {
          STATE.assets = STATE.assets || (await api("/intel/assets"));
          renderExplorer(body, STATE.assets);
        } else if (tab === "studio") {
          STATE.assets = STATE.assets || (await api("/intel/assets"));
          renderStudio(body, STATE.assets);
        }
      } catch (e) {
        body.innerHTML = `<div class="empty-box">Failed to load: ${esc(e.message)}</div>`;
      }
    };

    root.querySelectorAll(".subtab").forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));
    await show("landscape");
  });
})();
