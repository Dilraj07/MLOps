/*
 * Page: Model Visibility & Reusability
 * 4 focused, decluttered sections:
 *   1. Model Landscape     -> /intel/landscape, /intel/model/{id}
 *   2. Utilization         -> /intel/utilization
 *   3. Asset Compatibility -> /intel/assets, /intel/compatibility
 *   4. Model Staging       -> /demo/versions, /registry/candidates, /registry/approve, /registry/reject, /registry/activate
 *   5. Live Telemetry      -> /observability/summary, /serving/fingerprint, /reload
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

  function drawGauge(container, score, verdict) {
    if (!container) return;
    const W = 210, H = 132, cx = 105, cy = 114, R = 84;
    const svg = UI.svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "compatibility score" });
    const pt = (v, r) => {
      const a = Math.PI * (1 - v);
      return [cx + r * Math.cos(a), cy - r * Math.sin(a)];
    };
    const arc = (a, b, opacity) => {
      const [x0, y0] = pt(a, R), [x1, y1] = pt(b, R);
      UI.svgEl("path", { d: `M${x0},${y0} A${R},${R} 0 0 1 ${x1},${y1}`, stroke: "var(--ink)", "stroke-width": 10, fill: "none", opacity }, svg);
    };
    arc(0, 0.345, 0.12);
    arc(0.355, 0.595, 0.3);
    arc(0.605, 0.795, 0.55);
    arc(0.805, 1.0, 0.92);
    const s = Math.max(0, Math.min(1, score));
    const [nx, ny] = pt(s, R - 20);
    UI.svgEl("line", { x1: cx, y1: cy, x2: nx, y2: ny, stroke: "var(--ink)", "stroke-width": 3, "stroke-linecap": "round" }, svg);
    UI.svgEl("circle", { cx, cy, r: 5, fill: "var(--ink)" }, svg);
    const v = VERDICT[verdict] || { label: verdict, color: "var(--ink)" };
    UI.svgEl("text", { x: cx, y: cy - 26, "text-anchor": "middle", "font-size": 25, "font-weight": 700, fill: "var(--ink)" }, svg).textContent = fmt(score, 2);
    UI.svgEl("text", { x: cx, y: H - 2, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: v.color }, svg).textContent = v.label;
    container.replaceChildren(svg);
  }

  function dimBars(scores, factors) {
    const alias = { observation: "observation_space", dynamics: "asset_dynamics", timescale: "response_timescale" };
    return Object.entries(scores || {}).map(([k, v]) => {
      const pctv = Math.round(v * 100);
      const color = v >= 0.8 ? "var(--good)" : v >= 0.5 ? "var(--amber-ink)" : "var(--bad)";
      const factorText = factors && (factors[k] || factors[alias[k]]);
      const factor = factorText ? `<div style="font-size:0.72rem; color:var(--ink-mute); margin-top:2px;">${esc(factorText)}</div>` : "";
      return `<div style="margin-bottom:10px;">
        <div style="display:flex; justify-content:space-between; font-size:0.78rem; margin-bottom:3px;">
          <span>${esc(DIM_LABEL[k] || k)}</span><span style="font-family:var(--mono); color:${color};">${fmt(v, 2)}</span>
        </div>
        <div style="height:6px; background:var(--surface-alt); border-radius:3px; overflow:hidden;">
          <div style="height:100%; width:${pctv}%; background:${color}; transition:width .4s;"></div>
        </div>${factor}</div>`;
    }).join("");
  }

  // ── 1. Model Landscape (4 KPIs + 1 unified table + auto-loaded Profile) ──
  function renderLandscape(root, data) {
    const prod = data.production || {};
    const best = (data.ranking || [])[0];
    const families = new Set();
    (data.models || []).forEach((m) => (m.training_assets || []).forEach((f) => families.add(f)));
    const rankById = Object.fromEntries((data.ranking || []).map((r) => [r.model_id, r]));

    const kpis = `
      <section class="kpi-grid" style="margin-bottom:16px;">
        <div class="kpi-card is-highlight"><div class="kpi-card__label">Models owned</div><div class="kpi-card__value">${data.models.length}</div><div class="kpi-card__meta">${(data.ranking || []).length} gate-passing</div></div>
        <div class="kpi-card"><div class="kpi-card__label">Production</div><div class="kpi-card__value" style="font-size:1rem;">${esc(prod.model_id || "none")}</div><div class="kpi-card__meta">${esc(prod.algorithm || "SAC")}</div></div>
        <div class="kpi-card"><div class="kpi-card__label">Best cost ratio</div><div class="kpi-card__value">${best ? fmt(best.cost_total, 3) : "–"}</div><div class="kpi-card__meta">lower is better (NoControl = 1.0)</div></div>
        <div class="kpi-card"><div class="kpi-card__label">Asset families</div><div class="kpi-card__value">${families.size}</div><div class="kpi-card__meta">${[...families].join(", ")}</div></div>
      </section>`;

    const rows = (data.models || []).map((m) => {
      const k = m.kpis || {};
      const rk = rankById[m.model_id];
      const costCell = k.cost_total != null ? fmt(k.cost_total, 3) : (k.nmae != null ? `nMAE ${fmt(k.nmae, 3)}` : "–");
      const peakCell = k.daily_peak_average != null ? fmt(k.daily_peak_average, 3) : (k.rmse != null ? `RMSE ${fmt(k.rmse, 2)}` : "–");
      return `<tr class="intel-model-row" data-model="${esc(m.model_id)}" style="cursor:pointer;">
        <td class="num">${rk ? `#${rk.rank}` : "–"}</td>
        <td><strong>${esc(m.model_id)}</strong>${m.deployment_status === "Production" ? ' <span class="badge badge--amber">PROD</span>' : ""}</td>
        <td>${esc(m.algorithm)}</td>
        <td class="num">${costCell}</td>
        <td class="num">${peakCell}</td>
        <td class="num">${m.asset_coverage}</td>
        <td><span class="badge ${m.deployment_status === "Production" ? "badge--amber" : m.gate_decision === "PASS" ? "badge--ok" : "badge--warn"}">${esc(m.deployment_status)}</span></td>
      </tr>`;
    }).join("");

    root.innerHTML = `
      ${kpis}
      <div class="card">
        <div class="card__head"><div><div class="card__title">All Models</div><div class="card__sub">Click any row to inspect its per-asset evaluation metrics.</div></div></div>
        <div class="table-wrap"><table class="data">
          <thead><tr><th class="num">Rank</th><th>Model</th><th>Algorithm</th><th class="num">Cost</th><th class="num">Peak</th><th class="num">Assets</th><th>Status</th></tr></thead>
          <tbody>${rows}</tbody>
        </table></div>
      </div>
      <div class="card" id="intel-profile" style="margin-top:16px;">
        <div class="card__head"><div><div class="card__title">Model Profile</div><div class="card__sub">Loading…</div></div></div>
        <div class="empty-box">Loading…</div>
      </div>`;

    const rowEls = root.querySelectorAll(".intel-model-row");
    rowEls.forEach((tr) => {
      tr.addEventListener("click", () => {
        rowEls.forEach((r) => (r.style.background = ""));
        tr.style.background = "var(--surface-alt)";
        loadProfile(root, tr.dataset.model);
      });
    });

    const defaultId = prod.model_id || (data.models[0] && data.models[0].model_id);
    if (defaultId) {
      const defRow = [...rowEls].find((r) => r.dataset.model === defaultId);
      if (defRow) defRow.style.background = "var(--surface-alt)";
      loadProfile(root, defaultId);
    }
  }

  async function loadProfile(root, modelId) {
    const panel = root.querySelector("#intel-profile");
    if (!panel) return;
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
          <div class="kpi-card"><div class="kpi-card__label">${p.model_kind === "forecaster" ? "Forecast nMAE" : "Cost ratio"}</div><div class="kpi-card__value">${p.kpis.cost_total != null ? fmt(p.kpis.cost_total, 3) : (p.kpis.nmae != null ? fmt(p.kpis.nmae, 3) : "–")}</div><div class="kpi-card__meta">${p.kpis.daily_peak_average != null ? `peak ${fmt(p.kpis.daily_peak_average, 3)}` : (p.kpis.mae != null ? `MAE ${fmt(p.kpis.mae, 2)} · RMSE ${fmt(p.kpis.rmse, 2)}` : "–")}</div></div>
          <div class="kpi-card"><div class="kpi-card__label">Safety</div><div class="kpi-card__value" style="font-size:1rem;">${(p.violations || []).length === 0 ? "0 violations" : (p.violations.length + " violations")}</div><div class="kpi-card__meta">gate ${esc(p.gate_decision || "–")}</div></div>
          <div class="kpi-card"><div class="kpi-card__label">Training</div><div class="kpi-card__value" style="font-size:1rem;">${p.steps ? `${p.steps.toLocaleString()} steps` : esc(p.framework || "–")}</div><div class="kpi-card__meta">${sac.buffer_size ? `buffer ${sac.buffer_size} · seed ${p.seed}` : esc(p.training_dataset || "–")}</div></div>
        </div>
        <div class="table-wrap"><table class="data">
          <thead><tr><th>Asset family</th><th class="num">Cost ratio</th><th class="num">Peak ratio</th><th class="num">Cost (policy)</th><th class="num">Cost (ref)</th></tr></thead>
          <tbody>${perAsset || '<tr><td colspan="5">No per-asset evaluation recorded.</td></tr>'}</tbody>
        </table></div>`;
      panel.querySelector(".empty-box, .intel-profile-body")?.replaceWith(body);
      panel.querySelector(".card__sub").textContent = `${modelId} — ${p.architecture} · obs ${p.observation_dim}-dim`;
    } catch (e) {
      toast(`Could not load profile: ${e.message}`);
    }
  }

  // ── 2. Utilization (1 clean table + Low-use note only) ───────────────────
  function renderUtilization(root, data) {
    const rows = (data.models || []).map((m) => `
      <tr>
        <td>${esc(m.model_id)}${m.is_production ? ' <span class="badge badge--amber">PROD</span>' : ""}</td>
        <td class="num">${fmt(m.value_score, 3)}</td>
        <td><span class="badge ${(TIER[m.tier] || {}).cls || ""}">${(TIER[m.tier] || {}).label || m.tier}</span></td>
        <td class="num">${fmt(m.cost_total, 3)}</td>
        <td class="num">${pctSign(m.cost_savings_pct)}</td>
        <td class="num">${m.asset_coverage}</td>
        <td class="num">${m.inference_requests}</td>
      </tr>`).join("");

    const lowRows = (data.low_or_no_utilization || []).length
      ? data.low_or_no_utilization.map((m) => `<li>${esc(m.model_id)} — <span class="badge ${(TIER[m.tier] || {}).cls || ""}">${(TIER[m.tier] || {}).label || m.tier}</span> (value ${fmt(m.value_score, 2)})</li>`).join("")
      : "<li>All gate-passing models carry active value.</li>";

    root.innerHTML = `
      <div class="card">
        <div class="card__head"><div><div class="card__title">Model Value &amp; Usage</div><div class="card__sub">Value combines cost savings, asset coverage, and deployment status.</div></div></div>
        <div class="table-wrap"><table class="data">
          <thead><tr><th>Model</th><th class="num">Value</th><th>Tier</th><th class="num">Cost</th><th class="num">Savings</th><th class="num">Assets</th><th class="num">Inferences</th></tr></thead>
          <tbody>${rows}</tbody>
        </table></div>
      </div>
      <div class="card" style="margin-top:16px;">
        <div class="card__head"><div><div class="card__title">Low / No Utilization</div></div></div>
        <ul style="margin:0; padding-left:18px; font-size:0.85rem; line-height:1.8;">${lowRows}</ul>
      </div>`;
  }

  // ── 3. Asset Compatibility (Clean dropdowns + 1 report card) ─────────────
  function renderExplorer(root, assetData) {
    const modelOpts = assetData.models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
    const assetOpts = assetData.assets
      .map((a) => `<option value="${esc(a.descriptor_path)}">${esc(a.label)} (${esc(a.family)}${a.in_training_set ? "" : " · unseen"})</option>`)
      .join("");

    root.innerHTML = `
      <form class="controls-bar" style="margin-bottom:14px;" onsubmit="return false">
        <div class="field"><label for="intel-model-sel">Source Model</label><select id="intel-model-sel">${modelOpts}</select></div>
        <div class="field" style="flex:1;"><label for="intel-asset-sel">Target Asset</label><select id="intel-asset-sel">${assetOpts}</select></div>
        <button class="btn btn--primary" type="button" id="intel-check-btn">Check Compatibility</button>
      </form>
      <div class="card" id="intel-report">
        <div class="card__head"><div><div class="card__title">5-Dimension Compatibility Report</div><div class="card__sub">Live assessment from CompatibilityChecker</div></div></div>
        <div class="empty-box">Running compatibility check…</div>
      </div>`;

    const unseen = assetData.assets.find((a) => !a.in_training_set);
    if (unseen) root.querySelector("#intel-asset-sel").value = unseen.descriptor_path;

    const run = () => {
      const path = root.querySelector("#intel-asset-sel").value;
      const modelId = root.querySelector("#intel-model-sel").value;
      STATE.selected = { descriptor_path: path, model_id: modelId };
      runCompatibility(root, path, modelId);
    };

    root.querySelector("#intel-model-sel").addEventListener("change", run);
    root.querySelector("#intel-asset-sel").addEventListener("change", run);
    root.querySelector("#intel-check-btn").addEventListener("click", run);
    run();
  }

  async function runCompatibility(root, descriptorPath, modelId) {
    const panel = root.querySelector("#intel-report");
    const btn = root.querySelector("#intel-check-btn");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Computing…";
    }
    const existing = panel.querySelector(".empty-box, .intel-report-body");
    if (existing) {
      const loader = document.createElement("div");
      loader.className = "empty-box";
      loader.innerHTML = `<strong>Computing 5-dimension compatibility…</strong><div class="card__sub" style="margin-top:4px;">Evaluating observation space, action bounds, dynamics, constraints, and timescale against <code>${esc(modelId)}</code></div>`;
      existing.replaceWith(loader);
    }
    const t0 = performance.now();
    try {
      const [rep] = await Promise.all([
        post("/intel/compatibility", { descriptor_path: descriptorPath, model_id: modelId }),
        new Promise((r) => setTimeout(r, 480)),
      ]);
      const elapsedMs = Math.round(performance.now() - t0);
      const v = VERDICT[rep.verdict] || { label: rep.verdict, cls: "" };
      const st = rep.transfer_strategy || {};
      const mods = (rep.required_modifications || []).concat(rep.warnings || []);

      const body = document.createElement("div");
      body.className = "intel-report-body";
      body.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; font-size:0.78rem; color:var(--ink-mute);">
          <span>Computed via <code>/intel/compatibility</code></span>
          <span class="mono">Elapsed: ${elapsedMs} ms</span>
        </div>
        <div class="grid-2" style="align-items:center;">
          <div style="text-align:center;">
            <div id="intel-gauge"></div>
            <div style="margin-top:6px;"><span class="badge ${v.cls}">${esc(rep.verdict_label || v.label)}</span></div>
            <div class="card__sub" style="margin-top:6px;">Model: <strong>${esc(rep.model_id || modelId)}</strong> (${esc(rep.algorithm || "SAC")})<br/>Nearest trained asset: <strong>${esc(rep.nearest_train_asset)}</strong><br/>Predicted transfer gap: ${fmt(rep.predicted_transfer_gap, 3)}</div>
          </div>
          <div>${dimBars(rep.dimension_scores, rep.dimension_factors)}</div>
        </div>
        <div class="card__sub" style="margin-top:12px; padding-top:10px; border-top:1px solid var(--border);">
          <strong>Strategy (${esc(st.name || "–")}):</strong> ${esc(st.summary || "")}
          ${mods.length ? `<br/><strong>Notes:</strong> ${esc(mods.slice(0, 2).join(" · "))}` : ""}
        </div>`;
      panel.querySelector(".empty-box, .intel-report-body")?.replaceWith(body);
      drawGauge(body.querySelector("#intel-gauge"), rep.overall_score, rep.verdict);
      STATE.selected = { descriptor_path: descriptorPath, model_id: modelId, report: rep };
    } catch (e) {
      toast(`Compatibility check failed: ${e.message}`);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Check Compatibility";
      }
    }
  }

  // ── 4. Model Staging & Production Comparison (Model-level only) ──────────
  async function renderStaging(root, refreshFn) {
    const canApprove = UI.can("approve_models");
    const canViewCand = UI.can("view_audit") || canApprove;
    const [verRes, candRes] = await Promise.allSettled([
      api("/demo/versions"),
      canViewCand ? api("/registry/candidates?limit=50") : Promise.resolve({ candidates: [] }),
    ]);

    const verData = verRes.status === "fulfilled" ? verRes.value : { versions: [], production: null };
    const versions = verData.versions || [];
    const prod = verData.production || {};
    const prodId = prod.model_id || "";
    const prodVer = versions.find((v) => v.model_id === prodId) || prod;
    const candidates = candRes.status === "fulfilled" ? candRes.value.candidates || [] : [];
    const pendingCands = candidates.filter((c) => c.status === "PENDING_APPROVAL");

    // Build selectable pool of non-production models (pending candidates first, then measured versions)
    const pool = [
      ...pendingCands.map((c) => ({
        kind: "candidate",
        model_id: c.model_id,
        label: `${c.model_id} [PENDING · ${c.gate_decision}]`,
        kpis: c.kpis || {},
        gate_decision: c.gate_decision,
        steps: c.metadata?.steps || c.steps || null,
        seed: c.metadata?.seed ?? c.seed ?? "–",
        source: c.metadata?.reason || "Staged retraining candidate",
      })),
      ...versions
        .filter((v) => v.model_id !== prodId)
        .map((v) => ({
          kind: "version",
          model_id: v.model_id,
          label: `${v.model_id} [${v.gate_decision || "–"} · cost ${fmt(v.kpis?.cost_total, 3)}]`,
          kpis: v.kpis || {},
          gate_decision: v.gate_decision,
          steps: v.steps,
          seed: v.seed,
          source: `Evaluated ${v.tag || "model"} checkpoint`,
        })),
    ];

    if (!pool.length) {
      root.innerHTML = `<div class="card"><div class="empty-box">No staged or alternative models available to compare against <strong>${esc(prodId || "current production")}</strong>.</div></div>`;
      return;
    }

    root.innerHTML = `
      <form class="controls-bar" style="margin-bottom:14px;" onsubmit="return false">
        <div class="field" style="flex:1;">
          <label for="stg-cand-sel">New / Staged Model</label>
          <select id="stg-cand-sel">
            ${pool.map((m, i) => `<option value="${i}">${esc(m.label)}</option>`).join("")}
          </select>
        </div>
        <div class="field" style="min-width:200px;">
          <label>Current Production</label>
          <div class="mono" style="font-size:0.86rem; padding-top:8px;"><strong>${esc(prodId || "none")}</strong></div>
        </div>
        <div style="display:flex; gap:8px; align-items:center; margin-left:auto;">
          <button class="btn btn--primary" type="button" id="stg-promote-btn" ${canApprove ? "" : "disabled"}>Send to Production</button>
          <button class="btn btn--danger" type="button" id="stg-decline-btn" ${canApprove ? "" : "disabled"}>Decline</button>
        </div>
      </form>
      ${!canApprove ? `<p class="card__sub" style="margin-bottom:12px;">Approver role required to promote or decline models.</p>` : ""}
      <div class="card" id="stg-compare-card"></div>`;

    const sel = root.querySelector("#stg-cand-sel");
    const promoteBtn = root.querySelector("#stg-promote-btn");
    const declineBtn = root.querySelector("#stg-decline-btn");
    const cmpCard = root.querySelector("#stg-compare-card");

    const renderComparison = () => {
      const cand = pool[Number(sel.value)] || pool[0];
      const pk = prodVer.kpis || {};
      const ck = cand.kpis || {};
      const gatePass = cand.gate_decision === "PASS";
      if (canApprove) promoteBtn.disabled = !gatePass;

      const deltaHtml = (a, b, lowerBetter = true) => {
        if (a == null || b == null) return "–";
        const d = Number(b) - Number(a);
        if (Math.abs(d) < 1e-4) return `<span class="mono">0.000</span>`;
        const good = lowerBetter ? d < 0 : d > 0;
        return `<span class="badge ${good ? "badge--ok" : "badge--bad"}">${d > 0 ? "+" : ""}${d.toFixed(3)}</span>`;
      };

      const prodDisc = (pk.discomfort_cold || 0) + (pk.discomfort_hot || 0);
      const candDisc = (ck.discomfort_cold || 0) + (ck.discomfort_hot || 0);

      cmpCard.innerHTML = `
        <div class="card__head">
          <div>
            <div class="card__title">Production vs. New Model</div>
            <div class="card__sub">${esc(cand.source)} · Safety gate requires Cost ≤ 1.05, Peak ≤ 1.05, 0 Discomfort, 0 Unserved EV</div>
          </div>
          <span class="badge ${gatePass ? "badge--ok" : "badge--bad"}">Gate: ${esc(cand.gate_decision || "–")}</span>
        </div>
        <div class="table-wrap">
          <table class="data">
            <thead>
              <tr>
                <th>Metric</th>
                <th class="num">Current Production (${esc(prodId || "none")})</th>
                <th class="num">New Model (${esc(cand.model_id)})</th>
                <th class="num">Delta</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Economic Cost Ratio</td>
                <td class="num mono">${fmt(pk.cost_total, 4)}</td>
                <td class="num mono">${fmt(ck.cost_total, 4)}</td>
                <td class="num">${deltaHtml(pk.cost_total, ck.cost_total, true)}</td>
              </tr>
              <tr>
                <td>Daily Peak Ratio</td>
                <td class="num mono">${fmt(pk.daily_peak_average, 4)}</td>
                <td class="num mono">${fmt(ck.daily_peak_average, 4)}</td>
                <td class="num">${deltaHtml(pk.daily_peak_average, ck.daily_peak_average, true)}</td>
              </tr>
              <tr>
                <td>Comfort Discomfort</td>
                <td class="num mono">${fmt(prodDisc, 3)}</td>
                <td class="num mono">${fmt(candDisc, 3)}</td>
                <td class="num">${deltaHtml(prodDisc, candDisc, true)}</td>
              </tr>
              <tr>
                <td>Unserved EV Energy</td>
                <td class="num mono">${fmt(pk.unserved_energy, 3)}</td>
                <td class="num mono">${fmt(ck.unserved_energy, 3)}</td>
                <td class="num">${deltaHtml(pk.unserved_energy, ck.unserved_energy, true)}</td>
              </tr>
              <tr>
                <td>Training Steps / Seed</td>
                <td class="num mono">${prodVer.steps ? prodVer.steps.toLocaleString() : "–"} · s${esc(prodVer.seed ?? "–")}</td>
                <td class="num mono">${cand.steps ? cand.steps.toLocaleString() : "–"} · s${esc(cand.seed ?? "–")}</td>
                <td class="num">–</td>
              </tr>
            </tbody>
          </table>
        </div>`;
    };

    sel.addEventListener("change", renderComparison);
    renderComparison();

    promoteBtn.addEventListener("click", async () => {
      const cand = pool[Number(sel.value)] || pool[0];
      const res = await UI.confirmModal({
        eyebrow: "Send to Production",
        title: `Promote ${cand.model_id} to Production?`,
        body: `Replaces current production (${prodId || "none"}) and hot-reloads the live serving API.`,
        requireReason: cand.kind === "version",
        reasonPlaceholder: "Promotion reason (e.g. lower cost ratio)…",
        okLabel: "Send to Production",
      });
      if (!res.confirmed) return;
      promoteBtn.disabled = true;
      try {
        if (cand.kind === "candidate") {
          await post("/registry/approve", { candidate_id: cand.model_id });
        } else {
          await post("/registry/activate", { model_id: cand.model_id, reason: res.reason || "Promoted from Model Staging" });
        }
        toast(`${cand.model_id} is now in Production!`);
        STATE.landscape = null;
        await UI.refreshTopStatus();
        await refreshFn();
      } catch (e) {
        toast(`Promotion failed: ${e.message}`);
        promoteBtn.disabled = false;
      }
    });

    declineBtn.addEventListener("click", async () => {
      const cand = pool[Number(sel.value)] || pool[0];
      const res = await UI.confirmModal({
        eyebrow: "Decline Model",
        title: `Decline ${cand.model_id}?`,
        body: cand.kind === "candidate"
          ? "Marks this staged candidate as REJECTED and keeps current production active."
          : `Keeps ${prodId || "current production"} active without promoting ${cand.model_id}.`,
        requireReason: cand.kind === "candidate",
        reasonPlaceholder: "Reason for declining…",
        okLabel: "Decline",
        danger: true,
      });
      if (!res.confirmed) return;
      declineBtn.disabled = true;
      try {
        if (cand.kind === "candidate") {
          await post("/registry/reject", { candidate_id: cand.model_id, reason: res.reason });
          toast(`${cand.model_id} declined and archived.`);
          await UI.refreshTopStatus();
          await refreshFn();
        } else {
          toast(`Declined ${cand.model_id}. Production remains ${prodId || "unchanged"}.`);
          declineBtn.disabled = false;
        }
      } catch (e) {
        toast(`Decline failed: ${e.message}`);
        declineBtn.disabled = false;
      }
    });
  }

  // ── 5. Live Telemetry (Slimmed-down Observability) ───────────────────────
  function drawLatencyTrend(container, series) {
    if (!container) return;
    if (!series || !series.length) {
      container.innerHTML = `<div class="empty-box">No live /predict latency samples recorded yet.</div>`;
      return;
    }
    UI.drawChart(container, {
      hours: series.map((_, i) => i + 1),
      leftLabel: "ms",
      yRange: UI.niceRange(series.map((s) => s.latency_ms), 0.15, true),
      series: [{ values: series.map((s) => s.latency_ms), color: "var(--amber-ink)", dots: true, width: 2.2 }],
      refs: [{ y: 50, color: "var(--warn)", label: "SLA 50 ms" }],
      aria: "Recent inference latency trend",
    });
  }

  async function renderTelemetry(root, refreshFn) {
    const [obsRes, fpRes] = await Promise.allSettled([
      api("/observability/summary"),
      api("/serving/fingerprint"),
    ]);
    if (obsRes.status !== "fulfilled") {
      root.innerHTML = `<div class="empty-box">Could not load telemetry: ${esc(obsRes.reason?.message || "API error")}</div>`;
      return;
    }
    const obs = obsRes.value;
    const fp = fpRes.status === "fulfilled" ? fpRes.value : {};
    const health = obs.health || {};
    const active = health.active_model || {};
    const m = obs.metrics || {};
    const lat = m.latency || {};
    const executions = obs.recent_executions || [];
    let filterMode = "all";

    root.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:14px;">
        <span class="mono" style="font-size:0.78rem; color:var(--ink-mute);">
          Active: <strong>${esc(active.model_id || "none")}</strong> (${esc(active.algorithm || "SAC")} · ${active.observation_dim || 51}-dim${fp.sha256 ? ` · sha256:${esc(fp.sha256.slice(0, 10))}` : ""})
        </span>
        <div style="display:flex; gap:8px;">
          <button class="btn btn--ghost btn--sm" type="button" id="obs-refresh-btn">Refresh</button>
          ${UI.can("manage_serving") ? `<button class="btn btn--primary btn--sm" type="button" id="obs-reload-btn">Hot-Reload Model</button>` : ""}
        </div>
      </div>

      <section class="kpi-grid" style="margin-bottom:16px;">
        <div class="kpi-card">
          <span class="kpi-card__label">Model Status</span>
          <span class="kpi-card__value">${health.model_loaded ? "ONLINE" : "UNLOADED"}</span>
          <span class="kpi-card__meta">Uptime ${Math.round(health.uptime_seconds || 0)} s</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Total Inferences</span>
          <span class="kpi-card__value">${m.total_inferences ?? 0}</span>
          <span class="kpi-card__meta">${m.projected_count ?? 0} projected</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Safe Rate</span>
          <span class="kpi-card__value">${fmt(m.safe_rate_pct ?? 100, 1)}%</span>
          <span class="kpi-card__meta">${m.fallback_count || 0} fallbacks</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Latency P50 / P95</span>
          <span class="kpi-card__value">${fmt(lat.p50_ms, 1)} / ${fmt(lat.p95_ms, 1)} ms</span>
          <span class="kpi-card__meta">P99: ${fmt(lat.p99_ms, 1)} ms</span>
        </div>
      </section>

      <div class="card" style="margin-bottom:16px;">
        <div class="card__head"><div><h2 class="card__title">Recent Inference Latency</h2><p class="card__sub">Last ${obs.latency_series?.length || 0} live /predict executions (ms)</p></div></div>
        <div class="chart chart--sm" id="obs-latency-chart"></div>
      </div>

      <div class="card">
        <div class="card__head">
          <div><h2 class="card__title">Execution History</h2><p class="card__sub">Live <code>/predict</code> requests &amp; safety filter outcomes</p></div>
          <div class="segmented" id="obs-exec-filter">
            <button type="button" data-f="all" class="on">All</button>
            <button type="button" data-f="safe">Safe</button>
            <button type="button" data-f="projected">Projected</button>
            <button type="button" data-f="fallback">Fallback</button>
          </div>
        </div>
        <div class="table-wrap" style="max-height:320px; overflow:auto;">
          <table class="data">
            <thead><tr><th>Time</th><th>Asset</th><th>Action</th><th>Safety</th><th class="num">Latency</th><th>Explanation</th></tr></thead>
            <tbody id="obs-exec-body"></tbody>
          </table>
        </div>
      </div>`;

    const renderExecRows = () => {
      const filtered = executions.filter((ex) => {
        if (filterMode === "safe") return ex.is_safe && !ex.was_projected;
        if (filterMode === "projected") return ex.was_projected;
        if (filterMode === "fallback") return ex.is_safe === false;
        return true;
      });
      const tbody = root.querySelector("#obs-exec-body");
      if (!tbody) return;
      if (!filtered.length) {
        tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; color:var(--ink-mute);">No executions matching "${esc(filterMode)}".</td></tr>`;
        return;
      }
      tbody.innerHTML = filtered.slice(0, 25).map((ex) => `<tr>
        <td class="mono">${esc(ex.timestamp_iso || UI.relTime(ex.timestamp))}</td>
        <td>${esc(String(ex.asset_family || "unknown").replace(/_/g, " "))}</td>
        <td class="mono">${esc((ex.action || []).map((v) => Number(v).toFixed(3)).join(", "))}</td>
        <td><span class="badge ${ex.is_safe === false ? "badge--bad" : ex.was_projected ? "badge--warn" : "badge--ok"}">${ex.is_safe === false ? "Fallback" : ex.was_projected ? "Projected" : "Safe"}</span></td>
        <td class="num">${fmt(ex.latency_ms, 2)} ms</td>
        <td>${esc(ex.explanation || "")}</td>
      </tr>`).join("");
    };

    drawLatencyTrend(root.querySelector("#obs-latency-chart"), obs.latency_series || []);
    renderExecRows();

    root.querySelector("#obs-exec-filter")?.querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        filterMode = b.dataset.f;
        root.querySelector("#obs-exec-filter").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderExecRows();
      })
    );
    root.querySelector("#obs-refresh-btn")?.addEventListener("click", refreshFn);
    root.querySelector("#obs-reload-btn")?.addEventListener("click", async () => {
      const btn = root.querySelector("#obs-reload-btn");
      btn.disabled = true;
      btn.textContent = "Reloading…";
      try {
        const res = await post("/reload", {});
        toast(`Reloaded active model: ${res.active_model?.model_id || "ok"}`);
        await UI.refreshTopStatus();
        await refreshFn();
      } catch (e) {
        toast(`Reload failed: ${e.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = "Hot-Reload Model";
      }
    });
  }

  const STATE = { tab: "landscape", landscape: null, utilization: null, assets: null, selected: null, lastStrategy: null, lastSteps: 0 };

  async function renderMergedModelsPage(root, initialTab = "landscape") {
    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Model Intelligence &amp; Operations</p>
          <h1 class="page-header__title">Models &amp; Observability</h1>
          <p class="page-header__sub">Owned models, compatibility, transfer evidence, and live serving telemetry.</p>
        </div>
      </div>
      <div class="subtabs" role="tablist">
        <button class="subtab" type="button" data-tab="landscape">1 · Model Landscape</button>
        <button class="subtab" type="button" data-tab="explorer">2 · Asset Compatibility</button>
        <button class="subtab" type="button" data-tab="studio">3 · Model Staging</button>
        <button class="subtab" type="button" data-tab="telemetry">4 · Live Telemetry</button>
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
        } else if (tab === "explorer") {
          STATE.assets = STATE.assets || (await api("/intel/assets"));
          renderExplorer(body, STATE.assets);
        } else if (tab === "studio") {
          await renderStaging(body, () => show("studio"));
        } else if (tab === "telemetry") {
          await renderTelemetry(body, () => show("telemetry"));
        }
      } catch (e) {
        body.innerHTML = `<div class="empty-box">Failed to load: ${esc(e.message)}</div>`;
      }
    };

    root.querySelectorAll(".subtab").forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));
    await show(initialTab);
  }

  UI.registerPage("reuse", (root) => renderMergedModelsPage(root, "landscape"));
  UI.registerPage("observability", (root) => renderMergedModelsPage(root, "telemetry"));
})();
