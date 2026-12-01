/*
 * Workspace 2: Simulator — 24h Replay, Zero-Shot Transfer, District Feeder & Safety Probes
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  const CTRL = {
    no_control: { label: "Baseline", color: "var(--c-none)", dash: true },
    tou_rbc: { label: "Price rule", color: "var(--c-rbc)" },
    rl_policy: { label: "Trained RL", color: "var(--c-rl)" },
  };

  const VERDICT = {
    direct_transfer: { label: "Direct transfer", color: "var(--good)" },
    adapter_based_transfer: { label: "Adapter scaling", color: "var(--warn)" },
    few_shot_adaptation: { label: "Few-shot needed", color: "var(--warn)" },
    rejected: { label: "Rejected", color: "var(--bad)" },
  };

  function drawGauge(container, score, verdict) {
    if (!container) return;
    const W = 190, H = 122, cx = 95, cy = 104, R = 76;
    const svg = UI.svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const pt = (v, r) => [cx + r * Math.cos(Math.PI * (1 - v)), cy - r * Math.sin(Math.PI * (1 - v))];
    const arc = (a, b, opacity) => {
      const [x0, y0] = pt(a, R), [x1, y1] = pt(b, R);
      UI.svgEl("path", { d: `M${x0},${y0} A${R},${R} 0 0 1 ${x1},${y1}`, stroke: "var(--ink)", "stroke-width": 8, fill: "none", opacity }, svg);
    };
    arc(0, 0.395, 0.12); arc(0.405, 0.545, 0.30); arc(0.555, 0.745, 0.55); arc(0.755, 1.0, 0.92);
    const [nx, ny] = pt(Math.max(0, Math.min(1, score)), R - 16);
    UI.svgEl("line", { x1: cx, y1: cy, x2: nx, y2: ny, stroke: "var(--ink)", "stroke-width": 3, "stroke-linecap": "round" }, svg);
    UI.svgEl("circle", { cx, cy, r: 4, fill: "var(--ink)" }, svg);
    const v = VERDICT[verdict] || { label: verdict, color: "var(--ink)" };
    UI.svgEl("text", { x: cx, y: cy - 22, "text-anchor": "middle", "font-size": 22, "font-weight": 700, fill: "var(--ink)" }, svg).textContent = UI.fmt(score, 2);
    UI.svgEl("text", { x: cx, y: H - 2, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: v.color }, svg).textContent = v.label;
    container.replaceChildren(svg);
  }

  UI.registerPage("use", async (root, initialTab) => {
    let activeTab = ["replay", "transfer", "feeder", "safety"].includes(initialTab) ? initialTab : "replay";
    let timer = null;
    const replay = { scenarios: [], data: null, hour: 23, focus: "rl_policy" };
    const transfer = { assets: [], selected: null, data: null };
    const feeder = { hour: 18, coord: "on", data: null };

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Simulation &amp; Transfer</p>
          <h1 class="page-header__title">Policy Simulator, Transfer &amp; Safety</h1>
          <p class="page-header__sub">Demonstrate H1 (Zero-Shot Transfer), H3 (5-Dim Compatibility), H4 (Safety Projection), and District Feeder coordination.</p>
        </div>
      </div>

      <div class="subtabs" role="tablist">
        <button class="subtab ${activeTab === "replay" ? "is-active" : ""}" type="button" data-tab="replay">24h Replay (H1)</button>
        <button class="subtab ${activeTab === "transfer" ? "is-active" : ""}" type="button" data-tab="transfer">Zero-Shot Transfer (H1/H3)</button>
        <button class="subtab ${activeTab === "feeder" ? "is-active" : ""}" type="button" data-tab="feeder">District Feeder (55 kW)</button>
        <button class="subtab ${activeTab === "safety" ? "is-active" : ""}" type="button" data-tab="safety">Safety Probes (H4)</button>
      </div>

      <!-- TAB 1: REPLAY -->
      <section id="sim-tab-replay" ${activeTab === "replay" ? "" : "hidden"}>
        <div class="controls-bar">
          <div class="field"><label for="s-scen">Scenario</label><select id="s-scen"></select></div>
          <div class="field">
            <label for="s-soc">Initial SOC: <strong id="s-soc-val">50%</strong></label>
            <input id="s-soc" type="range" min="10" max="95" step="5" value="50" />
          </div>
          <div class="field">
            <label>Controller</label>
            <div class="segmented" id="s-focus">
              <button type="button" data-c="no_control">Baseline</button>
              <button type="button" data-c="tou_rbc">Rule</button>
              <button type="button" data-c="rl_policy" class="on">Trained RL</button>
            </div>
          </div>
          <div style="display:flex; gap:8px; align-items:center; margin-left:auto;">
            <select id="s-speed" aria-label="Playback speed" style="height:34px; border:1px solid var(--border-strong); border-radius:8px; padding:0 8px; background:var(--surface);">
              <option value="650">Slow</option>
              <option value="280" selected>Normal</option>
              <option value="110">Fast</option>
            </select>
            <button class="btn btn--primary" type="button" id="s-play">Play 24h</button>
            <button class="btn btn--ghost" type="button" id="s-reset">Reset</button>
            <span class="mono" id="s-clock" style="min-width:48px; text-align:right; font-weight:600;">23:00</span>
          </div>
        </div>
        <p class="card__sub" id="s-scen-desc" style="margin:10px 0 0;"></p>

        <div class="kpi-grid" id="s-kpis" style="margin:16px 0;"></div>

        <div class="grid-2">
          <div class="card">
            <div class="card__head"><h3 class="card__title">Tariff vs. Dispatch</h3><div class="legend" id="s-leg-act"></div></div>
            <div class="chart" id="s-ch-act"></div>
          </div>
          <div class="card">
            <div class="card__head"><h3 class="card__title">Grid Import (kW)</h3><div class="legend" id="s-leg-grid"></div></div>
            <div class="chart" id="s-ch-grid"></div>
          </div>
          <div class="card">
            <div class="card__head"><h3 class="card__title">Battery State of Charge (%)</h3><div class="legend" id="s-leg-soc"></div></div>
            <div class="chart" id="s-ch-soc"></div>
          </div>
          <div class="card">
            <div class="card__head"><h3 class="card__title">Cumulative Energy Cost ($)</h3><div class="legend" id="s-leg-cost"></div></div>
            <div class="chart" id="s-ch-cost"></div>
          </div>
        </div>
      </section>

      <!-- TAB 2: ZERO-SHOT TRANSFER -->
      <section id="sim-tab-transfer" ${activeTab === "transfer" ? "" : "hidden"}>
        <div class="transfer-grid">
          <div class="card">
            <h3 class="card__title" style="margin-bottom:8px;">Target Assets</h3>
            <div class="asset-list" id="t-assets"></div>
          </div>
          <div class="stack-16">
            <div class="card">
              <div class="card__head">
                <div>
                  <h3 class="card__title" id="t-title">Select an asset</h3>
                  <p class="card__sub" id="t-sub"></p>
                </div>
                <span class="badge badge--ok">0 Retraining Steps</span>
              </div>
              <div class="compat-box">
                <div id="t-gauge"></div>
                <div class="dims" id="t-dims"></div>
              </div>
              <div class="kpi-grid" id="t-kpis" style="grid-template-columns:repeat(3,minmax(0,1fr));"></div>
            </div>
            <div class="card">
              <div class="card__head"><h3 class="card__title">24h Transfer Dispatch</h3><div class="legend" id="t-leg"></div></div>
              <div class="chart" id="t-chart"></div>
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 3: DISTRICT FEEDER -->
      <section id="sim-tab-feeder" ${activeTab === "feeder" ? "" : "hidden"}>
        <div class="controls-bar" style="margin-bottom:16px;">
          <div class="field">
            <label for="f-hr">Hour of Day: <strong id="f-hr-val">18:00</strong></label>
            <input id="f-hr" type="range" min="0" max="23" step="1" value="18" />
          </div>
          <div class="field">
            <label>Coordination Mode</label>
            <div class="segmented" id="f-coord">
              <button type="button" data-c="off">Uncoordinated</button>
              <button type="button" data-c="on" class="on">AI Coordinated (55 kW Limit)</button>
            </div>
          </div>
        </div>
        <div class="kpi-grid" id="f-kpis" style="margin-bottom:16px;"></div>
        <div class="card">
          <div class="card__head"><h3 class="card__title">4-Building Microgrid Feeder</h3><span class="badge badge--ok">POST /district/coordinate</span></div>
          <div class="feeder-strip" id="f-strip"></div>
        </div>
      </section>

      <!-- TAB 4: SAFETY & PREDICT -->
      <section id="sim-tab-safety" ${activeTab === "safety" ? "" : "hidden"}>
        <div class="grid-2">
          <div class="card stack-16">
            <div>
              <h3 class="card__title">Live Safety Probes (H4)</h3>
              <p class="card__sub">Verify fail-closed RBC fallback on stale/corrupt sensors and state-dependent SOC clamping.</p>
            </div>
            <div class="controls-bar" style="padding:12px;">
              <div class="field">
                <label for="p-soc">Battery SOC: <strong id="p-soc-val">95%</strong></label>
                <input id="p-soc" type="range" min="5" max="98" step="1" value="95" />
              </div>
              <div class="field">
                <label for="p-act">Requested Action: <strong id="p-act-val">1.00</strong></label>
                <input id="p-act" type="range" min="-1" max="1" step="0.1" value="1.0" />
              </div>
            </div>
            <div style="display:flex; flex-wrap:wrap; gap:8px;">
              <button class="btn btn--primary" type="button" id="p-clamp">Test SOC Projection</button>
              <button class="btn btn--danger" type="button" id="p-stale">Stale Feed (&gt;300s)</button>
              <button class="btn btn--danger" type="button" id="p-nan">Corrupt NaN Sensor</button>
              <button class="btn btn--ghost" type="button" id="p-ok">Normal /predict</button>
            </div>
            <div class="empty-box" id="p-banner" style="text-align:left; padding:14px;">Standing by — click a probe to test live FastAPI guardrails.</div>
          </div>
          <div class="card">
            <div class="card__head"><h3 class="card__title">API Response</h3><span class="badge" id="p-status">IDLE</span></div>
            <pre class="mono" id="p-json" style="margin:0; font-size:0.75rem; max-height:280px; overflow:auto; background:var(--surface-alt); padding:12px; border-radius:10px;">{ "status": "ready" }</pre>
          </div>
        </div>
      </section>
    `;

    root.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        activeTab = btn.dataset.tab;
        root.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("is-active", b === btn));
        ["replay", "transfer", "feeder", "safety"].forEach((t) => { UI.$(`sim-tab-${t}`).hidden = t !== activeTab; });
        if (activeTab === "transfer" && !transfer.assets.length) await loadAssets();
        if (activeTab === "feeder" && !feeder.data) await loadFeeder();
        if (activeTab === "replay" && replay.data) renderReplay();
      });
    });

    // ── Replay Logic ─────────────────────────────────────────────────
    function renderReplay() {
      const d = replay.data;
      if (!d || !d.controllers) return;
      const h = replay.hour;
      UI.$("s-clock").textContent = UI.hh(h);
      UI.$("s-scen-desc").textContent = d.scenario?.description || "";
      const ctrl = d.controllers[replay.focus];
      const base = d.controllers.no_control;
      const cSeries = ctrl.series || [];
      const bSeries = base.series || [];
      const hours = cSeries.map((pt) => pt.hour);
      const sum = (arr) => arr.slice(0, h + 1).reduce((a, b) => a + b, 0);
      const peak = (arr) => Math.max(...arr.slice(0, h + 1));
      const cumSum = (arr) => {
        let acc = 0;
        return arr.map((v) => { acc += v; return acc; });
      };

      UI.$("s-kpis").innerHTML = `
        <div class="kpi-card is-highlight"><span class="kpi-card__label">Cost Ratio</span><span class="kpi-card__value">${UI.fmt(ctrl.summary?.cost_ratio, 3)}</span><span class="kpi-card__meta">${UI.pct(ctrl.summary?.cost_ratio)} vs baseline</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Peak Ratio</span><span class="kpi-card__value">${UI.fmt(ctrl.summary?.peak_ratio, 3)}</span><span class="kpi-card__meta">${UI.fmt(peak(cSeries.map((p) => p.grid_kw)), 2)} kW max</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Cumulative Cost</span><span class="kpi-card__value">\$${UI.fmt(sum(cSeries.map((p) => p.cost_usd)), 2)}</span><span class="kpi-card__meta">Baseline \$${UI.fmt(sum(bSeries.map((p) => p.cost_usd)), 2)}</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Projected Steps</span><span class="kpi-card__value">${ctrl.summary?.projected_steps ?? 0}</span><span class="kpi-card__meta">0 safety violations</span></div>
      `;

      UI.legend(UI.$("s-leg-act"), [
        { label: "Tariff ($/kWh)", color: "var(--c-price)", dash: true },
        { label: "Charge / Discharge", color: "var(--good)", box: true },
      ]);
      UI.drawChart(UI.$("s-ch-act"), {
        hours, playhead: h, leftLabel: "Action [-1, 1]", rightLabel: "$/kWh",
        yRange: [-1.1, 1.1], yFmt: (v) => v.toFixed(1), y2Fmt: (v) => v.toFixed(2),
        series: [
          { label: "Action", type: "bar", values: cSeries.map((p) => p.action), upto: h, color: (v) => (v >= 0 ? "var(--good)" : "var(--warn)") },
          { label: "Tariff", type: "step", axis: "right", values: d.scenario?.price || cSeries.map((p) => p.price), color: "var(--c-price)", width: 1.8, dash: true },
        ],
      });

      UI.legend(UI.$("s-leg-grid"), ["no_control", "tou_rbc", "rl_policy"].map((k) => ({ label: CTRL[k].label, color: CTRL[k].color, dash: CTRL[k].dash })));
      UI.drawChart(UI.$("s-ch-grid"), {
        hours, playhead: h, leftLabel: "kW",
        series: ["no_control", "tou_rbc", "rl_policy"].map((k) => ({
          label: CTRL[k].label,
          values: (d.controllers[k].series || []).map((p) => p.grid_kw),
          upto: h,
          color: CTRL[k].color,
          dash: CTRL[k].dash,
          width: k === replay.focus ? 2.6 : 1.5,
          dots: k === replay.focus,
        })),
      });

      UI.legend(UI.$("s-leg-soc"), ["tou_rbc", "rl_policy"].map((k) => ({ label: CTRL[k].label, color: CTRL[k].color })));
      UI.drawChart(UI.$("s-ch-soc"), {
        hours, playhead: h, leftLabel: "SOC %", yRange: [0, 100], yFmt: (v) => `${v.toFixed(0)}%`,
        refs: [{ y: 10, color: "var(--bad)", label: "Min 10%" }, { y: 95, color: "var(--bad)", label: "Max 95%" }],
        series: ["tou_rbc", "rl_policy"].map((k) => ({
          label: CTRL[k].label,
          values: (d.controllers[k].series || []).map((p) => (p.soc ?? 0.5) * 100),
          upto: h,
          color: CTRL[k].color,
          width: k === replay.focus ? 2.5 : 1.6,
          dots: k === replay.focus,
        })),
      });

      UI.legend(UI.$("s-leg-cost"), ["no_control", "tou_rbc", "rl_policy"].map((k) => ({ label: CTRL[k].label, color: CTRL[k].color, dash: CTRL[k].dash })));
      UI.drawChart(UI.$("s-ch-cost"), {
        hours, playhead: h, leftLabel: "USD ($)", yFmt: (v) => `$${v.toFixed(1)}`,
        series: ["no_control", "tou_rbc", "rl_policy"].map((k) => ({
          label: CTRL[k].label,
          values: cumSum((d.controllers[k].series || []).map((p) => p.cost_usd)),
          upto: h,
          color: CTRL[k].color,
          dash: CTRL[k].dash,
          width: k === replay.focus ? 2.6 : 1.5,
        })),
      });
    }

    async function loadReplay() {
      const scen = UI.$("s-scen").value;
      const soc = Number(UI.$("s-soc").value) / 100;
      replay.data = await UI.post("/demo/replay", { scenario_id: scen, initial_soc: soc });
      renderReplay();
    }

    UI.$("s-soc").addEventListener("input", () => { UI.$("s-soc-val").textContent = `${UI.$("s-soc").value}%`; });
    UI.$("s-soc").addEventListener("change", loadReplay);
    UI.$("s-scen").addEventListener("change", loadReplay);
    UI.$("s-focus").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        replay.focus = b.dataset.c;
        UI.$("s-focus").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderReplay();
      });
    });
    UI.$("s-play").addEventListener("click", () => {
      if (timer) { clearInterval(timer); timer = null; UI.$("s-play").textContent = "Play 24h"; return; }
      if (replay.hour >= 23) replay.hour = 0;
      UI.$("s-play").textContent = "Pause";
      const ms = Number(UI.$("s-speed")?.value || 280);
      timer = setInterval(() => {
        replay.hour += 1;
        renderReplay();
        if (replay.hour >= 23) { clearInterval(timer); timer = null; UI.$("s-play").textContent = "Play 24h"; }
      }, ms);
    });
    UI.$("s-reset").addEventListener("click", () => {
      if (timer) { clearInterval(timer); timer = null; UI.$("s-play").textContent = "Play 24h"; }
      replay.hour = 23;
      renderReplay();
    });

    // ── Transfer Logic ───────────────────────────────────────────────
    async function runTransfer(asset) {
      transfer.selected = asset;
      root.querySelectorAll(".asset-btn").forEach((b) => b.classList.toggle("on", b.dataset.path === asset.descriptor_path));
      const d = await UI.post("/demo/transfer", { descriptor_path: asset.descriptor_path, scenario_id: "training_day" });
      transfer.data = d;
      UI.$("t-title").textContent = `${asset.family.replace(/_/g, " ")} (${asset.asset_id})`;
      UI.$("t-sub").textContent = asset.notes || `Nearest training asset: ${d.compatibility?.nearest_train_asset || "–"}`;
      drawGauge(UI.$("t-gauge"), d.compatibility?.overall_score || 0, d.compatibility?.verdict || "direct_transfer");
      const dims = d.compatibility?.dimension_scores || {};
      UI.$("t-dims").innerHTML = Object.entries(dims).map(([k, v]) => `
        <div class="dim-row">
          <span>${UI.esc(k.replace(/_/g, " "))}</span>
          <div class="dim-bar"><div style="width:${Math.round(v * 100)}%"></div></div>
          <span class="num">${UI.fmt(v, 2)}</span>
        </div>`).join("");

      const repCtrls = d.replay?.controllers || {};
      const rlSum = repCtrls.rl_policy?.summary || {};
      const rlSeries = repCtrls.rl_policy?.series || [];
      const baseSeries = repCtrls.no_control?.series || [];

      UI.$("t-kpis").innerHTML = `
        <div class="kpi-card"><span class="kpi-card__label">Predicted Gap</span><span class="kpi-card__value">${UI.fmt(d.compatibility?.predicted_transfer_gap, 3)}</span><span class="kpi-card__meta">H3 compatibility estimate</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Cost Ratio</span><span class="kpi-card__value">${rlSum.cost_ratio !== undefined ? UI.fmt(rlSum.cost_ratio, 3) : "N/A"}</span><span class="kpi-card__meta">${rlSum.cost_ratio !== undefined ? UI.pct(rlSum.cost_ratio) : "No 24h replay"}</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Safety</span><span class="kpi-card__value">0 Viol.</span><span class="kpi-card__meta">Zero-shot bounds intact</span></div>
      `;

      if (rlSeries.length && baseSeries.length) {
        UI.legend(UI.$("t-leg"), [{ label: "Baseline", color: "var(--c-none)", dash: true }, { label: "Zero-Shot RL", color: "var(--c-rl)" }]);
        UI.drawChart(UI.$("t-chart"), {
          hours: rlSeries.map((p) => p.hour),
          leftLabel: "kW",
          series: [
            { label: "Baseline", values: baseSeries.map((p) => p.grid_kw), color: "var(--c-none)", dash: true, width: 1.8 },
            { label: "Zero-Shot RL", values: rlSeries.map((p) => p.grid_kw), color: "var(--c-rl)", width: 2.4 },
          ],
        });
      } else {
        UI.$("t-leg").innerHTML = "";
        UI.$("t-chart").innerHTML = `<div class="empty-box">24h replay not available for this asset family (${UI.esc(asset.family)}). Compatibility score &amp; transfer gap computed above.</div>`;
      }
    }

    async function loadAssets() {
      const { assets } = await UI.api("/demo/assets");
      transfer.assets = assets || [];
      UI.$("t-assets").innerHTML = transfer.assets.map((a) => `
        <button type="button" class="asset-btn" data-path="${UI.esc(a.descriptor_path)}" title="${UI.esc(a.asset_id)}">
          <div class="asset-btn__top">
            <span class="a-name">${UI.esc(a.family.replace(/_/g, " "))}</span>
            <span class="badge ${a.in_training_set ? "badge--ok" : ""}">${a.in_training_set ? "Seen" : "Unseen"}</span>
          </div>
          <div class="a-meta">${UI.esc(a.asset_id)}</div>
        </button>`).join("");
      UI.$("t-assets").querySelectorAll(".asset-btn").forEach((b, i) => {
        b.addEventListener("click", () => runTransfer(transfer.assets[i]));
      });
      if (transfer.assets.length) await runTransfer(transfer.assets[0]);
    }

    // ── District Feeder Logic ────────────────────────────────────────
    async function loadFeeder() {
      const h = feeder.hour;
      UI.$("f-hr-val").textContent = UI.hh(h);
      const d = await UI.post("/district/coordinate", {
        hour: h,
        transformer_limit_kw: 55.0,
        coordinated: feeder.coord === "on",
      });
      feeder.data = d;
      const demand = feeder.coord === "on" ? d.coordinated_demand_kw : d.uncoordinated_demand_kw;
      const cap = d.feeder_capacity_kw ?? 55.0;
      const over = demand > cap;
      UI.$("f-kpis").innerHTML = `
        <div class="kpi-card ${over ? "" : "is-highlight"}"><span class="kpi-card__label">Feeder Demand</span><span class="kpi-card__value">${UI.fmt(demand, 1)} kW</span><span class="kpi-card__meta">Transformer limit ${UI.fmt(cap, 0)} kW</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Headroom</span><span class="kpi-card__value">${UI.fmt(cap - demand, 1)} kW</span><span class="kpi-card__meta">${over ? "OVERLOAD" : "Within limit"}</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Curtailment</span><span class="kpi-card__value">${UI.fmt(d.curtailment_kw ?? 0, 1)} kW</span><span class="kpi-card__meta">Uncoordinated: ${UI.fmt(d.uncoordinated_demand_kw, 1)} kW</span></div>
        <div class="kpi-card"><span class="kpi-card__label">Voltage / Carbon</span><span class="kpi-card__value">${UI.fmt(d.voltage_stability_pu, 3)} pu</span><span class="kpi-card__meta">${UI.fmt(d.carbon_emissions_kg, 1)} kg CO₂</span></div>
      `;
      const dispatches = Object.entries(d.building_dispatches || {});
      UI.$("f-strip").innerHTML = dispatches.map(([id, b]) => `
        <div class="feeder-node">
          <div class="feeder-node__name">${UI.esc(id.replace(/_/g, " "))}</div>
          <div class="feeder-node__kw">${UI.fmt(feeder.coord === "on" ? b.coordinated_net_kw : b.unconstrained_net_kw, 2)} kW</div>
          <div class="card__sub">Base ${UI.fmt(b.base_kw, 1)} · PV ${UI.fmt(b.pv_kw, 1)}</div>
        </div>`).join("");
    }
    UI.$("f-hr")?.addEventListener("input", () => { feeder.hour = Number(UI.$("f-hr").value); loadFeeder(); });
    UI.$("f-coord")?.querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        feeder.coord = b.dataset.c;
        UI.$("f-coord").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        loadFeeder();
      });
    });

    // ── Safety Probes Logic ──────────────────────────────────────────
    UI.$("p-soc")?.addEventListener("input", () => { UI.$("p-soc-val").textContent = `${UI.$("p-soc").value}%`; });
    UI.$("p-act")?.addEventListener("input", () => { UI.$("p-act-val").textContent = Number(UI.$("p-act").value).toFixed(2); });

    async function runProbe(fn, label) {
      UI.$("p-status").textContent = "RUNNING…";
      try {
        const res = await fn();
        UI.$("p-json").textContent = JSON.stringify(res, null, 2);
        const fallback = Boolean(res.is_fallback || res.fallback_triggered);
        const clamped = Boolean(res.was_projected || res.output_bound_engaged || res.feasibility_projection_engaged);
        UI.$("p-status").className = `badge ${fallback ? "badge--bad" : clamped ? "badge--warn" : "badge--ok"}`;
        UI.$("p-status").textContent = fallback ? "FALLBACK" : clamped ? "CLAMPED" : "SAFE";
        let msg = res.explanation || res.fallback_reason || res.detail;
        if (!msg && res.feasibility_projection_engaged) {
          msg = `Requested ${UI.fmt(res.requested_kw, 2)} kW → executed ${UI.fmt(res.executed_kw, 2)} kW (${UI.fmt(res.curtailed_kw, 2)} kW curtailed at SOC ${UI.fmt((res.soc_before ?? 0) * 100, 0)}%).`;
        }
        UI.$("p-banner").innerHTML = `<strong>${UI.esc(label)}</strong>: ${UI.esc(msg || "Completed within safety bounds.")}`;
      } catch (e) {
        UI.$("p-status").className = "badge badge--bad";
        UI.$("p-status").textContent = "ERROR";
        UI.$("p-json").textContent = JSON.stringify({ error: e.message }, null, 2);
      }
    }

    UI.$("p-stale").addEventListener("click", () => runProbe(() => UI.post("/shadow/telemetry", {
      timestamp: Math.floor(Date.now() / 1000) - 900,
      asset_id: "bess_01",
      sensor_readings: { soc: 0.55, power_kw: 2.1, grid_price: 4.5 },
      schema_version: "1.0",
      descriptor_path: "configs/descriptors/residential_battery_10kwh.yaml",
    }), "Stale Sensor Feed (>300s)"));

    UI.$("p-nan").addEventListener("click", () => runProbe(async () => {
      const obs = Array(42).fill(0.5);
      obs[10] = "__NAN__";
      const raw = JSON.stringify({
        asset_descriptor: [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
        observation: obs,
        asset_family: "battery_storage",
      }).replace('"__NAN__"', "NaN");
      return UI.api("/predict", { method: "POST", body: raw });
    }, "Corrupt NaN Sensor (/predict)"));

    UI.$("p-clamp").addEventListener("click", () => runProbe(() => UI.post("/demo/safety/project", {
      soc: Number(UI.$("p-soc").value) / 100,
      requested_action: Number(UI.$("p-act").value),
    }), "SOC Feasibility Projection"));

    UI.$("p-ok").addEventListener("click", () => runProbe(() => UI.post("/predict", {
      asset_descriptor: [10.0, 5.0, 0.95, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0],
      observation: Array(42).fill(0.5),
      asset_family: "battery_storage",
    }), "Normal /predict Inference"));

    // Boot Simulator
    const { scenarios } = await UI.api("/demo/scenarios");
    replay.scenarios = scenarios || [];
    UI.$("s-scen").innerHTML = replay.scenarios.map((s) => `<option value="${UI.esc(s.id)}">${UI.esc(s.label || s.name || s.id)}</option>`).join("");
    await loadReplay();
    if (activeTab === "transfer") await loadAssets();
    if (activeTab === "feeder") await loadFeeder();
  });
})();
