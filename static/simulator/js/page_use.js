/*
 * Page 3: Model Usage, Simulation & Safety Guardrails
 * Connected to real APIs: /demo/replay, /demo/transfer, /predict, /shadow/telemetry,
 * /demo/safety/project, and /district/coordinate.
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  const CTRL = {
    no_control: { label: "No control", color: "var(--c-none)", dash: true },
    tou_rbc: { label: "Price rule", color: "var(--c-rbc)" },
    rl_policy: { label: "Trained model", color: "var(--c-rl)" },
    plug_and_charge: { label: "Plug-and-charge", color: "var(--c-none)", dash: true },
  };

  const VERDICT = {
    direct_transfer: { label: "Works as-is", color: "var(--good)" },
    adapter_based_transfer: { label: "May need scaling", color: "var(--amber-ink)" },
    few_shot_adaptation: { label: "Needs fine-tuning", color: "var(--warn)" },
    rejected: { label: "Not suitable", color: "var(--bad)" },
  };

  const FIT_DIMS = {
    observation: "Input readings",
    action_space: "Available actions",
    dynamics: "Asset behavior",
    constraints: "Safety limits",
    timescale: "Response time",
  };

  const BUILDINGS = [
    { id: "bldg_residential_01", label: "Homes + battery" },
    { id: "bldg_commercial_02", label: "Office + 50 kW chiller" },
    { id: "bldg_ev_depot_03", label: "EV depot" },
  ];

  function contiguous(list) {
    const out = [];
    list.forEach((h) => {
      const last = out[out.length - 1];
      if (last && h === last[1] + 1) last[1] = h;
      else out.push([h, h]);
    });
    return out;
  }

  function drawGauge(container, score, verdict) {
    if (!container) return;
    const W = 200, H = 130, cx = 100, cy = 110, R = 82;
    const svg = UI.svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const pt = (v, r) => {
      const a = Math.PI * (1 - v);
      return [cx + r * Math.cos(a), cy - r * Math.sin(a)];
    };
    const arc = (a, b, opacity) => {
      const [x0, y0] = pt(a, R), [x1, y1] = pt(b, R);
      UI.svgEl("path", { d: `M${x0},${y0} A${R},${R} 0 0 1 ${x1},${y1}`, stroke: "var(--ink)", "stroke-width": 9, fill: "none", opacity }, svg);
    };
    arc(0, 0.395, 0.12);
    arc(0.405, 0.545, 0.30);
    arc(0.555, 0.745, 0.55);
    arc(0.755, 1.0, 0.92);
    const [nx, ny] = pt(Math.max(0, Math.min(1, score)), R - 18);
    UI.svgEl("line", { x1: cx, y1: cy, x2: nx, y2: ny, stroke: "var(--ink)", "stroke-width": 3, "stroke-linecap": "round" }, svg);
    UI.svgEl("circle", { cx, cy, r: 4.5, fill: "var(--ink)" }, svg);
    const v = VERDICT[verdict] || { label: verdict, color: "var(--ink)" };
    UI.svgEl("text", { x: cx, y: cy - 24, "text-anchor": "middle", "font-size": 24, "font-weight": 700, fill: "var(--ink)" }, svg).textContent = UI.fmt(score, 2);
    UI.svgEl("text", { x: cx, y: H - 2, "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: v.color }, svg).textContent = v.label;
    container.replaceChildren(svg);
  }

  UI.registerPage("use", async (root) => {
    let activeTab = "replay";
    let replayTimer = null;
    let feederTimer = null;
    const replayState = { scenarios: [], data: null, hour: 23, focus: "rl_policy" };
    const transferState = { assets: [], data: null };
    const feederState = { data: null, hour: 18, coord: "on" };

    const setStep = (idx) => {
      root.querySelectorAll(".step-pill").forEach((el, i) => el.classList.toggle("is-active", i + 1 === idx));
    };

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Model Usage & Sandboxed Simulation</p>
          <h1 class="page-header__title">Execute Controller, Test Transfer & Inspect Safety</h1>
          <p class="page-header__sub">Step through 24h asset replays, test zero-shot transfer on unseen equipment, run live <code>/predict</code> inferences, and verify fail-closed safety limits.</p>
        </div>
      </div>

      <div class="stepper" aria-label="Model execution workflow">
        <div class="step-pill is-active"><span class="step-pill__num">1</span><div><div class="step-pill__title">Choose Mode & Asset</div><div class="step-pill__desc">Replay, Transfer, Predict, or Feeder</div></div></div>
        <div class="step-pill"><span class="step-pill__num">2</span><div><div class="step-pill__title">Configure Inputs</div><div class="step-pill__desc">SOC, tariff day, or asset sizing</div></div></div>
        <div class="step-pill"><span class="step-pill__num">3</span><div><div class="step-pill__title">Execute & Project</div><div class="step-pill__desc">RL policy + safety bounds enforced</div></div></div>
        <div class="step-pill"><span class="step-pill__num">4</span><div><div class="step-pill__title">Interpret Outputs</div><div class="step-pill__desc">Cost, peak, safety & latency</div></div></div>
      </div>

      <div class="subtabs" role="tablist">
        <button class="subtab is-active" type="button" data-tab="replay">24h Asset Replay</button>
        <button class="subtab" type="button" data-tab="transfer">Zero-Shot Transfer</button>
        <button class="subtab" type="button" data-tab="predict">Live /predict & Safety Probes</button>
        <button class="subtab" type="button" data-tab="feeder">District Feeder</button>
      </div>

      <!-- TAB 1: REPLAY -->
      <section id="use-tab-replay">
        <form class="controls-bar" onsubmit="return false">
          <div class="field">
            <label for="u-scen">Sample Day (Synthetic)</label>
            <select id="u-scen"></select>
          </div>
          <div class="field">
            <label for="u-soc">Starting Battery SOC <span id="u-soc-val">50%</span></label>
            <input id="u-soc" type="range" min="10" max="95" step="5" value="50" />
          </div>
          <div class="field">
            <label>Focus Controller</label>
            <div class="segmented" id="u-focus">
              <button type="button" data-ctrl="no_control">No control</button>
              <button type="button" data-ctrl="tou_rbc">Price rule</button>
              <button type="button" data-ctrl="rl_policy" class="on">Trained model</button>
            </div>
          </div>
          <div style="display:flex; gap:8px; align-items:center; margin-left:auto;">
            <select id="u-speed" style="height:36px; border:1px solid var(--border-strong); border-radius:6px; padding:0 8px;">
              <option value="700">Slow</option>
              <option value="320" selected>Normal</option>
              <option value="120">Fast</option>
            </select>
            <button class="btn btn--primary" type="button" id="u-play">Play 24h</button>
            <button class="btn btn--ghost" type="button" id="u-reset">Reset</button>
            <span class="mono" id="u-clock" style="min-width:54px; text-align:right; font-weight:700;">23:00</span>
          </div>
        </form>
        <p class="card__sub" id="u-scen-desc" style="margin-bottom:12px;"></p>

        <div class="grid-2" style="margin-bottom:16px;">
          <div class="card">
            <div class="card__head"><h3 class="card__title">Tariff & Battery Action</h3><div class="legend" id="u-leg-act"></div></div>
            <div class="chart" id="u-ch-act"></div>
          </div>
          <div class="card">
            <div class="card__head"><h3 class="card__title">Power Drawn from Grid</h3><div class="legend" id="u-leg-grid"></div></div>
            <div class="chart" id="u-ch-grid"></div>
          </div>
          <div class="card">
            <div class="card__head"><h3 class="card__title">Battery State of Charge (%)</h3><div class="legend" id="u-leg-soc"></div></div>
            <div class="chart" id="u-ch-soc"></div>
          </div>
          <div class="card">
            <div class="card__head"><h3 class="card__title">24h Performance Scorecard</h3><span class="mono" id="u-score-hr">full day</span></div>
            <div class="table-wrap"><table class="score" id="u-score-tbl"></table></div>
            <p class="card__sub" id="u-replay-note" style="margin-top:10px;"></p>
          </div>
        </div>
      </section>

      <!-- TAB 2: TRANSFER -->
      <section id="use-tab-transfer" hidden>
        <div class="transfer-grid">
          <div class="card">
            <h3 class="card__title" style="margin-bottom:8px;">Select Energy Asset</h3>
            <div id="u-asset-list" class="asset-list"><div class="empty-box">Loading assets…</div></div>
            <div style="margin-top:14px; padding-top:12px; border-top:1px solid var(--border); display:grid; gap:8px;">
              <span class="mono" style="font-size:0.7rem; color:var(--ink-mute);">CUSTOM UNSEEN VARIANT</span>
              <select id="u-var-base" style="height:34px; border:1px solid var(--border-strong); border-radius:6px; padding:0 8px;"></select>
              <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px;">
                <div class="field" style="min-width:0;"><label>Cap kWh</label><input id="u-var-cap" type="number" min="1" step="0.5" value="40" /></div>
                <div class="field" style="min-width:0;"><label>Power kW</label><input id="u-var-pow" type="number" min="0.5" step="0.5" value="11" /></div>
              </div>
              <button class="btn btn--primary btn--sm" type="button" id="u-var-btn">Evaluate Zero-Shot Variant</button>
            </div>
          </div>

          <div class="card">
            <div class="card__head">
              <h3 class="card__title" id="u-tr-title">Select an asset</h3>
              <span class="badge" id="u-tr-badge"></span>
            </div>
            <div class="compat-box">
              <div id="u-tr-gauge"></div>
              <div class="dims" id="u-tr-dims"></div>
            </div>
            <p class="card__sub" id="u-tr-note" style="margin-bottom:14px;"></p>
            <div class="card__head">
              <h3 class="card__title" id="u-tr-ch-title">Zero-shot replay</h3>
              <div class="legend" id="u-tr-leg"></div>
            </div>
            <div class="chart" id="u-tr-chart"></div>
            <div class="table-wrap" style="margin-top:12px;"><table class="score" id="u-tr-tbl"></table></div>
          </div>
        </div>
      </section>

      <!-- TAB 3: LIVE /PREDICT & SAFETY PROBES -->
      <section id="use-tab-predict" hidden>
        <div class="grid-asymmetric">
          <div class="card">
            <div class="card__head">
              <div>
                <h2 class="card__title">Live Policy Inference (<code>POST /predict</code>)</h2>
                <p class="card__sub">Send real observation vectors to the serving policy and inspect safety-projected output & latency.</p>
              </div>
              <span class="badge badge--ok">Safety Filter Active</span>
            </div>
            <form id="u-pred-form" class="controls-bar">
              <div class="field">
                <label for="u-p-fam">Asset Family</label>
                <select id="u-p-fam">
                  <option value="battery_storage">Battery Storage (10 kWh / 5 kW)</option>
                  <option value="ev_charging">EV Charger (60 kWh / 7 kW)</option>
                  <option value="thermal_storage">Thermal Storage (25 kWh / 50 kW)</option>
                </select>
              </div>
              <div class="field">
                <label for="u-p-soc">Current SOC <span id="u-p-soc-lbl">50%</span></label>
                <input id="u-p-soc" type="range" min="5" max="98" value="50" />
              </div>
              <div class="field" style="min-width:110px;">
                <label for="u-p-price">Price ($/kWh)</label>
                <input id="u-p-price" type="number" step="0.01" min="0" max="2" value="0.28" />
              </div>
              <div class="field" style="min-width:110px;">
                <label for="u-p-load">Load (kW)</label>
                <input id="u-p-load" type="number" step="0.1" min="0" max="50" value="3.2" />
              </div>
              <button class="btn btn--primary" type="submit" id="u-pred-btn">Execute /predict</button>
            </form>
            <div id="u-pred-out" class="empty-box">Configure inputs above and click <strong>Execute /predict</strong> to run live inference.</div>
          </div>

          <div class="card">
            <div class="card__head">
              <div>
                <h2 class="card__title">Fail-Closed & Safety Limit Probes</h2>
                <p class="card__sub">Verify sensor corruption handling, stale telemetry fallback, and SOC feasibility clamping</p>
              </div>
            </div>
            <div class="stack-16" style="gap:10px;">
              <button class="btn btn--ghost" type="button" id="u-nan-btn" style="justify-content:space-between;">
                <span>Inject Corrupted Sensor (NaN) → /predict</span><span class="badge badge--bad">NaN</span>
              </button>
              <button class="btn btn--ghost" type="button" id="u-stale-btn" style="justify-content:space-between;">
                <span>Send Stale Telemetry (420s old) → /shadow/telemetry</span><span class="badge badge--warn">420s</span>
              </button>
              <div style="border-top:1px solid var(--border); padding-top:10px; display:grid; gap:8px;">
                <div style="display:flex; justify-content:space-between; font-size:0.8rem;">
                  <span>Probe Battery SOC: <strong id="u-pr-soc-v">93%</strong></span>
                  <input id="u-pr-soc" type="range" min="10" max="95" value="93" style="width:130px;" />
                </div>
                <div style="display:flex; justify-content:space-between; font-size:0.8rem;">
                  <span>Requested Action: <strong id="u-pr-act-v">+3.00</strong></span>
                  <input id="u-pr-act" type="range" min="-3" max="3" step="0.25" value="3" style="width:130px;" />
                </div>
                <button class="btn btn--primary btn--sm" type="button" id="u-pr-btn">Test 2-Layer Safety Limit</button>
                <div id="u-pr-out" style="font-size:0.82rem;"></div>
              </div>
              <ul class="event-feed" id="u-probe-log" style="max-height:180px; overflow:auto;"></ul>
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 4: DISTRICT FEEDER -->
      <section id="use-tab-feeder" hidden>
        <div class="controls-bar">
          <div class="field">
            <label for="u-fd-demand">Building Demand</label>
            <select id="u-fd-demand">
              <option value="normal">Typical day</option>
              <option value="surge" selected>High evening demand</option>
            </select>
          </div>
          <div class="field">
            <label for="u-fd-cap">Feeder Limit <span id="u-fd-cap-v">55 kW</span></label>
            <input id="u-fd-cap" type="range" min="30" max="90" step="5" value="55" />
          </div>
          <div class="field">
            <label>Coordinator</label>
            <div class="segmented" id="u-fd-coord">
              <button type="button" data-c="off">Off</button>
              <button type="button" data-c="on" class="on">On</button>
            </div>
          </div>
          <div style="display:flex; gap:10px; align-items:center; margin-left:auto;">
            <input id="u-fd-hr" type="range" min="0" max="23" value="18" style="width:140px;" />
            <button class="btn btn--primary btn--sm" type="button" id="u-fd-play">Play</button>
            <span class="mono" id="u-fd-clk" style="font-weight:700;">18:00</span>
          </div>
        </div>
        <div class="grid-2">
          <div class="card"><div id="u-fd-schem"></div></div>
          <div class="card">
            <div class="card__head"><h3 class="card__title">24h Feeder Demand vs Limit</h3><div class="legend" id="u-fd-leg"></div></div>
            <div class="chart" id="u-fd-chart"></div>
          </div>
        </div>
      </section>
    `;

    // Tab switching
    const switchTab = async (tab) => {
      activeTab = tab;
      root.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("is-active", b.dataset.tab === tab));
      ["replay", "transfer", "predict", "feeder"].forEach((t) => {
        UI.$(`use-tab-${t}`).hidden = t !== tab;
      });
      setStep(2);
      if (tab === "transfer" && !transferState.assets.length) await loadAssets();
      if (tab === "feeder" && !feederState.data) await loadFeeder();
      if (tab === "replay") renderReplay();
      if (tab === "transfer" && transferState.data) renderTransfer();
      if (tab === "feeder" && feederState.data) renderFeeder();
    };
    root.querySelectorAll(".subtab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

    // ── Replay Logic ──
    const renderReplay = () => {
      const d = replayState.data;
      if (!d) return;
      const hours = d.scenario.price.map((_, i) => i);
      const H = replayState.hour;
      const showUpto = H < 0 ? -1 : H;
      UI.$("u-clock").textContent = H < 0 ? "Ready" : UI.hh(H);
      const ctrls = Object.keys(d.controllers);
      const peakHours = hours.filter((h) => d.scenario.price[h] >= Math.max(...d.scenario.price) - 1e-9);
      const bands = contiguous(peakHours).map(([a, b]) => ({ from: a, to: b, color: "var(--bad)", opacity: 0.08 }));
      const focus = d.controllers[replayState.focus] ? replayState.focus : ctrls[ctrls.length - 1];
      const fSeries = d.controllers[focus].series;
      const kwMax = d.asset.power_limit * 1.1;

      UI.drawChart(UI.$("u-ch-act"), {
        hours,
        bands,
        playhead: H,
        yRange: [-kwMax, kwMax],
        leftLabel: "battery kW",
        rightLabel: "$/kWh",
        series: [
          { values: fSeries.map((r) => r.battery_kw), type: "bar", upto: showUpto, color: (v) => (v >= 0 ? "var(--good)" : "var(--c-rbc)") },
          { values: d.scenario.price, type: "step", axis: "right", color: "var(--c-price)", width: 2 },
        ],
        y2Range: [0, Math.max(...d.scenario.price) * 1.25],
      });
      UI.legend(UI.$("u-leg-act"), [
        { label: "Tariff", color: "var(--c-price)" },
        { label: `Charge (${CTRL[focus].label})`, color: "var(--good)", box: true },
        { label: "Discharge", color: "var(--c-rbc)", box: true },
      ]);

      const gridVals = ctrls.flatMap((c) => d.controllers[c].series.map((r) => r.grid_kw));
      UI.drawChart(UI.$("u-ch-grid"), {
        hours,
        bands,
        playhead: H,
        leftLabel: "grid kW",
        yRange: UI.niceRange(gridVals, 0.12, true),
        series: ctrls.map((c) => ({
          values: d.controllers[c].series.map((r) => r.grid_kw),
          color: CTRL[c].color,
          dash: CTRL[c].dash,
          upto: showUpto,
          dots: true,
          width: c === "rl_policy" ? 2.6 : 1.9,
        })),
      });
      UI.legend(UI.$("u-leg-grid"), ctrls.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));

      UI.drawChart(UI.$("u-ch-soc"), {
        hours,
        playhead: H,
        leftLabel: "Battery %",
        yRange: [0, 100],
        yFmt: (v) => v.toFixed(0),
        series: ctrls.map((c) => ({
          values: d.controllers[c].series.map((r) => r.soc * 100),
          color: CTRL[c].color,
          dash: CTRL[c].dash,
          upto: showUpto,
          dots: true,
        })),
        refs: [
          { y: 95, color: "var(--ink-mute)", label: "Max 95%" },
          { y: 10, color: "var(--ink-mute)", label: "Min 10%" },
        ],
      });
      UI.legend(UI.$("u-leg-soc"), ctrls.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));

      UI.$("u-score-hr").textContent = showUpto < 0 ? "press Play" : showUpto >= 23 ? "full day" : `through ${UI.hh(showUpto)}`;
      const agg = {};
      for (const [c, v] of Object.entries(d.controllers)) {
        const rows = v.series.slice(0, showUpto + 1);
        agg[c] = {
          cost: rows.reduce((a, r) => a + r.cost_usd, 0),
          peak: rows.length ? Math.max(...rows.map((r) => r.grid_kw)) : 0,
          proj: rows.filter((r) => r.projected).length,
        };
      }
      const base = agg.no_control;
      let tbl = `<tr><th>Controller</th><th class="num">Cost</th><th class="num">vs Ref</th><th class="num">Peak kW</th><th class="num">Projected</th></tr>`;
      for (const [c, a] of Object.entries(agg)) {
        const r = showUpto >= 0 && base.cost ? a.cost / base.cost : null;
        const cls = r === null || Math.abs(r - 1) < 1e-6 ? "" : r < 1 ? "good" : "bad";
        tbl += `<tr><td>${CTRL[c].label}</td><td class="num">$${UI.fmt(a.cost, 2)}</td><td class="num ${cls}">${r === null ? "–" : UI.pct(r)}</td><td class="num">${UI.fmt(a.peak, 2)}</td><td class="num">${showUpto < 0 ? "–" : a.proj}</td></tr>`;
      }
      UI.$("u-score-tbl").innerHTML = tbl;
    };

    const runReplay = async () => {
      clearInterval(replayTimer);
      replayTimer = null;
      UI.$("u-play").textContent = "Play 24h";
      setStep(3);
      const scenario_id = UI.$("u-scen").value;
      const initial_soc = Number(UI.$("u-soc").value) / 100;
      const sc = replayState.scenarios.find((s) => s.id === scenario_id);
      UI.$("u-scen-desc").textContent = sc ? `${sc.description} (Deterministic synthetic inputs)` : "";
      try {
        replayState.data = await UI.post("/demo/replay", { scenario_id, initial_soc });
        replayState.hour = 23;
        setStep(4);
        UI.$("u-replay-note").textContent = `Simulated 24h BatteryStorageEnv (${replayState.data.asset.capacity} kWh, ${replayState.data.asset.power_limit} kW) using model ${replayState.data.model?.model_id || "none"}.`;
        renderReplay();
      } catch (e) {
        UI.toast(e.message);
      }
    };

    UI.$("u-scen").addEventListener("change", runReplay);
    UI.$("u-soc").addEventListener("input", () => (UI.$("u-soc-val").textContent = `${UI.$("u-soc").value}%`));
    UI.$("u-soc").addEventListener("change", runReplay);
    UI.$("u-focus").querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        replayState.focus = b.dataset.ctrl;
        UI.$("u-focus").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderReplay();
      })
    );
    UI.$("u-play").addEventListener("click", () => {
      if (!replayState.data) return;
      if (replayTimer) {
        clearInterval(replayTimer);
        replayTimer = null;
        UI.$("u-play").textContent = "Play 24h";
        return;
      }
      if (replayState.hour >= 23) replayState.hour = -1;
      UI.$("u-play").textContent = "Pause";
      replayTimer = setInterval(() => {
        if (!UI.$("u-ch-act")) { clearInterval(replayTimer); replayTimer = null; return; }
        replayState.hour += 1;
        renderReplay();
        if (replayState.hour >= 23) {
          clearInterval(replayTimer);
          replayTimer = null;
          UI.$("u-play").textContent = "Replay 24h";
        }
      }, Number(UI.$("u-speed").value));
    });
    UI.$("u-reset").addEventListener("click", () => {
      clearInterval(replayTimer);
      replayTimer = null;
      replayState.hour = -1;
      UI.$("u-play").textContent = "Play 24h";
      renderReplay();
    });

    // ── Transfer Logic ──
    const renderTransfer = () => {
      const t = transferState.data;
      if (!t) return;
      UI.$("u-tr-title").textContent = t.asset.asset_id.replaceAll("_", " ");
      const badge = UI.$("u-tr-badge");
      badge.textContent = t.in_training_set ? "Used in training" : "Unseen asset · 0 fine-tuning steps";
      badge.className = `badge ${t.in_training_set ? "badge--ok" : "badge--amber"}`;
      drawGauge(UI.$("u-tr-gauge"), t.compatibility.overall_score, t.compatibility.verdict);
      UI.$("u-tr-dims").innerHTML = Object.entries(t.compatibility.dimension_scores)
        .map(([k, v]) => `<div class="dim-row"><span>${FIT_DIMS[k] || k}</span><div class="dim-bar"><div style="width:${Math.round(Math.max(0, Math.min(1, v)) * 100)}%"></div></div><span class="num">${UI.fmt(v, 2)}</span></div>`)
        .join("");
      UI.$("u-tr-note").textContent = `Nearest training asset: ${t.compatibility.nearest_train_asset}. Predicted transfer gap: ${UI.fmt(t.compatibility.predicted_transfer_gap, 3)}. ${(t.compatibility.warnings || []).slice(0, 2).join(" ")}`;

      const ch = UI.$("u-tr-chart");
      if (t.replay_kind === "ev") {
        const r = t.replay;
        const ctrls = Object.keys(r.controllers);
        const hours = r.controllers[ctrls[0]].series.map((x) => x.hour);
        UI.$("u-tr-ch-title").textContent = `Overnight EV Session (${UI.hh(r.session.arrival_hour)} → ${UI.hh(r.session.departure_hour)})`;
        UI.drawChart(ch, {
          hours,
          yRange: [0, 100],
          leftLabel: "SOC %",
          yFmt: (v) => v.toFixed(0),
          series: ctrls.map((c) => ({ values: r.controllers[c].series.map((x) => x.soc * 100), color: CTRL[c].color, dash: CTRL[c].dash, dots: true })),
          refs: [{ y: r.session.target_soc * 100, color: "var(--good)", label: `Target ${Math.round(r.session.target_soc * 100)}%` }],
        });
        UI.legend(UI.$("u-tr-leg"), ctrls.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));
        UI.$("u-tr-tbl").innerHTML =
          `<tr><th>Controller</th><th class="num">Final SOC</th><th class="num">Unserved kWh</th><th class="num">Cost</th><th class="num">Peak kW</th></tr>` +
          ctrls
            .map((c) => {
              const s = r.controllers[c].summary;
              return `<tr><td>${CTRL[c].label}</td><td class="num">${UI.fmt(s.final_soc * 100, 0)}%</td><td class="num ${s.unserved_energy_kwh > 0 ? "bad" : "good"}">${UI.fmt(s.unserved_energy_kwh, 1)}</td><td class="num">$${UI.fmt(s.total_cost_usd, 2)}</td><td class="num">${UI.fmt(s.peak_charge_kw, 1)}</td></tr>`;
            })
            .join("");
      } else if (t.replay_kind === "storage") {
        const r = t.replay;
        const ctrls = Object.keys(r.controllers);
        const hours = r.scenario.price.map((_, i) => i);
        UI.$("u-tr-ch-title").textContent = `Zero-Shot Grid Import (${r.scenario.label})`;
        UI.drawChart(ch, {
          hours,
          leftLabel: "grid kW",
          yRange: UI.niceRange(ctrls.flatMap((c) => r.controllers[c].series.map((x) => x.grid_kw)), 0.12, true),
          series: ctrls.map((c) => ({ values: r.controllers[c].series.map((x) => x.grid_kw), color: CTRL[c].color, dash: CTRL[c].dash })),
        });
        UI.legend(UI.$("u-tr-leg"), ctrls.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));
        UI.$("u-tr-tbl").innerHTML =
          `<tr><th>Controller</th><th class="num">Cost Ratio</th><th class="num">Peak Ratio</th><th class="num">Projected</th></tr>` +
          ctrls
            .map((c) => {
              const s = r.controllers[c].summary;
              return `<tr><td>${CTRL[c].label}</td><td class="num">${UI.fmt(s.cost_ratio, 3)}</td><td class="num">${UI.fmt(s.peak_ratio, 3)}</td><td class="num">${s.projected_steps}</td></tr>`;
            })
            .join("");
      } else {
        UI.$("u-tr-ch-title").textContent = "Compatibility Assessment Only";
        ch.innerHTML = `<div class="empty-box">No 24h simulator for family "${UI.esc(t.asset.family)}"; 5-dimension compatibility shown above.</div>`;
        UI.$("u-tr-leg").innerHTML = "";
        UI.$("u-tr-tbl").innerHTML = "";
      }
    };

    const runTransfer = async (path, overrides = null) => {
      setStep(3);
      UI.$("u-asset-list").querySelectorAll(".asset-btn").forEach((b) => b.classList.toggle("on", !overrides && b.dataset.path === path));
      try {
        transferState.data = await UI.post("/demo/transfer", { descriptor_path: path, overrides, scenario_id: "training_day" });
        setStep(4);
        renderTransfer();
      } catch (e) {
        UI.toast(e.message);
      }
    };

    const loadAssets = async () => {
      try {
        const { assets } = await UI.api("/demo/assets");
        transferState.assets = assets;
        const mk = (a) => `<button type="button" class="asset-btn" data-path="${UI.esc(a.descriptor_path)}"><div class="a-name">${UI.esc(a.asset_id.replaceAll("_", " "))}</div><div class="a-meta">${UI.esc(a.family.replaceAll("_", " "))} · ${a.capacity} kWh · ${a.power_limit} kW</div></button>`;
        UI.$("u-asset-list").innerHTML =
          `<div class="asset-group">Used in training</div>${assets.filter((a) => a.in_training_set).map(mk).join("")}` +
          `<div class="asset-group">Unseen assets</div>${assets.filter((a) => !a.in_training_set).map(mk).join("")}`;
        UI.$("u-asset-list").querySelectorAll(".asset-btn").forEach((b) => b.addEventListener("click", () => runTransfer(b.dataset.path)));
        const rep = assets.filter((a) => a.replay_supported);
        UI.$("u-var-base").innerHTML = rep.map((a) => `<option value="${UI.esc(a.descriptor_path)}">${UI.esc(a.asset_id.replaceAll("_", " "))}</option>`).join("");
        const first = assets.find((a) => !a.in_training_set && a.replay_supported) || assets[0];
        if (first) await runTransfer(first.descriptor_path);
      } catch (e) {
        UI.toast(e.message);
      }
    };

    UI.$("u-var-btn").addEventListener("click", () => {
      const cap = Number(UI.$("u-var-cap").value);
      const pow = Number(UI.$("u-var-pow").value);
      if (!(cap > 0 && pow > 0)) {
        UI.toast("Capacity and power must be positive numbers.");
        return;
      }
      runTransfer(UI.$("u-var-base").value, { capacity: cap, power_limit: pow });
    });

    // ── Live /predict & Probes ──
    const DESCS = {
      battery_storage: [10.0, 5.0, 0.92, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0],
      ev_charging: [60.0, 7.0, 0.90, 0.0, 1.0, 0.85, 8.0, 1.0, 0.0],
      thermal_storage: [25.0, 50.0, 0.95, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    };

    const appendProbeLog = (badgeCls, label, msg) => {
      const li = document.createElement("li");
      li.innerHTML = `<div><span class="badge ${badgeCls}">${UI.esc(label)}</span> <span style="margin-left:6px;">${UI.esc(msg)}</span></div><span class="mono">${new Date().toLocaleTimeString()}</span>`;
      UI.$("u-probe-log").prepend(li);
    };

    UI.$("u-p-soc").addEventListener("input", () => (UI.$("u-p-soc-lbl").textContent = `${UI.$("u-p-soc").value}%`));
    UI.$("u-pred-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      setStep(3);
      const fam = UI.$("u-p-fam").value;
      const soc = Number(UI.$("u-p-soc").value) / 100;
      const price = Number(UI.$("u-p-price").value) || 0.28;
      const load = Number(UI.$("u-p-load").value) || 2.5;
      const obs = new Array(42).fill(0);
      obs.splice(0, 6, soc, price, load, 0, 1, 1);

      const btn = UI.$("u-pred-btn");
      btn.disabled = true;
      btn.textContent = "Running…";
      try {
        const res = await UI.post("/predict", {
          asset_descriptor: DESCS[fam] || DESCS.battery_storage,
          observation: obs,
          asset_family: fam,
          soc,
        });
        setStep(4);
        UI.$("u-pred-out").className = "";
        UI.$("u-pred-out").innerHTML = `
          <div class="kpi-grid" style="margin-bottom:10px;">
            <div class="kpi-card"><span class="kpi-card__label">Raw Policy Action</span><span class="kpi-card__value mono">${UI.esc((res.raw_action || res.action).map((v) => Number(v).toFixed(3)).join(", "))}</span></div>
            <div class="kpi-card is-highlight"><span class="kpi-card__label">Safe Executed Action</span><span class="kpi-card__value mono">${UI.esc(res.action.map((v) => Number(v).toFixed(3)).join(", "))}</span></div>
            <div class="kpi-card"><span class="kpi-card__label">Safety Status</span><span class="kpi-card__value">${res.was_projected ? "PROJECTED" : res.is_safe ? "SAFE" : "FALLBACK"}</span></div>
            <div class="kpi-card"><span class="kpi-card__label">Latency</span><span class="kpi-card__value">${UI.fmt(res.latency_ms, 2)} ms</span></div>
          </div>
          <p class="card__sub"><strong>Explanation:</strong> ${UI.esc(res.explanation)}</p>`;
        appendProbeLog(res.was_projected ? "badge--warn" : "badge--ok", fam, `action=${JSON.stringify(res.action)} (${UI.fmt(res.latency_ms, 1)} ms)`);
      } catch (e) {
        UI.toast(`Predict failed: ${e.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = "Execute /predict";
      }
    });

    UI.$("u-nan-btn").addEventListener("click", async () => {
      const obs = new Array(42).fill(0);
      obs.splice(0, 6, 0.5, 0.28, 3.1, 0, 1, 1);
      const body = `{"observation":[${obs.map((v, i) => (i === 2 ? "NaN" : v)).join(",")}],"asset_descriptor":[${DESCS.battery_storage.join(",")}],"asset_family":"battery_storage"}`;
      try {
        const resp = await fetch("/predict", { method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" }, body });
        const r = await resp.json();
        if (!resp.ok) throw new Error(r.detail || resp.statusText);
        appendProbeLog("badge--bad", "NaN Guard", `${r.explanation} action=${JSON.stringify(r.action)}`);
      } catch (e) {
        appendProbeLog("badge--bad", "Error", e.message);
      }
    });

    UI.$("u-stale-btn").addEventListener("click", async () => {
      try {
        const r = await UI.post("/shadow/telemetry", {
          timestamp: Date.now() / 1000 - 420,
          asset_id: "demo_battery_01",
          sensor_readings: { soc: 0.5, electricity_price: 0.28, power_kw: 3.1 },
        });
        appendProbeLog("badge--warn", "Stale >300s", `${r.fallback_reason || "Accepted"} · action=${JSON.stringify(r.policy_action)}`);
      } catch (e) {
        appendProbeLog("badge--bad", "Error", e.message);
      }
    });

    const syncPr = () => {
      UI.$("u-pr-soc-v").textContent = `${UI.$("u-pr-soc").value}%`;
      const a = Number(UI.$("u-pr-act").value);
      UI.$("u-pr-act-v").textContent = `${a >= 0 ? "+" : ""}${a.toFixed(2)}`;
    };
    UI.$("u-pr-soc").addEventListener("input", syncPr);
    UI.$("u-pr-act").addEventListener("input", syncPr);
    UI.$("u-pr-btn").addEventListener("click", async () => {
      try {
        const r = await UI.post("/demo/safety/project", { soc: Number(UI.$("u-pr-soc").value) / 100, requested_action: Number(UI.$("u-pr-act").value) });
        UI.$("u-pr-out").innerHTML = `<div class="badge ${r.output_bound_engaged || r.feasibility_projection_engaged ? "badge--warn" : "badge--ok"}">Raw ${UI.fmt(r.raw_action, 2)} → Bounded ${UI.fmt(r.bounded_action, 2)} → Executed ${UI.fmt(r.executed_kw, 2)} kW (Curtailed ${UI.fmt(r.curtailed_kw, 2)} kW)</div>`;
        appendProbeLog("badge--amber", "Projection", `raw=${UI.fmt(r.raw_action, 2)} → ${UI.fmt(r.executed_kw, 2)} kW`);
      } catch (e) {
        UI.toast(e.message);
      }
    });

    // ── Feeder Logic ──
    const renderFeeder = () => {
      const d = feederState.data;
      if (!d) return;
      const h = feederState.hour;
      const r = d[h];
      const on = feederState.coord === "on";
      const cap = r.feeder_capacity_kw;
      const total = on ? r.coordinated_demand_kw : r.uncoordinated_demand_kw;
      const overload = total > cap + 1e-6;
      UI.$("u-fd-clk").textContent = UI.hh(h);

      const W = 540, H = 310;
      const svg = UI.svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
      const tx = W / 2, ty = 58;
      const col = overload ? "var(--bad)" : total > cap * 0.85 ? "var(--warn)" : "var(--good)";
      UI.svgEl("rect", { x: tx - 105, y: ty - 40, width: 210, height: 80, rx: 10, fill: "var(--surface-alt)", stroke: col, "stroke-width": 2 }, svg);
      UI.svgEl("text", { x: tx, y: ty - 16, "text-anchor": "middle", "font-size": 11, fill: "var(--ink-mute)" }, svg).textContent = "Neighbourhood Transformer";
      UI.svgEl("text", { x: tx, y: ty + 8, "text-anchor": "middle", "font-size": 21, "font-weight": 700, fill: col }, svg).textContent = `${UI.fmt(total, 1)} kW`;
      UI.svgEl("text", { x: tx, y: ty + 28, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: col }, svg).textContent = overload ? `OVERLOAD (${cap} kW)` : `SAFE (${cap} kW)`;

      BUILDINGS.forEach((b, i) => {
        const bd = r.building_dispatches[b.id] || {};
        const kw = on ? bd.coordinated_net_kw : Math.max(0, bd.unconstrained_net_kw);
        const bx = 95 + i * 175, by = 240;
        UI.svgEl("path", { d: `M${bx},${by - 40} C${bx},${ty + 90} ${tx},${ty + 80} ${tx},${ty + 40}`, stroke: col, "stroke-width": 2.5, fill: "none" }, svg);
        UI.svgEl("rect", { x: bx - 74, y: by - 40, width: 148, height: 76, rx: 8, fill: "var(--surface)", stroke: "var(--border-strong)" }, svg);
        UI.svgEl("text", { x: bx, y: by - 16, "text-anchor": "middle", "font-size": 11, fill: "var(--ink-mute)" }, svg).textContent = b.label;
        UI.svgEl("text", { x: bx, y: by + 10, "text-anchor": "middle", "font-size": 17, "font-weight": 700, fill: "var(--ink)" }, svg).textContent = `${UI.fmt(kw, 1)} kW`;
      });
      UI.$("u-fd-schem").replaceChildren(svg);

      UI.drawChart(UI.$("u-fd-chart"), {
        hours: d.map((x) => x.hour),
        playhead: h,
        leftLabel: "Grid kW",
        yRange: UI.niceRange(d.flatMap((x) => [x.uncoordinated_demand_kw, x.coordinated_demand_kw, cap]), 0.1, true),
        series: [
          { values: d.map((x) => x.uncoordinated_demand_kw), color: "var(--bad)", dash: true, width: on ? 1.5 : 2.5 },
          { values: d.map((x) => x.coordinated_demand_kw), color: "var(--good)", width: on ? 2.5 : 1.5 },
        ],
        refs: [{ y: cap, color: "var(--ink)", label: `limit ${cap} kW` }],
      });
      UI.legend(UI.$("u-fd-leg"), [
        { label: "Without coordinator", color: "var(--bad)", dash: true },
        { label: "With coordinator", color: "var(--good)" },
      ]);
    };

    const loadFeeder = async () => {
      const cap = Number(UI.$("u-fd-cap").value);
      const surge = UI.$("u-fd-demand").value === "surge";
      try {
        feederState.data = await Promise.all(
          Array.from({ length: 24 }, (_, h) => {
            const body = { hour: h, feeder_capacity_kw: cap };
            if (surge && h >= 17 && h <= 21) body.requested_actions = Object.fromEntries(BUILDINGS.map((b) => [b.id, 1.0]));
            return UI.post("/district/coordinate", body);
          })
        );
        renderFeeder();
      } catch (e) {
        UI.toast(e.message);
      }
    };

    UI.$("u-fd-cap").addEventListener("input", () => (UI.$("u-fd-cap-v").textContent = `${UI.$("u-fd-cap").value} kW`));
    UI.$("u-fd-cap").addEventListener("change", loadFeeder);
    UI.$("u-fd-demand").addEventListener("change", loadFeeder);
    UI.$("u-fd-hr").addEventListener("input", () => {
      feederState.hour = Number(UI.$("u-fd-hr").value);
      renderFeeder();
    });
    UI.$("u-fd-coord").querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        feederState.coord = b.dataset.c;
        UI.$("u-fd-coord").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderFeeder();
      })
    );
    UI.$("u-fd-play").addEventListener("click", () => {
      if (feederTimer) {
        clearInterval(feederTimer);
        feederTimer = null;
        UI.$("u-fd-play").textContent = "Play";
        return;
      }
      UI.$("u-fd-play").textContent = "Pause";
      feederTimer = setInterval(() => {
        if (!UI.$("u-fd-chart")) { clearInterval(feederTimer); feederTimer = null; return; }
        feederState.hour = (feederState.hour + 1) % 24;
        UI.$("u-fd-hr").value = feederState.hour;
        renderFeeder();
      }, 650);
    });

    // Boot Replay tab immediately
    try {
      const { scenarios } = await UI.api("/demo/scenarios");
      replayState.scenarios = scenarios;
      UI.$("u-scen").innerHTML = scenarios.map((s) => `<option value="${UI.esc(s.id)}">${UI.esc(s.label)}</option>`).join("");
      UI.$("u-scen").value = "heatwave_peak";
      await runReplay();
    } catch (e) {
      UI.toast(`Could not load simulator scenarios: ${e.message}`);
    }
  });
})();
