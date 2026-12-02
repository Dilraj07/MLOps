/*
 * Page 3: Model Usage & Simulation
 * 3 focused tabs:
 *   1. 24h Asset Replay      -> /demo/scenarios, /demo/replay
 *   2. Plug & Play Transfer  -> /intel/assets, /intel/compatibility, /demo/transfer, /predict
 *   3. District Feeder       -> /district/coordinate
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

  UI.registerPage("use", async (root) => {
    let replayTimer = null;
    let feederTimer = null;
    let pnpTimer = null;

    const replayState = { scenarios: [], data: null, hour: 23, focus: "rl_policy" };
    const feederState = { data: null, hour: 18, coord: "on" };
    const pnpState = {
      assets: [],
      activeIdx: 0,
      plugged: new Set(),
      policyEnabled: true,
      soc: 0.55,
      price: 0.24,
      customVariant: null, // { descriptor_path, label, capacity, power_limit }
      lastResult: null,
      compat: null,
      transfer: null,
      modelId: "generalist_sac",
      selectedModelId: "",
      versions: [],
      selectedHour: 18,
      obsDim: 51,
      tick: 0,
    };

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Model Usage &amp; Simulation</p>
          <h1 class="page-header__title">Run &amp; Test the Energy Controller</h1>
          <p class="page-header__sub">Replay 24h schedules, test zero-shot plug-and-play transfer, and balance a district feeder.</p>
        </div>
      </div>

      <div class="subtabs" role="tablist">
        <button class="subtab is-active" type="button" data-tab="replay">24h Asset Replay</button>
        <button class="subtab" type="button" data-tab="plugplay">Plug &amp; Play Transfer</button>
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
        <p class="card__sub" id="u-scen-desc" style="margin-bottom:8px;"></p>
        <div id="u-verify-banner" style="margin-bottom:12px;"></div>

        <div class="grid-2" style="margin-bottom:16px;">
          <div class="card">
            <div class="card__head"><h3 class="card__title">Tariff &amp; Battery Action</h3><div class="legend" id="u-leg-act"></div></div>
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
            <div id="u-compare-card" style="margin-top:12px;"></div>
          </div>
        </div>
      </section>

      <!-- TAB 2: PLUG & PLAY TRANSFER -->
      <section id="use-tab-plugplay" hidden>
        <div style="padding:10px 14px; margin-bottom:12px; border-radius:8px; background:var(--surface-alt); border:1px solid var(--border); font-size:0.84rem; display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px;">
          <span><strong>What Plug &amp; Play shows:</strong> One generalist RL checkpoint controlling a seen or <em>unseen</em> asset with <strong>0 fine-tuning steps</strong> — verifying 5-dimension compatibility, 24h cost/peak impact, and real-time safety clamping.</span>
          <span class="badge badge--ok">Zero-Shot · 0 Retrain Steps</span>
        </div>
        <div id="pnp-error-banner" hidden style="margin-bottom:12px; padding:10px 14px; border-radius:8px; background:rgba(220,38,38,0.1); border:1px solid rgba(220,38,38,0.35); color:var(--bad); font-size:0.84rem;"></div>
        <form class="controls-bar" onsubmit="return false">
          <div class="field" style="min-width:200px;">
            <label for="pnp-model-sel">1 · Model Checkpoint</label>
            <select id="pnp-model-sel"></select>
          </div>
          <div class="field">
            <label for="pnp-soc">Device SOC <span id="pnp-soc-val">55%</span></label>
            <input id="pnp-soc" type="range" min="5" max="98" step="1" value="55" />
          </div>
          <div class="field">
            <label for="pnp-price">Grid Tariff <span id="pnp-price-val">$0.24</span></label>
            <input id="pnp-price" type="range" min="0.06" max="0.48" step="0.02" value="0.24" />
          </div>
          <div class="field">
            <label>Policy Mode</label>
            <div class="segmented" id="pnp-policy-mode">
              <button type="button" data-pnp-mode="on" class="on">Plug &amp; Play Policy</button>
              <button type="button" data-pnp-mode="off">No Policy (Usual)</button>
            </div>
          </div>
          <div style="display:flex; gap:8px; align-items:center; margin-left:auto; flex-wrap:wrap;">
            <button class="btn btn--ghost" type="button" id="pnp-compat-btn">2 · Check Compatibility</button>
            <button class="btn btn--primary" type="button" id="pnp-dispatch">3 · Run Plug &amp; Play</button>
            <button class="btn btn--ghost" type="button" id="pnp-auto">Auto-Cycle</button>
          </div>
        </form>

        <div class="pnp-stage">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
            <span class="badge badge--good" id="pnp-live-badge">OPTIMIZED (Plug &amp; Play)</span>
            <div class="mono" id="pnp-telemetry-pill" style="font-size:12px; color:rgba(238,242,240,0.85);">Click any device below to plug/unplug or test zero-shot transfer</div>
          </div>
          <div class="pnp-svg-wrap" id="pnp-canvas"></div>
          <div class="pnp-dock" id="pnp-dock"></div>
        </div>

        <form class="controls-bar" style="margin-top:14px;" onsubmit="return false">
          <div class="field" style="min-width:190px;">
            <label for="pnp-var-base">Custom Unseen Variant</label>
            <select id="pnp-var-base"></select>
          </div>
          <div class="field" style="min-width:100px;">
            <label for="pnp-var-cap">Cap (kWh)</label>
            <input id="pnp-var-cap" type="number" min="1" step="0.5" value="40" />
          </div>
          <div class="field" style="min-width:100px;">
            <label for="pnp-var-pow">Power (kW)</label>
            <input id="pnp-var-pow" type="number" min="0.5" step="0.5" value="11" />
          </div>
          <div style="display:flex; gap:8px; align-items:center; margin-left:auto;">
            <button class="btn btn--primary btn--sm" type="button" id="pnp-var-btn">Test Custom Variant</button>
            <button class="btn btn--ghost btn--sm" type="button" id="pnp-var-clear" hidden>Clear Variant</button>
          </div>
        </form>

        <div class="grid-4" style="margin-top:14px;" id="pnp-opt-stats"></div>

        <div class="card" style="margin-top:14px;" id="pnp-compat-card">
          <div class="card__head">
            <div>
              <h3 class="card__title">Step 2 · 5-Dimension Compatibility</h3>
              <p class="card__sub" id="pnp-compat-sub">Select an asset &amp; checkpoint, then check compatibility before zero-shot replay.</p>
            </div>
            <span class="mono" id="pnp-compat-time" style="font-size:0.78rem; color:var(--ink-mute);"></span>
          </div>
          <div id="pnp-compat-body"><div class="empty-box">Click <strong>2 · Check Compatibility</strong> or select an asset.</div></div>
        </div>

        <div class="card" style="margin-top:14px;" id="pnp-replay-card">
          <div class="card__head">
            <div>
              <h3 class="card__title" id="pnp-tr-ch-title">Step 3 &amp; 4 · Zero-Shot 24h Replay &amp; Hourly Explainability</h3>
              <p class="card__sub" id="pnp-tr-note"></p>
            </div>
            <div class="legend" id="pnp-tr-leg"></div>
          </div>
          <div class="chart" id="pnp-tr-chart"></div>
          <div class="table-wrap" style="margin-top:12px;"><table class="score" id="pnp-tr-tbl"></table></div>
          <div id="pnp-explain-panel" style="margin-top:14px; padding-top:12px; border-top:1px solid var(--border);"></div>
        </div>
      </section>

      <!-- TAB 3: DISTRICT FEEDER -->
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

    // ── Tab switching ──────────────────────────────────────────────────
    const switchTab = async (tab) => {
      root.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("is-active", b.dataset.tab === tab));
      ["replay", "plugplay", "feeder"].forEach((t) => {
        UI.$(`use-tab-${t}`).hidden = t !== tab;
      });
      if (tab === "plugplay") await dispatchPlugPlay();
      if (tab === "feeder" && !feederState.data) await loadFeeder();
      if (tab === "replay") renderReplay();
      if (tab === "feeder" && feederState.data) renderFeeder();
    };
    root.querySelectorAll(".subtab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

    // ── Tab 1: Replay Logic ────────────────────────────────────────────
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

      const v = d.verification || {};
      const mInfo = d.model || {};
      const verifyEl = UI.$("u-verify-banner");
      if (verifyEl) {
        const modelWarn = mInfo.available === false
          ? `<div style="margin-top:6px; color:var(--bad);"><strong>Trained model unavailable:</strong> ${UI.esc(mInfo.error || "No compatible 51-dim checkpoint loaded.")}</div>`
          : "";
        verifyEl.innerHTML = `
          <div style="padding:8px 12px; border-radius:8px; background:var(--surface-alt); border:1px solid var(--border); font-size:0.78rem; display:flex; flex-wrap:wrap; justify-content:space-between; gap:8px; align-items:center;">
            <span><strong>Input Parity Verified:</strong> All controllers start at <span class="mono">${Math.round((v.initial_soc ?? d.initial_soc ?? 0.5) * 100)}% SOC</span> with identical tariff, load/PV, and constraints (<span class="mono">${v.capacity_kwh ?? d.asset.capacity} kWh / ${v.power_limit_kw ?? d.asset.power_limit} kW / η=${v.efficiency ?? d.asset.efficiency}</span>).</span>
            <span class="badge ${mInfo.available === false ? "badge--bad" : "badge--ok"}">${mInfo.available === false ? "Model Offline" : `Model: ${UI.esc(mInfo.model_id || "active")}`}</span>
          </div>${modelWarn}`;
      }

      const jumpHour = (h) => {
        clearInterval(replayTimer);
        replayTimer = null;
        UI.$("u-play").textContent = "Play 24h";
        replayState.hour = h;
        renderReplay();
      };

      UI.drawChart(UI.$("u-ch-act"), {
        hours,
        bands,
        playhead: H,
        yRange: [-kwMax, kwMax],
        leftLabel: "battery kW",
        rightLabel: "$/kWh",
        onHourClick: jumpHour,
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
        onHourClick: jumpHour,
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
        onHourClick: jumpHour,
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
        const discharged = rows.reduce((a, r) => a + Math.max(0, -(r.battery_kw || 0)), 0);
        agg[c] = {
          cost: rows.reduce((a, r) => a + r.cost_usd, 0),
          peak: rows.length ? Math.max(...rows.map((r) => r.grid_kw)) : 0,
          service: discharged,
          finalSoc: rows.length ? rows[rows.length - 1].soc : d.initial_soc,
          proj: rows.filter((r) => r.projected).length,
        };
      }
      const base = agg.no_control;
      let tbl = `<tr><th>Controller</th><th class="num">Cost</th><th class="num">vs Ref</th><th class="num">Peak kW</th><th class="num">Service (kWh)</th><th class="num">End SOC</th><th class="num">Peak Gate</th></tr>`;
      for (const [c, a] of Object.entries(agg)) {
        const r = showUpto >= 0 && base.cost ? a.cost / base.cost : null;
        const cls = r === null || Math.abs(r - 1) < 1e-6 ? "" : r < 1 ? "good" : "bad";
        const pr = showUpto >= 0 && base.peak > 0 ? a.peak / base.peak : null;
        const gateCell = c === "no_control"
          ? `<td class="num">baseline</td>`
          : pr === null
            ? `<td class="num">–</td>`
            : pr <= 1.05
              ? `<td class="num good">PASS (${pr.toFixed(2)}×)</td>`
              : `<td class="num bad">FAIL (${pr.toFixed(2)}×)</td>`;
        tbl += `<tr><td>${CTRL[c].label}</td><td class="num">$${UI.fmt(a.cost, 2)}</td><td class="num ${cls}">${r === null ? "–" : UI.pct(r)}</td><td class="num">${UI.fmt(a.peak, 2)}</td><td class="num">${UI.fmt(a.service, 1)}</td><td class="num">${Math.round((a.finalSoc ?? 0) * 100)}%</td>${gateCell}</tr>`;
      }
      UI.$("u-score-tbl").innerHTML = tbl;

      const cmpEl = UI.$("u-compare-card");
      const cmp = d.comparison;
      if (cmpEl) {
        if (!cmp) {
          cmpEl.innerHTML = "";
        } else if (showUpto >= 0) {
          const rlWin = cmp.winner === "rl_policy";
          const gapSign = cmp.cost_diff_usd >= 0 ? "+" : "";
          const topHours = (cmp.top_gap_hours || [])
            .map((g) => `<span class="mono" style="display:inline-block; margin-right:10px;">${UI.hh(g.hour)} ($${g.price.toFixed(2)}): RL ${g.rl_kw.toFixed(1)} kW vs Rule ${g.rbc_kw.toFixed(1)} kW (${g.cost_diff_usd >= 0 ? "+" : ""}$${g.cost_diff_usd.toFixed(2)})</span>`)
            .join("");
          cmpEl.innerHTML = `
            <div style="padding:10px 12px; border-radius:8px; border-left:3px solid ${rlWin ? "var(--good)" : "var(--amber)"}; background:var(--surface-alt); font-size:0.8rem;">
              <strong>${rlWin ? "Trained model outperforms Price rule" : "Price rule outperforms Trained model"}</strong>
              <span class="mono" style="margin-left:8px;">(${gapSign}$${cmp.cost_diff_usd.toFixed(2)} cost diff · ${cmp.peak_diff_kw >= 0 ? "+" : ""}${cmp.peak_diff_kw.toFixed(2)} kW peak diff)</span>
              ${topHours ? `<div style="margin-top:6px; color:var(--ink-soft);">Largest hourly divergences: ${topHours}</div>` : ""}
            </div>`;
        } else {
          cmpEl.innerHTML = "";
        }
      }
    };

    const runReplay = async () => {
      clearInterval(replayTimer);
      replayTimer = null;
      UI.$("u-play").textContent = "Play 24h";
      const scenario_id = UI.$("u-scen").value;
      const initial_soc = Number(UI.$("u-soc").value) / 100;
      const sc = replayState.scenarios.find((s) => s.id === scenario_id);
      UI.$("u-scen-desc").textContent = sc
        ? `Asset: Residential Battery Storage (10 kWh / 5 kW) · ${sc.description} (Synthetic deterministic day)`
        : "Asset: Residential Battery Storage (10 kWh / 5 kW)";
      try {
        replayState.data = await UI.post("/demo/replay", { scenario_id, initial_soc });
        replayState.hour = 23;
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

    // ── Tab 2: Plug & Play Transfer Logic ──────────────────────────────
    const buildDescVec = (a, capOverride = null, powOverride = null) => {
      if (Array.isArray(a.descriptor_vector) && a.descriptor_vector.length === 9 && capOverride === null && powOverride === null) {
        return a.descriptor_vector.map(Number);
      }
      const rtMap = { fast: 0.0, medium: 0.5, slow: 1.0 };
      return [
        Number(capOverride ?? a.capacity ?? 10),
        Number(powOverride ?? a.power_limit ?? 5),
        Number(a.efficiency ?? 0.92),
        Number((a.action_range && a.action_range[0]) ?? -1),
        Number((a.action_range && a.action_range[1]) ?? 1),
        a.service_requirement != null ? Number(a.service_requirement) : 0.0,
        a.deadline != null ? Number(a.deadline) : -1.0,
        rtMap[a.response_time] ?? 0.0,
        a.reversible ? 1.0 : 0.0,
      ];
    };

    const loadPlugPlayAssets = async () => {
      try {
        const [intelRes, demoRes, verRes] = await Promise.all([
          UI.api("/intel/assets"),
          UI.api("/demo/assets"),
          UI.api("/demo/versions").catch(() => ({ versions: [], production: null })),
        ]);
        const seenPaths = new Set();
        const list = [];
        for (const a of intelRes.assets || []) {
          if (seenPaths.has(a.descriptor_path)) continue;
          seenPaths.add(a.descriptor_path);
          list.push(a);
        }
        const preferredOrder = [
          "configs/descriptors/residential_battery_10kwh.yaml",
          "configs/descriptors/fleet_ev_charger_7kw.yaml",
          "configs/descriptors/unseen_supercapacitor_buffer.yaml",
          "configs/descriptors/agricultural_irrigation_pump_15kw.yaml",
        ];
        list.sort((a, b) => {
          const ia = preferredOrder.indexOf(a.descriptor_path);
          const ib = preferredOrder.indexOf(b.descriptor_path);
          return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
        });
        pnpState.allAssets = list;
        pnpState.assets = list.slice(0, 6);
        pnpState.plugged = new Set(pnpState.assets.map((_, i) => i));
        const unseenIdx = pnpState.assets.findIndex((a) => !a.in_training_set);
        pnpState.activeIdx = unseenIdx >= 0 ? unseenIdx : 0;

        const versions = (verRes.versions || []).filter((v) => v.weights_present);
        const prodId = verRes.production?.model_id || "";
        pnpState.versions = versions;
        const modelSel = UI.$("pnp-model-sel");
        if (modelSel) {
          if (versions.length) {
            modelSel.innerHTML = versions
              .map((v) => `<option value="${UI.esc(v.model_id)}">${UI.esc(v.model_id)}${v.model_id === prodId ? " (Production)" : ""}</option>`)
              .join("");
            pnpState.selectedModelId = prodId || versions[0].model_id;
            modelSel.value = pnpState.selectedModelId;
          } else {
            modelSel.innerHTML = `<option value="">Active serving model</option>`;
          }
        }

        const replayable = (demoRes.assets || []).filter((a) => a.replay_supported);
        const sel = UI.$("pnp-var-base");
        if (sel) {
          sel.innerHTML = replayable
            .map((a) => `<option value="${UI.esc(a.descriptor_path)}">${UI.esc(a.asset_id.replaceAll("_", " "))} (${a.capacity} kWh / ${a.power_limit} kW)</option>`)
            .join("");
        }
      } catch (e) {
        const errBox = UI.$("pnp-error-banner");
        if (errBox) {
          errBox.hidden = false;
          errBox.textContent = `Could not load asset catalogue: ${e.message}`;
        }
        UI.toast(`Could not load asset catalogue: ${e.message}`);
      }
    };

    const renderPnpCompat = (compat, elapsedMs = null) => {
      const body = UI.$("pnp-compat-body");
      const sub = UI.$("pnp-compat-sub");
      const timeEl = UI.$("pnp-compat-time");
      if (!body) return;
      if (!compat || !compat.dimension_scores) {
        body.innerHTML = `<div class="empty-box">Click <strong>2 · Check Compatibility</strong> or select an asset.</div>`;
        return;
      }
      const dims = compat.dimension_scores || {};
      const factors = compat.dimension_factors || {};
      const labels = {
        observation_space: "Observation Space",
        action_space: "Action Space",
        asset_dynamics: "Asset Dynamics",
        constraints: "Constraints",
        response_timescale: "Response Timescale",
      };
      if (sub) {
        sub.textContent = `Verdict: ${compat.verdict_label || compat.verdict} (${Math.round((compat.overall_score || 0) * 100)}%) · Nearest: ${compat.nearest_train_asset || "–"} · Predicted gap: ${UI.fmt(compat.predicted_transfer_gap, 3)}`;
      }
      if (timeEl && elapsedMs !== null) {
        timeEl.textContent = `Computed in ${elapsedMs} ms`;
      }
      body.innerHTML = `
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:10px;">
          ${Object.entries(dims).map(([k, v]) => {
            const pctv = Math.round(v * 100);
            const col = v >= 0.8 ? "var(--good)" : v >= 0.5 ? "var(--amber-ink)" : "var(--bad)";
            return `<div style="padding:10px; border:1px solid var(--border); border-radius:8px; background:var(--surface-alt);">
              <div style="display:flex; justify-content:space-between; font-size:0.8rem; font-weight:600; margin-bottom:4px;">
                <span>${UI.esc(labels[k] || k)}</span>
                <span class="mono" style="color:${col};">${UI.fmt(v, 2)}</span>
              </div>
              <div style="height:5px; background:var(--border); border-radius:3px; overflow:hidden; margin-bottom:6px;">
                <div style="height:100%; width:${pctv}%; background:${col};"></div>
              </div>
              <div style="font-size:0.72rem; color:var(--ink-mute);">${UI.esc(factors[k] || "Evaluated against training fleet")}</div>
            </div>`;
          }).join("")}
        </div>`;
    };

    const runPlugPlayCompat = async () => {
      if (!pnpState.assets.length) await loadPlugPlayAssets();
      const activeDev = pnpState.assets[pnpState.activeIdx] || pnpState.assets[0];
      if (!activeDev) return;
      const custom = pnpState.customVariant;
      const targetPath = custom ? custom.descriptor_path : activeDev.descriptor_path;
      const modelId = pnpState.selectedModelId || pnpState.modelId;
      const btn = UI.$("pnp-compat-btn");
      const body = UI.$("pnp-compat-body");
      if (btn) { btn.disabled = true; btn.textContent = "Checking…"; }
      if (body) body.innerHTML = `<div class="empty-box"><strong>Computing 5-dimension compatibility…</strong><div class="card__sub" style="margin-top:4px;">Comparing target descriptor against source training fleet</div></div>`;
      const t0 = performance.now();
      try {
        const [rep] = await Promise.all([
          UI.post("/intel/compatibility", { descriptor_path: targetPath, model_id: modelId }),
          new Promise((r) => setTimeout(r, 450)),
        ]);
        const elapsed = Math.round(performance.now() - t0);
        pnpState.compat = rep;
        renderPnpCompat(rep, elapsed);
      } catch (e) {
        const errBox = UI.$("pnp-error-banner");
        if (errBox) { errBox.hidden = false; errBox.textContent = `Compatibility check failed: ${e.message}`; }
        UI.toast(`Compatibility check failed: ${e.message}`);
      } finally {
        if (btn) { btn.disabled = false; btn.textContent = "2 · Check Compatibility"; }
      }
    };

    const renderHourlyExplain = () => {
      const box = UI.$("pnp-explain-panel");
      const t = pnpState.transfer;
      if (!box || !t || !t.replay || !t.replay.controllers) {
        if (box) box.innerHTML = "";
        return;
      }
      const ctrls = t.replay.controllers;
      const rl = ctrls.rl_policy || ctrls.tou_rbc || Object.values(ctrls)[0];
      if (!rl || !rl.series || !rl.series.length) {
        box.innerHTML = "";
        return;
      }
      const rows = rl.series;
      const clampedRows = rows.filter((r) => r.projected);
      const peakRow = rows.reduce((a, b) => (b.price > a.price ? b : a), rows[0]);
      const maxChgRow = rows.reduce((a, b) => ((b.battery_kw ?? b.charge_kw ?? 0) > (a.battery_kw ?? a.charge_kw ?? 0) ? b : a), rows[0]);
      const maxDisRow = rows.reduce((a, b) => ((b.battery_kw ?? 0) < (a.battery_kw ?? 0) ? b : a), rows[0]);

      let picked = rows.find((r) => r.hour === pnpState.selectedHour);
      if (!picked) {
        picked = clampedRows[0] || peakRow || rows[0];
        pnpState.selectedHour = picked.hour;
      }

      const reqKw = picked.requested_kw != null ? Number(picked.requested_kw) : Number(picked.action || 0) * Number(t.asset?.power_limit || 5);
      const appKw = picked.battery_kw != null ? Number(picked.battery_kw) : Number(picked.charge_kw ?? picked.grid_kw ?? 0);
      const clamped = Boolean(picked.projected);
      const clampReason = clamped
        ? `Safety projection clamped requested ${reqKw.toFixed(2)} kW to ${appKw.toFixed(2)} kW to satisfy SOC / power bounds.`
        : "Action within SOC and power limits — no safety clamping needed.";

      const dirWord = appKw > 0.05 ? `charged +${appKw.toFixed(2)} kW` : appKw < -0.05 ? `discharged ${Math.abs(appKw).toFixed(2)} kW` : "held idle (0.00 kW)";
      const priceCtx = picked.price >= peakRow.price - 1e-6 ? "peak tariff" : picked.price <= Math.min(...rows.map((x) => x.price)) + 1e-6 ? "off-peak tariff" : "mid-tier tariff";
      const whyText = `At ${UI.hh(picked.hour)} (${priceCtx} $${UI.fmt(picked.price, 2)}/kWh, starting SOC ${picked.soc_before != null ? Math.round(picked.soc_before * 100) : "–"}%), the RL agent requested action ${UI.fmt(picked.action, 2)} (${UI.fmt(reqKw, 2)} kW) and the asset ${dirWord}.${clamped ? " The safety layer intervened to keep physical bounds." : ""}`;

      const chips = [
        { hr: peakRow.hour, label: `Peak Tariff (${UI.hh(peakRow.hour)} · $${UI.fmt(peakRow.price, 2)})`, cls: "btn--ghost" },
        ...(clampedRows.length ? [{ hr: clampedRows[0].hour, label: `Safety Clamped (${UI.hh(clampedRows[0].hour)})`, cls: "btn--ghost" }] : []),
        ...(maxDisRow.battery_kw < -0.05 ? [{ hr: maxDisRow.hour, label: `Max Discharge (${UI.hh(maxDisRow.hour)})`, cls: "btn--ghost" }] : []),
        ...( (maxChgRow.battery_kw ?? maxChgRow.charge_kw ?? 0) > 0.05 ? [{ hr: maxChgRow.hour, label: `Max Charge (${UI.hh(maxChgRow.hour)})`, cls: "btn--ghost" }] : []),
      ];

      box.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
          <div>
            <strong style="font-size:0.92rem;">Step 4 · Hourly RL Decision Inspector (${UI.hh(picked.hour)})</strong>
            <span class="card__sub" style="margin-left:8px;">Jump to key moments or click any hour in the 24h action strip below</span>
          </div>
          <span class="badge ${clamped ? "badge--amber" : "badge--ok"}">${clamped ? `Safety Clamped (${clampedRows.length}h total)` : "Passed Safety Layer (0 clamps)"}</span>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; align-items:center;">
          <span class="card__sub" style="margin-right:4px;">Key hours:</span>
          ${chips.map((ch) => `<button type="button" class="btn btn--sm ${ch.hr === picked.hour ? "btn--primary" : ch.cls}" data-pnp-hr="${ch.hr}" style="font-size:0.75rem;">${UI.esc(ch.label)}</button>`).join("")}
        </div>
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(34px, 1fr)); gap:4px; margin-bottom:12px;">
          ${rows.map((r) => {
            const kw = Number(r.battery_kw ?? r.charge_kw ?? 0);
            const isSel = r.hour === picked.hour;
            const bg = r.projected ? "rgba(217,119,6,0.22)" : kw > 0.05 ? "rgba(16,185,129,0.18)" : kw < -0.05 ? "rgba(59,130,246,0.18)" : "var(--surface-alt)";
            const brd = isSel ? "2px solid var(--ink)" : r.projected ? "1px solid var(--amber)" : "1px solid var(--border)";
            return `<button type="button" data-pnp-hr="${r.hour}" title="${UI.hh(r.hour)}: ${kw.toFixed(2)} kW @ $${r.price.toFixed(2)}" style="padding:4px 2px; border-radius:6px; border:${brd}; background:${bg}; cursor:pointer; text-align:center; font-family:var(--mono); font-size:0.68rem; color:var(--ink);">
              <div style="font-weight:${isSel ? "700" : "500"};">${String(r.hour).padStart(2, "0")}</div>
              <div style="font-size:0.62rem; color:var(--ink-soft);">${kw >= 0 ? "+" : ""}${kw.toFixed(1)}</div>
            </button>`;
          }).join("")}
        </div>
        <div style="padding:10px 12px; border-radius:8px; background:var(--surface-alt); border-left:3px solid ${clamped ? "var(--amber)" : "var(--good)"}; font-size:0.82rem; margin-bottom:10px;">
          <strong>Why this decision:</strong> ${UI.esc(whyText)}
        </div>
        <div class="grid-4" style="gap:10px;">
          <div class="kpi-card">
            <span class="kpi-card__label">Input Conditions</span>
            <span class="kpi-card__value" style="font-size:0.95rem;">$${UI.fmt(picked.price, 2)}/kWh · SOC ${picked.soc_before != null ? Math.round(picked.soc_before * 100) : "–"}%</span>
            <span class="kpi-card__meta">Load ${UI.fmt(picked.load_kw ?? 0, 2)} kW · PV ${UI.fmt(picked.pv_kw ?? 0, 2)} kW</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Policy Requested</span>
            <span class="kpi-card__value" style="font-size:0.95rem;">act ${UI.fmt(picked.action, 3)}</span>
            <span class="kpi-card__meta">Requested ${UI.fmt(reqKw, 2)} kW</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Simulator Applied</span>
            <span class="kpi-card__value" style="font-size:0.95rem;">${UI.fmt(appKw, 2)} kW</span>
            <span class="kpi-card__meta">End SOC ${picked.soc != null ? Math.round(picked.soc * 100) : "–"}% · Cost $${UI.fmt(picked.cost_usd, 3)}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-card__label">Safety Projection</span>
            <span class="kpi-card__value" style="font-size:0.95rem; color:${clamped ? "var(--amber-ink)" : "var(--good)"};">${clamped ? "Modified" : "Passed"}</span>
            <span class="kpi-card__meta">${UI.esc(clampReason)}</span>
          </div>
        </div>`;

      box.querySelectorAll("[data-pnp-hr]").forEach((b) =>
        b.addEventListener("click", () => {
          pnpState.selectedHour = Number(b.dataset.pnpHr);
          renderHourlyExplain();
        })
      );
    };

    const renderZeroShotReplay = () => {
      const t = pnpState.transfer;
      const ch = UI.$("pnp-tr-chart");
      const tbl = UI.$("pnp-tr-tbl");
      const leg = UI.$("pnp-tr-leg");
      const titleEl = UI.$("pnp-tr-ch-title");
      const noteEl = UI.$("pnp-tr-note");
      if (!t || !ch || !tbl) return;

      const c = t.compatibility || {};
      const assetName = (t.asset?.asset_id || "").replaceAll("_", " ");
      noteEl.textContent = `${assetName} · Nearest training asset: ${c.nearest_train_asset || "–"} · Predicted gap: ${UI.fmt(c.predicted_transfer_gap, 3)}`;

      if (t.replay_kind === "ev") {
        const r = t.replay;
        const ctrls = Object.keys(r.controllers);
        const hours = r.controllers[ctrls[0]].series.map((x) => x.hour);
        titleEl.textContent = `Overnight EV Session (${UI.hh(r.session.arrival_hour)} → ${UI.hh(r.session.departure_hour)})`;
        UI.drawChart(ch, {
          hours,
          yRange: [0, 100],
          leftLabel: "SOC %",
          yFmt: (v) => v.toFixed(0),
          onHourClick: (h) => { pnpState.selectedHour = h; renderHourlyExplain(); },
          series: ctrls.map((k) => ({ values: r.controllers[k].series.map((x) => x.soc * 100), color: CTRL[k].color, dash: CTRL[k].dash, dots: true })),
          refs: [{ y: r.session.target_soc * 100, color: "var(--good)", label: `Target ${Math.round(r.session.target_soc * 100)}%` }],
        });
        UI.legend(leg, ctrls.map((k) => ({ label: CTRL[k].label, color: CTRL[k].color, dash: CTRL[k].dash })));
        tbl.innerHTML =
          `<tr><th>Controller</th><th class="num">Final SOC</th><th class="num">Unserved kWh</th><th class="num">Cost</th><th class="num">Peak kW</th></tr>` +
          ctrls.map((k) => {
            const s = r.controllers[k].summary;
            return `<tr><td>${CTRL[k].label}</td><td class="num">${UI.fmt(s.final_soc * 100, 0)}%</td><td class="num ${s.unserved_energy_kwh > 0 ? "bad" : "good"}">${UI.fmt(s.unserved_energy_kwh, 1)}</td><td class="num">$${UI.fmt(s.total_cost_usd, 2)}</td><td class="num">${UI.fmt(s.peak_charge_kw, 1)}</td></tr>`;
          }).join("");
      } else if (t.replay_kind === "storage") {
        const r = t.replay;
        const ctrls = Object.keys(r.controllers);
        const hours = r.scenario.price.map((_, i) => i);
        titleEl.textContent = `Zero-Shot 24h Grid Import vs Tariff (${r.scenario.label})`;
        UI.drawChart(ch, {
          hours,
          leftLabel: "grid kW",
          rightLabel: "$/kWh",
          onHourClick: (h) => { pnpState.selectedHour = h; renderHourlyExplain(); },
          yRange: UI.niceRange(ctrls.flatMap((k) => r.controllers[k].series.map((x) => x.grid_kw)), 0.12, true),
          y2Range: [0, Math.max(...r.scenario.price) * 1.25],
          series: [
            ...ctrls.map((k) => ({ values: r.controllers[k].series.map((x) => x.grid_kw), color: CTRL[k].color, dash: CTRL[k].dash })),
            { values: r.scenario.price, type: "step", axis: "right", color: "var(--c-price)", width: 1.6, dash: true },
          ],
        });
        UI.legend(leg, [
          ...ctrls.map((k) => ({ label: CTRL[k].label, color: CTRL[k].color, dash: CTRL[k].dash })),
          { label: "Tariff ($/kWh)", color: "var(--c-price)", dash: true },
        ]);
        tbl.innerHTML =
          `<tr><th>Controller</th><th class="num">Cost Ratio</th><th class="num">Peak Ratio</th><th class="num">Service kWh</th><th class="num">Peak Gate</th></tr>` +
          ctrls.map((k) => {
            const s = r.controllers[k].summary;
            const pr = Number(s.peak_ratio);
            const gateCell = k === "no_control"
              ? `<td class="num">baseline</td>`
              : pr <= 1.05
                ? `<td class="num good">PASS</td>`
                : `<td class="num bad">FAIL</td>`;
            return `<tr><td>${CTRL[k].label}</td><td class="num">${UI.fmt(s.cost_ratio, 3)}</td><td class="num">${UI.fmt(s.peak_ratio, 3)}</td><td class="num">${UI.fmt(s.service_delivered_kwh ?? 0, 1)}</td>${gateCell}</tr>`;
          }).join("");
      } else {
        titleEl.textContent = "Compatibility Assessment";
        ch.innerHTML = `<div class="empty-box">No 24h replay simulator for "${UI.esc(t.asset?.family || "asset")}"; live /predict and 5-dim compatibility shown above.</div>`;
        leg.innerHTML = "";
        tbl.innerHTML = "";
      }
      renderHourlyExplain();
    };

    const renderPlugPlay = () => {
      const canvas = UI.$("pnp-canvas");
      const dock = UI.$("pnp-dock");
      if (!canvas || !dock) return;

      const list = pnpState.assets;
      if (!list.length) {
        canvas.innerHTML = `<div class="empty-box">Loading real asset catalogue…</div>`;
        return;
      }

      const activeDev = list[pnpState.activeIdx] || list[0];
      const custom = pnpState.customVariant;
      const isCustom = Boolean(custom);
      const isOptimized = pnpState.policyEnabled && (isCustom || pnpState.plugged.has(pnpState.activeIdx));
      const res = isOptimized
        ? (pnpState.lastResult || { action: [0], raw_action: [0], is_safe: true, was_projected: false, latency_ms: 0 })
        : { action: [0], raw_action: [0], is_safe: true, was_projected: false, latency_ms: 0 };

      const actVal = Number((res.action && res.action[0]) || 0);
      const rawVal = Number((res.raw_action && res.raw_action[0]) || 0);
      const isDischarging = isOptimized && actVal < -0.02;
      const compat = pnpState.compat || {};
      const tr = pnpState.transfer || {};

      const displayDevs = list.slice(0, 4);
      const customIdx = isCustom ? displayDevs.findIndex((d) => d.descriptor_path === custom.descriptor_path) : -1;
      const xPositions = [130, 375, 620, 865];

      const wireCls = (idx) => {
        if (!pnpState.policyEnabled || !pnpState.plugged.has(idx)) return "pnp-wire pnp-wire--unplugged";
        const isTarget = isCustom ? (idx === customIdx) : (idx === pnpState.activeIdx);
        if (isTarget && res.was_projected) return "pnp-wire pnp-wire--projected";
        if (isTarget && isDischarging) return "pnp-wire pnp-wire--reverse";
        return "pnp-wire pnp-wire--active";
      };

      const devNodes = displayDevs.map((d, i) => {
        const x = xPositions[i];
        const plugged = pnpState.policyEnabled && pnpState.plugged.has(i);
        const isSel = isCustom ? (i === customIdx) : (i === pnpState.activeIdx);
        const unseen = !d.in_training_set;
        const stroke = isSel ? (isOptimized ? "#f2a93b" : "#94a3b8") : unseen ? "#60a5fa" : plugged ? "#34d399" : "rgba(238,242,240,0.22)";
        const fill = isSel ? (isOptimized ? "rgba(242,169,59,0.18)" : "rgba(148,163,184,0.14)") : unseen ? "rgba(96,165,250,0.10)" : plugged ? "rgba(16,185,129,0.12)" : "rgba(255,255,255,0.04)";
        const nodePower = Number((isCustom && isSel ? custom.power_limit : d.power_limit) || 5);
        const rawKw = actVal * nodePower;
        const kw = isSel
          ? (isOptimized
              ? (rawKw < -0.05 ? `Discharge ${Math.abs(rawKw).toFixed(2)} kW` : rawKw > 0.05 ? `Charge +${rawKw.toFixed(2)} kW` : "Idle 0.00 kW")
              : "Usual (0.00 kW)")
          : plugged ? "Plugged" : "Unplugged";
        const rawLabel = String(d.label || d.asset_id || "");
        const shortLabel = rawLabel.length > 22 ? `${rawLabel.slice(0, 21)}…` : rawLabel;
        return `
          <g class="pnp-svg-node" data-pnp-idx="${i}" style="cursor:pointer;">
            <path class="${wireCls(i)}" d="M 500 138 C 500 184, ${x} 166, ${x} 214" />
            <circle cx="${x}" cy="214" r="5.5" fill="${plugged ? (unseen ? "#60a5fa" : "#34d399") : "#64748b"}" />
            <rect x="${x - 98}" y="218" width="196" height="86" rx="12" fill="${fill}" stroke="${stroke}" stroke-width="${isSel ? 2.2 : 1.3}" />
            <rect x="${x - 86}" y="227" width="${unseen ? 94 : 68}" height="17" rx="8.5" fill="${unseen ? "rgba(96,165,250,0.24)" : "rgba(52,211,153,0.22)"}" />
            <text x="${x - 78}" y="239" fill="${unseen ? "#93c5fd" : "#a7f3d0"}" font-size="9.5" font-weight="700" font-family="var(--mono)">${unseen ? "UNSEEN TARGET" : "SEEN TRAIN"}</text>
            <text x="${x - 86}" y="261" fill="#eef2f0" font-size="12" font-weight="600" font-family="var(--sans)">${UI.esc(shortLabel)}</text>
            <text x="${x - 86}" y="278" fill="rgba(238,242,240,0.72)" font-size="10.5" font-family="var(--mono)">${UI.esc(d.family)} · ${nodePower} kW</text>
            <text x="${x - 86}" y="295" fill="${isSel ? "#f2a93b" : "#a7f3d0"}" font-size="11" font-weight="600" font-family="var(--mono)">${kw}</text>
          </g>`;
      }).join("");

      const compatPct = compat.overall_score != null ? `${Math.round(compat.overall_score * 100)}%` : "–";
      const verdictTxt = compat.verdict_label || compat.verdict || "Checking…";
      const nearestRaw = String(compat.nearest_train_asset || "–");
      const nearestShort = nearestRaw.length > 18 ? `${nearestRaw.slice(0, 17)}…` : nearestRaw;
      const effPow = Number((isCustom ? custom.power_limit : activeDev.power_limit) || 5);
      const effKw = actVal * effPow;
      const effKwTxt = isOptimized
        ? (effKw < -0.05 ? `-${Math.abs(effKw).toFixed(2)} kW` : effKw > 0.05 ? `+${effKw.toFixed(2)} kW` : "0.00 kW")
        : "0.00 kW";
      const modeTag = isCustom ? `Custom ${custom.capacity}kWh/${custom.power_limit}kW` : (activeDev.in_training_set ? "Seen Asset" : "Zero-Shot Transfer");

      canvas.innerHTML = `
        <svg class="pnp-svg" viewBox="0 0 1000 320" role="img" aria-label="Animated transfer learning plug and play policy">
          <rect x="24" y="22" width="212" height="82" rx="12" fill="rgba(52,211,153,0.10)" stroke="#34d399" stroke-width="1.3" />
          <text x="40" y="44" fill="#a7f3d0" font-size="10" font-weight="700" font-family="var(--mono)">1 · SOURCE TRAINING FLEET</text>
          <text x="40" y="65" fill="#eef2f0" font-size="13" font-weight="600" font-family="var(--sans)">3 Seen Asset Families</text>
          <text x="40" y="85" fill="rgba(238,242,240,0.75)" font-size="10.5" font-family="var(--mono)">Nearest: ${UI.esc(nearestShort)}</text>
          <path class="pnp-wire pnp-wire--active" d="M 236 63 H 324" />

          <rect class="pnp-hub-pulse" x="324" y="12" width="352" height="124" rx="16" fill="rgba(21,128,61,0.16)" stroke="#34d399" stroke-width="1.5" />
          <rect x="332" y="18" width="336" height="112" rx="13" fill="#0f2922" stroke="#34d399" stroke-width="1.5" />
          <text x="500" y="41" text-anchor="middle" fill="#a7f3d0" font-size="10" font-weight="600" font-family="var(--mono)">2 · GENERALIST TRANSFER POLICY</text>
          <text x="500" y="65" text-anchor="middle" fill="#ffffff" font-size="15.5" font-weight="700" font-family="var(--serif)">${UI.esc(pnpState.modelId)} (${pnpState.obsDim}-dim)</text>
          <text x="500" y="87" text-anchor="middle" fill="#f2a93b" font-size="11" font-family="var(--mono)">${UI.esc(modeTag)} · ${effKwTxt} (act ${actVal.toFixed(2)})</text>
          <text x="500" y="110" text-anchor="middle" fill="#93c5fd" font-size="10.5" font-family="var(--mono)">5-Dim Compat: ${compatPct} · ${UI.esc(verdictTxt)}</text>

          <path class="pnp-wire ${res.was_projected ? "pnp-wire--projected" : "pnp-wire--active"}" d="M 668 63 H 764" />
          <rect x="764" y="22" width="212" height="82" rx="12" fill="${res.was_projected ? "rgba(242,169,59,0.16)" : "rgba(16,185,129,0.14)"}" stroke="${res.was_projected ? "#f2a93b" : "#34d399"}" />
          <text x="780" y="44" fill="${res.was_projected ? "#fcd34d" : "#a7f3d0"}" font-size="10" font-weight="700" font-family="var(--mono)">3 · SAFETY PROJECTION</text>
          <text x="780" y="65" fill="#eef2f0" font-size="13" font-weight="600" font-family="var(--sans)">${res.was_projected ? "Clamped to Bounds" : "0 Violations (Safe)"}</text>
          <text x="780" y="85" fill="rgba(238,242,240,0.75)" font-size="10.5" font-family="var(--mono)">${isOptimized ? `Inference: ${Number(res.latency_ms || 0).toFixed(2)} ms` : "Policy Bypassed (Baseline)"}</text>

          ${devNodes}
        </svg>`;

      canvas.querySelectorAll("[data-pnp-idx]").forEach((el) => {
        el.addEventListener("click", () => {
          pnpState.customVariant = null;
          pnpState.activeIdx = Number(el.dataset.pnpIdx);
          pnpState.plugged.add(pnpState.activeIdx);
          dispatchPlugPlay();
        });
      });

      dock.innerHTML = displayDevs.map((d, i) => {
        const plugged = pnpState.plugged.has(i);
        const isSel = !isCustom && i === pnpState.activeIdx;
        const pct = Math.round(pnpState.soc * 100);
        const unseen = !d.in_training_set;
        return `
          <div class="pnp-dev ${plugged ? "is-plugged" : ""}" data-dock-idx="${i}" style="${isSel ? "outline:2px solid #f2a93b;" : ""}">
            <div class="pnp-dev__top">
              <span class="pnp-dev__name">${UI.esc(d.label || d.asset_id)}</span>
              <span class="pnp-dev__tag" style="${unseen ? "color:#93c5fd;" : ""}">${unseen ? "UNSEEN" : "SEEN"}</span>
            </div>
            <div class="pnp-dev__meta">${UI.esc(d.family)} · ${d.capacity} kWh · ${d.power_limit} kW</div>
            <div class="pnp-bar"><div class="pnp-bar__fill" style="width:${plugged ? pct : 0}%;"></div></div>
            <div style="display:flex; gap:6px; margin-top:10px;">
              <button class="btn btn--sm btn--primary" type="button" data-pnp-select="${i}">Transfer &amp; Dispatch</button>
              <button class="btn btn--sm btn--ghost pnp-dev__toggle" type="button" data-pnp-toggle="${i}">${plugged ? "Unplug" : "Plug In"}</button>
            </div>
          </div>`;
      }).join("");

      dock.querySelectorAll("[data-pnp-select]").forEach((b) =>
        b.addEventListener("click", (ev) => {
          ev.stopPropagation();
          pnpState.customVariant = null;
          pnpState.activeIdx = Number(b.dataset.pnpSelect);
          pnpState.plugged.add(pnpState.activeIdx);
          dispatchPlugPlay();
        })
      );
      dock.querySelectorAll("[data-pnp-toggle]").forEach((b) =>
        b.addEventListener("click", (ev) => {
          ev.stopPropagation();
          pnpState.customVariant = null;
          const idx = Number(b.dataset.pnpToggle);
          if (pnpState.plugged.has(idx)) pnpState.plugged.delete(idx);
          else {
            pnpState.plugged.add(idx);
            pnpState.activeIdx = idx;
          }
          dispatchPlugPlay();
        })
      );

      UI.$("pnp-var-clear").hidden = !isCustom;

      const optStatsEl = UI.$("pnp-opt-stats");
      const replay = tr.replay || {};
      const rlSummary = replay.controllers && replay.controllers.rl_policy ? replay.controllers.rl_policy.summary : null;
      const baseSummary = replay.controllers && (replay.controllers.no_control || replay.controllers.plug_and_charge)
        ? (replay.controllers.no_control || replay.controllers.plug_and_charge).summary
        : null;
      const baseCost = baseSummary && baseSummary.cost_ratio != null ? Number(baseSummary.cost_ratio) : 1.0;
      const basePeak = baseSummary && baseSummary.peak_ratio != null ? Number(baseSummary.peak_ratio) : 1.0;
      const activeCost = isOptimized && rlSummary && rlSummary.cost_ratio != null ? Number(rlSummary.cost_ratio) : baseCost;
      const activePeak = isOptimized && rlSummary && rlSummary.peak_ratio != null ? Number(rlSummary.peak_ratio) : basePeak;
      const costSavedPct = ((baseCost - activeCost) / Math.max(1e-6, baseCost)) * 100;
      const peakSavedPct = ((basePeak - activePeak) / Math.max(1e-6, basePeak)) * 100;

      const badgeEl = UI.$("pnp-live-badge");
      if (badgeEl) {
        badgeEl.className = `badge ${isOptimized ? "badge--good" : "badge--amber"}`;
        badgeEl.textContent = isOptimized ? "OPTIMIZED (Plug & Play)" : "USUAL BASELINE (No Policy)";
      }

      const activeTitle = isCustom ? `${custom.capacity} kWh / ${custom.power_limit} kW variant` : activeDev.label;
      if (optStatsEl) {
        optStatsEl.innerHTML = `
          <div class="card">
            <div class="kpi-tile__label">Operating Mode</div>
            <div class="kpi-tile__val" style="font-size:1.1rem; color:${isOptimized ? "var(--good)" : "var(--ink-mute)"};">${isOptimized ? "Transfer Policy" : "Usual Baseline"}</div>
            <div class="kpi-tile__sub">${UI.esc(activeTitle)}</div>
          </div>
          <div class="card">
            <div class="kpi-tile__label">Cost Ratio &amp; Savings</div>
            <div class="kpi-tile__val">${activeCost.toFixed(3)}×</div>
            <div class="kpi-tile__sub">${isOptimized ? `${costSavedPct >= 0 ? "-" : "+"}${Math.abs(costSavedPct).toFixed(1)}% vs usual` : "0.0% savings"}</div>
          </div>
          <div class="card">
            <div class="kpi-tile__label">Peak Demand Ratio</div>
            <div class="kpi-tile__val">${activePeak.toFixed(3)}×</div>
            <div class="kpi-tile__sub">${isOptimized ? `${peakSavedPct >= 0 ? "-" : "+"}${Math.abs(peakSavedPct).toFixed(1)}% vs usual` : "0.0% reduction"}</div>
          </div>
          <div class="card">
            <div class="kpi-tile__label">Safety &amp; Inference Latency</div>
            <div class="kpi-tile__val">${isOptimized ? (res.was_projected ? "Clamped" : "0 Violations") : "Baseline"}</div>
            <div class="kpi-tile__sub">${isOptimized ? `/predict ${Number(res.latency_ms || 0).toFixed(2)} ms · replay ${rlSummary?.avg_inference_ms != null ? `${Number(rlSummary.avg_inference_ms).toFixed(2)} ms/step` : "–"}` : "N/A (Policy bypassed)"}</div>
          </div>`;
      }

      renderZeroShotReplay();
    };

    const dispatchPlugPlay = async () => {
      if (!pnpState.assets.length) await loadPlugPlayAssets();
      const activeDev = pnpState.assets[pnpState.activeIdx] || pnpState.assets[0];
      if (!activeDev) return;

      const custom = pnpState.customVariant;
      const baseDev = custom
        ? ((pnpState.allAssets || pnpState.assets).find((a) => a.descriptor_path === custom.descriptor_path) || activeDev)
        : activeDev;
      if (custom) {
        const matchIdx = pnpState.assets.slice(0, 4).findIndex((a) => a.descriptor_path === custom.descriptor_path);
        if (matchIdx >= 0) pnpState.activeIdx = matchIdx;
      }
      const targetPath = custom ? custom.descriptor_path : baseDev.descriptor_path;
      const overrides = custom ? { capacity: custom.capacity, power_limit: custom.power_limit } : null;
      const isOptimized = pnpState.policyEnabled && (Boolean(custom) || pnpState.plugged.has(pnpState.activeIdx));
      const descVec = custom
        ? buildDescVec(baseDev, custom.capacity, custom.power_limit)
        : buildDescVec(baseDev);

      const btn = UI.$("pnp-dispatch");
      const errBox = UI.$("pnp-error-banner");
      if (errBox) errBox.hidden = true;
      if (btn) { btn.disabled = true; btn.textContent = "Running…"; }

      try {
        if (!pnpState.tick) {
          const meta = await UI.api("/metadata");
          const am = meta.active_model || {};
          pnpState.modelId = am.model_id || "generalist_sac";
          if (!pnpState.selectedModelId) pnpState.selectedModelId = pnpState.modelId;
          pnpState.obsDim = am.observation_dim || 51;
        }
        pnpState.tick += 1;
        const obsLen = Math.max(1, pnpState.obsDim - descVec.length);
        const simHour = (18 + pnpState.tick) % 24;
        const observation = new Array(obsLen).fill(0);
        observation[0] = Number(pnpState.soc.toFixed(3));
        observation[1] = Number(pnpState.price.toFixed(3));
        observation[2] = Number((2.5 + 1.5 * Math.sin((Math.PI * simHour) / 12)).toFixed(3));
        observation[3] = Number(Math.sin((2 * Math.PI * simHour) / 24).toFixed(4));
        observation[4] = Number(Math.cos((2 * Math.PI * simHour) / 24).toFixed(4));
        observation[5] = 1.0;

        const chosenModel = pnpState.selectedModelId || pnpState.modelId;
        const [transferRes, predRes] = await Promise.all([
          UI.post("/demo/transfer", {
            descriptor_path: targetPath,
            overrides,
            scenario_id: "heatwave_peak",
            model_id: chosenModel || null,
          }),
          isOptimized
            ? UI.post("/predict", {
                observation,
                asset_descriptor: descVec,
                asset_family: baseDev.family,
                soc: pnpState.soc,
              })
            : Promise.resolve({
                action: [0.0],
                raw_action: [0.0],
                is_safe: true,
                was_projected: false,
                latency_ms: 0.0,
              }),
        ]);

        if (transferRes.model && transferRes.model.available === false && errBox) {
          errBox.hidden = false;
          errBox.textContent = `Model availability warning (${transferRes.model.model_id || "active"}): ${transferRes.model.error || "Checkpoint unavailable; showing baseline controllers only."}`;
        }

        pnpState.lastResult = predRes;
        pnpState.compat = transferRes.compatibility || {};
        pnpState.transfer = transferRes;
        renderPnpCompat(pnpState.compat);

        const pill = UI.$("pnp-telemetry-pill");
        if (pill) {
          const targetLabel = custom ? `${baseDev.label} (${custom.capacity} kWh / ${custom.power_limit} kW)` : activeDev.label;
          const tag = isOptimized ? (custom || !baseDev.in_training_set ? "Unseen Zero-Shot" : "Seen Asset") : "Usual Baseline";
          pill.textContent = `${tag}: ${targetLabel} · ${chosenModel}${isOptimized ? ` · ${predRes.latency_ms} ms` : ""}`;
        }
      } catch (e) {
        if (errBox) {
          errBox.hidden = false;
          errBox.textContent = `Plug & Play transfer error: ${e.message}`;
        }
        UI.toast(`Plug & Play transfer failed: ${e.message}`);
      } finally {
        if (btn) { btn.disabled = false; btn.textContent = "3 · Run Plug & Play"; }
      }
      renderPlugPlay();
    };

    UI.$("pnp-policy-mode").querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        pnpState.policyEnabled = b.dataset.pnpMode === "on";
        UI.$("pnp-policy-mode").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        dispatchPlugPlay();
      })
    );
    UI.$("pnp-soc").addEventListener("input", () => {
      pnpState.soc = Number(UI.$("pnp-soc").value) / 100;
      UI.$("pnp-soc-val").textContent = `${UI.$("pnp-soc").value}%`;
    });
    UI.$("pnp-soc").addEventListener("change", dispatchPlugPlay);
    UI.$("pnp-price").addEventListener("input", () => {
      pnpState.price = Number(UI.$("pnp-price").value);
      UI.$("pnp-price-val").textContent = `$${pnpState.price.toFixed(2)}`;
    });
    UI.$("pnp-price").addEventListener("change", dispatchPlugPlay);
    UI.$("pnp-model-sel")?.addEventListener("change", (ev) => {
      pnpState.selectedModelId = ev.target.value;
    });
    UI.$("pnp-compat-btn")?.addEventListener("click", runPlugPlayCompat);
    UI.$("pnp-dispatch").addEventListener("click", dispatchPlugPlay);
    UI.$("pnp-auto").addEventListener("click", () => {
      if (pnpTimer) {
        clearInterval(pnpTimer);
        pnpTimer = null;
        UI.$("pnp-auto").textContent = "Auto-Cycle";
        return;
      }
      UI.$("pnp-auto").textContent = "Stop Cycle";
      pnpTimer = setInterval(() => {
        if (!UI.$("pnp-canvas")) {
          clearInterval(pnpTimer);
          pnpTimer = null;
          return;
        }
        const total = Math.min(4, pnpState.assets.length);
        if (!total) return;
        const socCycle = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.80, 0.30, 0.50, 0.70];
        const nextSoc = socCycle[pnpState.tick % socCycle.length];
        const h = (18 + pnpState.tick) % 24;
        const nextPrice = (h >= 6 && h <= 9) || (h >= 17 && h <= 21) ? 0.28 : (h >= 10 && h <= 16) ? 0.14 : 0.08;
        pnpState.soc = nextSoc;
        pnpState.price = nextPrice;
        if (UI.$("pnp-soc")) UI.$("pnp-soc").value = String(Math.round(nextSoc * 100));
        if (UI.$("pnp-soc-val")) UI.$("pnp-soc-val").textContent = `${Math.round(nextSoc * 100)}%`;
        if (UI.$("pnp-price")) UI.$("pnp-price").value = String(nextPrice);
        if (UI.$("pnp-price-val")) UI.$("pnp-price-val").textContent = `$${nextPrice.toFixed(2)}`;
        pnpState.customVariant = null;
        pnpState.activeIdx = (pnpState.activeIdx + 1) % total;
        pnpState.plugged.add(pnpState.activeIdx);
        dispatchPlugPlay();
      }, 2200);
    });
    UI.$("pnp-var-btn").addEventListener("click", () => {
      const cap = Number(UI.$("pnp-var-cap").value);
      const pow = Number(UI.$("pnp-var-pow").value);
      if (!(cap > 0 && pow > 0)) {
        UI.toast("Capacity and power must be positive numbers.");
        return;
      }
      pnpState.customVariant = {
        descriptor_path: UI.$("pnp-var-base").value,
        capacity: cap,
        power_limit: pow,
      };
      dispatchPlugPlay();
    });
    UI.$("pnp-var-clear").addEventListener("click", () => {
      pnpState.customVariant = null;
      dispatchPlugPlay();
    });

    // ── Tab 3: Feeder Logic ────────────────────────────────────────────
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
