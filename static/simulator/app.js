/*
 * Energy RL Controller presentation simulator.
 * Every number on screen comes from the serving API (/demo/*, /predict,
 * /shadow/telemetry, /district/coordinate). Nothing is computed or invented client-side
 * except cumulative sums of the hourly values the API returns.
 */
(() => {
  "use strict";

  const API = new URLSearchParams(location.search).get("api") || "";
  const CTRL = {
    no_control: { label: "No control", color: "var(--c-none)", dash: true },
    tou_rbc: { label: "Price rule", color: "var(--c-rbc)" },
    rl_policy: { label: "Trained model", color: "var(--c-rl)" },
    plug_and_charge: { label: "Plug-and-charge", color: "var(--c-none)", dash: true },
  };
  const VERDICT = {
    direct_transfer: { label: "Works as-is", color: "var(--good)" },
    adapter_based_transfer: { label: "May need scaling", color: "var(--accent)" },
    few_shot_adaptation: { label: "Needs more examples", color: "var(--warn)" },
    rejected: { label: "Not suitable", color: "var(--bad)" },
  };
  const FIT_DIMENSIONS = {
    observation: "Input readings",
    action_space: "Available actions",
    dynamics: "Asset behavior",
    constraints: "Safety limits",
    timescale: "Response time",
  };
  const $ = (id) => document.getElementById(id);
  const hh = (h) => String(((h % 24) + 24) % 24).padStart(2, "0") + ":00";
  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : Number(v).toFixed(d));
  const pct = (r) => {
    if (r === null || r === undefined) return "n/a";
    if (Math.abs(r - 1) < 5e-4) return "baseline";
    return `${r < 1 ? "-" : "+"}${Math.abs((1 - r) * 100).toFixed(1)}%`;
  };

  // ── HTTP ────────────────────────────────────────────────────────────────
  async function api(path, opts = {}) {
    const res = await fetch(API + path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const text = await res.text();
    let body;
    try { body = JSON.parse(text); } catch { body = { detail: text }; }
    if (!res.ok) throw new Error(`${path} returned ${res.status}: ${body.detail || text}`);
    return body;
  }
  const post = (path, payload) => api(path, { method: "POST", body: JSON.stringify(payload) });

  function toast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.remove("show"), 5000);
  }

  // ── SVG chart helper ────────────────────────────────────────────────────
  const NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs = {}, parent) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }
  function niceRange(vals, padFrac = 0.1, includeZero = true) {
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (includeZero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    if (hi === lo) { hi += 1; lo -= includeZero ? 0 : 1; }
    const pad = (hi - lo) * padFrac;
    return [lo < 0 ? lo - pad : lo, hi + pad];
  }

  /**
   * Draw a 24-slot chart.
   * opts.hours: x labels (array of hour numbers, length n)
   * opts.series: [{values, color, dash, type: line|step|bar, axis: left|right, upto, width}]
   * opts.refs: [{y, color, label, axis}]
   * opts.playhead: index or null
   */
  function drawChart(container, opts) {
    const W = Math.max(320, container.clientWidth), H = container.clientHeight || 240;
    const m = { l: 44, r: opts.rightLabel ? 46 : 12, t: opts.leftLabel || opts.rightLabel ? 24 : 12, b: 26 };
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const n = opts.hours.length;
    const bw = pw / n;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.aria || "chart" });

    const left = opts.series.filter((s) => s.axis !== "right");
    const right = opts.series.filter((s) => s.axis === "right");
    const lRange = opts.yRange || niceRange(left.flatMap((s) => s.values).concat((opts.refs || []).filter((r) => r.axis !== "right").map((r) => r.y)), 0.1, opts.includeZero !== false);
    const rRange = right.length ? (opts.y2Range || niceRange(right.flatMap((s) => s.values), 0.15, true)) : null;
    const x = (i) => m.l + (i + 0.5) * bw;
    const yL = (v) => m.t + ph - ((v - lRange[0]) / (lRange[1] - lRange[0])) * ph;
    const yR = rRange ? (v) => m.t + ph - ((v - rRange[0]) / (rRange[1] - rRange[0])) * ph : yL;

    // grid + left ticks
    for (let k = 0; k <= 4; k++) {
      const v = lRange[0] + ((lRange[1] - lRange[0]) * k) / 4;
      const y = yL(v);
      el("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: "var(--border)", "stroke-width": 1, opacity: 0.6 }, svg);
      el("text", { x: m.l - 8, y: y + 4, "text-anchor": "end" }, svg).textContent = (opts.yFmt || ((d) => d.toFixed(1)))(v);
      if (rRange) {
        const v2 = rRange[0] + ((rRange[1] - rRange[0]) * k) / 4;
        el("text", { x: m.l + pw + 8, y: y + 4, "text-anchor": "start" }, svg).textContent = (opts.y2Fmt || ((d) => d.toFixed(2)))(v2);
      }
    }
    if (lRange[0] < 0 && lRange[1] > 0) {
      el("line", { x1: m.l, x2: m.l + pw, y1: yL(0), y2: yL(0), stroke: "var(--muted)", "stroke-width": 1 }, svg);
    }
    if (opts.leftLabel) {
      el("text", { x: 4, y: 10, "text-anchor": "start" }, svg).textContent = opts.leftLabel;
    }
    if (opts.rightLabel) {
      el("text", { x: W - 4, y: 10, "text-anchor": "end" }, svg).textContent = opts.rightLabel;
    }
    opts.hours.forEach((h, i) => {
      if (i % 3 === 0) el("text", { x: x(i), y: H - 8, "text-anchor": "middle" }, svg).textContent = String(h).padStart(2, "0");
    });

    // optional shaded bands (e.g. peak tariff hours)
    (opts.bands || []).forEach((b) => {
      el("rect", { x: m.l + b.from * bw, y: m.t, width: (b.to - b.from + 1) * bw, height: ph, fill: b.color, opacity: b.opacity || 0.08 }, svg);
    });

    // playhead
    if (opts.playhead !== null && opts.playhead !== undefined && opts.playhead >= 0) {
      el("rect", { x: m.l + opts.playhead * bw, y: m.t, width: bw, height: ph, fill: "var(--accent)", opacity: 0.12 }, svg);
    }

    for (const s of opts.series) {
      const y = s.axis === "right" ? yR : yL;
      const upto = s.upto === undefined ? n - 1 : s.upto;
      if (upto < 0) continue;
      const vals = s.values.slice(0, upto + 1);
      if (s.type === "bar") {
        const w = bw * (s.barWidth || 0.62);
        const off = (s.barOffset || 0) * bw;
        vals.forEach((v, i) => {
          const y0 = y(0), y1 = y(v);
          el("rect", {
            x: x(i) - w / 2 + off, y: Math.min(y0, y1), width: w, height: Math.max(1, Math.abs(y1 - y0)),
            fill: typeof s.color === "function" ? s.color(v, i) : s.color, rx: 2, opacity: s.opacity || 0.9,
          }, svg);
        });
      } else {
        let d = "";
        vals.forEach((v, i) => {
          if (s.type === "step") {
            const x0 = m.l + i * bw, x1 = m.l + (i + 1) * bw;
            d += `${i === 0 ? "M" : "L"}${x0},${y(v)} L${x1},${y(v)} `;
          } else {
            d += `${i === 0 ? "M" : "L"}${x(i)},${y(v)} `;
          }
        });
        el("path", {
          d, fill: "none", stroke: s.color, "stroke-width": s.width || 2.2,
          "stroke-dasharray": s.dash ? "6 5" : "none", "stroke-linejoin": "round", "stroke-linecap": "round",
        }, svg);
        if (s.dots) {
          const i = vals.length - 1;
          el("circle", { cx: x(i), cy: y(vals[i]), r: 3.5, fill: s.color }, svg);
        }
      }
    }
    for (const r of opts.refs || []) {
      const y = r.axis === "right" ? yR(r.y) : yL(r.y);
      el("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: r.color, "stroke-width": 1.5, "stroke-dasharray": "3 4" }, svg);
      if (r.label) el("text", { x: m.l + pw - 4, y: y - 5, "text-anchor": "end", fill: r.color, style: `fill:${r.color}` }, svg).textContent = r.label;
    }
    if (opts.markers) {
      opts.markers.forEach((mk) => {
        const xi = m.l + mk.index * bw + (mk.edge === "end" ? bw : 0);
        el("line", { x1: xi, x2: xi, y1: m.t, y2: m.t + ph, stroke: mk.color, "stroke-width": 1.5, "stroke-dasharray": "2 3" }, svg);
        el("text", { x: xi + 4, y: m.t + 12, style: `fill:${mk.color}` }, svg).textContent = mk.label;
      });
    }
    container.replaceChildren(svg);
  }

  function legend(container, items) {
    container.innerHTML = items
      .map((it) => `<span><i class="${it.box ? "box" : it.dash ? "dash" : ""}" style="${it.box ? "background" : "border-top-color"}:${it.color}"></i>${it.label}</span>`)
      .join("");
  }

  // ── Header: API + model status ──────────────────────────────────────────
  async function refreshStatus() {
    try {
      const meta = await api("/metadata");
      $("apiDot").className = "dot ok";
      $("modelLabel").textContent = `Serving ${meta.active_model.model_id || "no model"}`;
    } catch (e) {
      $("apiDot").className = "dot err";
      $("modelLabel").textContent = "API unreachable";
    }
  }

  // ── Tabs ────────────────────────────────────────────────────────────────
  document.querySelectorAll(".tab").forEach((t) =>
    t.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
      document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${t.dataset.tab}`));
      if (t.dataset.tab === "transfer" && !transfer.loaded) loadAssets();
      if (t.dataset.tab === "feeder" && !feeder.data) loadFeeder();
      redrawAll();
    })
  );

  // ═══════════════════ A. 24-hour replay ═══════════════════
  const replay = { data: null, hour: -1, timer: null, focus: "rl_policy", scenarios: [] };

  async function loadScenarios() {
    const { scenarios } = await api("/demo/scenarios");
    replay.scenarios = scenarios;
    $("scenarioSel").innerHTML = scenarios.map((s) => `<option value="${s.id}">${s.label}</option>`).join("");
    $("scenarioSel").value = "heatwave_peak";
  }

  async function runReplay() {
    stopReplay();
    const scenario_id = $("scenarioSel").value;
    const initial_soc = Number($("socInput").value) / 100;
    const sc = replay.scenarios.find((s) => s.id === scenario_id);
    $("scenarioDesc").textContent = sc ? `${sc.description} Scenario inputs are synthetic.` : "";
    try {
      replay.data = await post("/demo/replay", { scenario_id, initial_soc });
    } catch (e) {
      toast(e.message);
      return;
    }
    if (!replay.data.controllers.rl_policy) {
      toast("The trained model is not available. Showing the two reference controls instead.");
      if (replay.focus === "rl_policy") setFocus("tou_rbc");
    }
    const m = replay.data.model;
    $("replayNote").innerHTML =
      `Each row comes from stepping <code>BatteryStorageEnv</code> (${replay.data.asset.capacity} kWh, ${replay.data.asset.power_limit} kW) through the same 24 synthetic hours. ` +
      `Model in use: <code>${m.model_id || "none"}</code>. Its requested action is limited before it reaches the battery. ` +
      `"Safety limits reached" counts hours when the battery could not safely follow the requested action.`;
    replay.hour = -1;
    renderReplay();
  }

  function stopReplay() {
    clearInterval(replay.timer);
    replay.timer = null;
    $("playBtn").textContent = replay.hour >= 23 ? "Replay" : "Play";
  }

  function playReplay() {
    if (!replay.data) return;
    if (replay.timer) { stopReplay(); return; }
    if (replay.hour >= 23) replay.hour = -1;
    $("playBtn").textContent = "Pause";
    replay.timer = setInterval(() => {
      replay.hour += 1;
      renderReplay();
      if (replay.hour >= 23) stopReplay();
    }, Number($("speedSel").value));
  }

  function setFocus(ctrl) {
    replay.focus = ctrl;
    document.querySelectorAll("#focusSeg button").forEach((b) => b.classList.toggle("on", b.dataset.ctrl === ctrl));
    renderReplay();
  }

  function renderReplay() {
    const d = replay.data;
    if (!d) return;
    const hours = d.scenario.price.map((_, i) => i);
    const H = replay.hour;
    const showUpto = H < 0 ? -1 : H;
    $("clock").textContent = H < 0 ? "Ready" : hh(H);
    const ctrls = Object.keys(d.controllers);
    const peakHours = hours.filter((h) => d.scenario.price[h] >= Math.max(...d.scenario.price) - 1e-9);
    const bands = contiguous(peakHours).map(([a, b]) => ({ from: a, to: b, color: "var(--bad)", opacity: 0.07 }));

    // Chart 1: tariff + battery kW of the focused controller
    const focus = d.controllers[replay.focus] ? replay.focus : ctrls[ctrls.length - 1];
    const fSeries = d.controllers[focus].series;
    const kwMax = d.asset.power_limit * 1.1;
    drawChart($("chartAction"), {
      hours, bands, playhead: H,
      yRange: [-kwMax, kwMax], leftLabel: "battery kW", rightLabel: "$/kWh",
      series: [
        { values: fSeries.map((r) => r.battery_kw), type: "bar", upto: showUpto,
          color: (v) => (v >= 0 ? "var(--good)" : "var(--c-rbc)") },
        { values: d.scenario.price, type: "step", axis: "right", color: "var(--c-price)", width: 2 },
      ],
      y2Range: [0, Math.max(...d.scenario.price) * 1.25],
      aria: "Tariff and battery power",
    });
    legend($("legendAction"), [
      { label: "Tariff", color: "var(--c-price)" },
      { label: `Charging (${CTRL[focus].label})`, color: "var(--good)", box: true },
      { label: "Discharging", color: "var(--c-rbc)", box: true },
    ]);

    // Chart 2: grid import overlay
    const gridVals = ctrls.flatMap((c) => d.controllers[c].series.map((r) => r.grid_kw));
    drawChart($("chartGrid"), {
      hours, bands, playhead: H, leftLabel: "grid kW",
      yRange: niceRange(gridVals, 0.12, true),
      series: ctrls.map((c) => ({
        values: d.controllers[c].series.map((r) => r.grid_kw), color: CTRL[c].color, dash: CTRL[c].dash,
        upto: showUpto, dots: true, width: c === "rl_policy" ? 2.8 : 2,
      })),
      refs: ctrls.map((c) => {
        const s = d.controllers[c].series.slice(0, showUpto + 1).map((r) => r.grid_kw);
        return s.length ? { y: Math.max(...s), color: CTRL[c].color } : null;
      }).filter(Boolean),
      aria: "Grid import by controller",
    });
    legend($("legendGrid"), ctrls.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));

    // Chart 3: SOC
    drawChart($("chartSoc"), {
      hours, playhead: H, leftLabel: "Battery %", yRange: [0, 100], yFmt: (v) => v.toFixed(0),
      series: ctrls.map((c) => ({
        values: d.controllers[c].series.map((r) => r.soc * 100), color: CTRL[c].color, dash: CTRL[c].dash,
        upto: showUpto, dots: true,
      })),
      refs: [{ y: 95, color: "var(--muted)", label: "Max 95%" }, { y: 10, color: "var(--muted)", label: "Min 10%" }],
      aria: "Battery state of charge",
    });
    legend($("legendSoc"), ctrls.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));

    renderScore(d, showUpto);
  }

  function renderScore(d, upto) {
    $("scoreHour").textContent = upto < 0 ? "press Play" : upto >= 23 ? "full day" : `through ${hh(upto)}`;
    const agg = {};
    for (const [c, v] of Object.entries(d.controllers)) {
      const rows = v.series.slice(0, upto + 1);
      agg[c] = {
        cost: rows.reduce((a, r) => a + r.cost_usd, 0),
        peak: rows.length ? Math.max(...rows.map((r) => r.grid_kw)) : 0,
        proj: rows.filter((r) => r.projected).length,
      };
    }
    const base = agg.no_control;
    const cell = (val, ref, digits, unit) => {
      if (upto < 0) return `<td>-</td><td>-</td>`;
      const r = ref ? val / ref : null;
      const cls = r === null || Math.abs(r - 1) < 1e-6 ? "" : r < 1 ? "good" : "bad";
      return `<td>${unit}${fmt(val, digits)}</td><td class="${cls}">${r === null ? "-" : pct(r)}</td>`;
    };
    let html = `<tr><th>Control method</th><th>Cost</th><th>vs doing nothing</th><th>Peak power</th><th>vs doing nothing</th><th>Safety limits reached</th></tr>`;
    for (const [c, a] of Object.entries(agg)) {
      html += `<tr><td><span class="swatch" style="background:${CTRL[c].color}"></span>${CTRL[c].label}</td>` +
        cell(a.cost, base.cost, 2, "$") + cell(a.peak, base.peak, 2, "") +
        `<td>${upto < 0 ? "-" : a.proj}</td></tr>`;
    }
    $("scoreTable").innerHTML = html;
  }

  function contiguous(list) {
    const out = [];
    list.forEach((h) => {
      const last = out[out.length - 1];
      if (last && h === last[1] + 1) last[1] = h; else out.push([h, h]);
    });
    return out;
  }

  $("scenarioSel").addEventListener("change", runReplay);
  $("socInput").addEventListener("input", () => ($("socVal").textContent = `${$("socInput").value}%`));
  $("socInput").addEventListener("change", runReplay);
  $("playBtn").addEventListener("click", playReplay);
  $("resetBtn").addEventListener("click", () => { stopReplay(); replay.hour = -1; renderReplay(); $("playBtn").textContent = "Play"; });
  document.querySelectorAll("#focusSeg button").forEach((b) => b.addEventListener("click", () => setFocus(b.dataset.ctrl)));

  // ═══════════════════ B. Asset transfer & safety ═══════════════════
  const transfer = { loaded: false, assets: [], selected: null, data: null };

  async function loadAssets() {
    try {
      const { assets } = await api("/demo/assets");
      transfer.assets = assets;
      transfer.loaded = true;
    } catch (e) { toast(e.message); return; }
    const card = (a) => `<button class="asset" data-path="${a.descriptor_path}">
        <div class="a-name">${a.asset_id.replaceAll("_", " ")}</div>
        <div class="a-meta">${a.family.replaceAll("_", " ")} &middot; ${a.capacity} kWh &middot; ${a.power_limit} kW${a.replay_supported ? "" : " &middot; compatibility only"}</div>
      </button>`;
    $("assetList").innerHTML =
      `<div class="asset-group">Used in training</div>` + transfer.assets.filter((a) => a.in_training_set).map(card).join("") +
      `<div class="asset-group">Not used in training</div>` + transfer.assets.filter((a) => !a.in_training_set).map(card).join("");
    $("assetList").querySelectorAll(".asset").forEach((b) => b.addEventListener("click", () => runTransfer(b.dataset.path)));
    const replayable = transfer.assets.filter((a) => a.replay_supported);
    $("variantBase").innerHTML = replayable.map((a) => `<option value="${a.descriptor_path}">${a.asset_id.replaceAll("_", " ")}</option>`).join("");
    const ev = replayable.find((a) => a.family === "electric_vehicle_storage");
    if (ev) $("variantBase").value = ev.descriptor_path;
    const first = transfer.assets.find((a) => !a.in_training_set && a.replay_supported) || transfer.assets[0];
    if (first) runTransfer(first.descriptor_path);
  }

  async function runTransfer(path, overrides) {
    $("assetList").querySelectorAll(".asset").forEach((b) => b.classList.toggle("on", !overrides && b.dataset.path === path));
    try {
      transfer.data = await post("/demo/transfer", { descriptor_path: path, overrides: overrides || null, scenario_id: "training_day" });
    } catch (e) { toast(e.message); return; }
    renderTransfer();
  }

  function renderTransfer() {
    const t = transfer.data;
    if (!t) return;
    $("transferTitle").textContent = t.asset.asset_id.replaceAll("_", " ");
    const badge = $("transferBadge");
    badge.textContent = t.in_training_set ? "Used in training" : "New to model · no retraining";
    badge.className = `badge ${t.in_training_set ? "seen" : "unseen"}`;
    drawGauge($("gauge"), t.compatibility.overall_score, t.compatibility.verdict);
    $("dims").innerHTML = Object.entries(t.compatibility.dimension_scores)
      .map(([k, v]) => `<div class="dim-row"><span>${FIT_DIMENSIONS[k] || k.replaceAll("_", " ")}</span><div class="dim-bar"><div style="width:${Math.max(0, Math.min(1, v)) * 100}%"></div></div><span>${fmt(v, 2)}</span></div>`)
      .join("");
    $("compatNote").textContent =
      `Fit score ${fmt(t.compatibility.overall_score, 2)} out of 1 (higher means a closer match). ` +
      `Closest training example: ${t.compatibility.nearest_train_asset}. Estimated performance gap: ${fmt(t.compatibility.predicted_transfer_gap, 3)}. ` +
      (t.compatibility.warnings || []).slice(0, 2).join(" ");

    const chart = $("chartTransfer");
    if (t.replay_kind === "ev") renderEv(t);
    else if (t.replay_kind === "storage") renderStorageTransfer(t);
    else {
      $("transferChartTitle").textContent = "Test without retraining";
      chart.innerHTML = `<p class="muted" style="padding:20px">There is no simulator for the "${t.asset.family}" family in this demo, so only the compatibility assessment is shown.</p>`;
      $("legendTransfer").innerHTML = "";
      $("transferTable").innerHTML = "";
    }
  }

  function renderEv(t) {
    const r = t.replay;
    const ctrls = Object.keys(r.controllers);
    const any = r.controllers[ctrls[0]].series;
    const hours = any.map((x) => x.hour);
    $("transferChartTitle").textContent = `Overnight charging: arrives ${hh(r.session.arrival_hour)}, departs ${hh(r.session.departure_hour)}`;
    drawChart($("chartTransfer"), {
      hours, yRange: [0, 100], leftLabel: "Battery %", yFmt: (v) => v.toFixed(0),
      series: ctrls.map((c) => ({ values: r.controllers[c].series.map((x) => x.soc * 100), color: CTRL[c].color, dash: CTRL[c].dash, dots: true })),
      refs: [{ y: r.session.target_soc * 100, color: "var(--good)", label: `Target ${Math.round(r.session.target_soc * 100)}% at departure` }],
      aria: "EV state of charge",
    });
    legend($("legendTransfer"), ctrls.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));
    let html = `<tr><th>Control method</th><th>Battery at departure</th><th>Energy still needed</th><th>Cost</th><th>Peak power</th></tr>`;
    for (const c of ctrls) {
      const s = r.controllers[c].summary;
      html += `<tr><td><span class="swatch" style="background:${CTRL[c].color}"></span>${CTRL[c].label}</td>` +
        `<td>${fmt(s.final_soc * 100, 0)}%</td><td class="${s.unserved_energy_kwh > 0 ? "bad" : "good"}">${fmt(s.unserved_energy_kwh, 1)}</td>` +
        `<td>$${fmt(s.total_cost_usd, 2)}</td><td>${fmt(s.peak_charge_kw, 1)}</td></tr>`;
    }
    $("transferTable").innerHTML = html;
  }

  function renderStorageTransfer(t) {
    const r = t.replay;
    const ctrls = Object.keys(r.controllers);
    const hours = r.scenario.price.map((_, i) => i);
    $("transferChartTitle").textContent = `Grid import on the ${r.scenario.label.toLowerCase()}`;
    drawChart($("chartTransfer"), {
      hours, leftLabel: "grid kW",
      yRange: niceRange(ctrls.flatMap((c) => r.controllers[c].series.map((x) => x.grid_kw)), 0.12, true),
      series: ctrls.map((c) => ({ values: r.controllers[c].series.map((x) => x.grid_kw), color: CTRL[c].color, dash: CTRL[c].dash })),
      aria: "Grid import",
    });
    legend($("legendTransfer"), ctrls.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));
    let html = `<tr><th>Control method</th><th>Cost vs doing nothing</th><th>Peak vs doing nothing</th><th>Safety limits reached</th></tr>`;
    for (const c of ctrls) {
      const s = r.controllers[c].summary;
      const cls = (v) => (v === null || Math.abs(v - 1) < 1e-6 ? "" : v < 1 ? "good" : "bad");
      html += `<tr><td><span class="swatch" style="background:${CTRL[c].color}"></span>${CTRL[c].label}</td>` +
        `<td class="${cls(s.cost_ratio)}">${fmt(s.cost_ratio, 3)}</td><td class="${cls(s.peak_ratio)}">${fmt(s.peak_ratio, 3)}</td><td>${s.projected_steps}</td></tr>`;
    }
    $("transferTable").innerHTML = html;
  }

  function drawGauge(container, score, verdict) {
    const W = 220, H = 140, cx = 110, cy = 118, R = 92;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Compatibility ${score}` });
    const pt = (v, r) => {
      const a = Math.PI * (1 - v);
      return [cx + r * Math.cos(a), cy - r * Math.sin(a)];
    };
    const arc = (a, b, opacity) => {
      const [x0, y0] = pt(a, R), [x1, y1] = pt(b, R);
      el("path", { d: `M${x0},${y0} A${R},${R} 0 0 1 ${x1},${y1}`, stroke: "var(--ink)", "stroke-width": 10, fill: "none", opacity }, svg);
    };
    // Verdict bands: rejected < 0.40 < few-shot < 0.55 < adapter < 0.75 < direct
    arc(0, 0.395, 0.12);
    arc(0.405, 0.545, 0.3);
    arc(0.555, 0.745, 0.55);
    arc(0.755, 1, 0.95);
    const [nx, ny] = pt(Math.max(0, Math.min(1, score)), R - 22);
    el("line", { x1: cx, y1: cy, x2: nx, y2: ny, stroke: "var(--text)", "stroke-width": 3, "stroke-linecap": "round" }, svg);
    el("circle", { cx, cy, r: 5, fill: "var(--text)" }, svg);
    const v = VERDICT[verdict] || { label: verdict, color: "var(--text)" };
    const t1 = el("text", { x: cx, y: cy - 28, "text-anchor": "middle", "font-size": 26, "font-weight": 700, fill: "var(--text)" }, svg);
    t1.textContent = fmt(score, 2);
    const t2 = el("text", { x: cx, y: H - 2, "text-anchor": "middle", "font-size": 13, "font-weight": 600, fill: v.color }, svg);
    t2.textContent = v.label;
    container.replaceChildren(svg);
  }

  $("variantBtn").addEventListener("click", () => {
    const cap = Number($("variantCap").value), pow = Number($("variantPow").value);
    if (!(cap > 0 && pow > 0)) { toast("Capacity and power must be positive numbers."); return; }
    runTransfer($("variantBase").value, { capacity: cap, power_limit: pow });
  });

  // Chaos panel
  function logEvent(kind, html) {
    const li = document.createElement("li");
    li.className = kind;
    li.innerHTML = `<time>${new Date().toLocaleTimeString()}</time>${html}`;
    $("eventLog").prepend(li);
  }

  async function withBusy(btn, fn) {
    btn.disabled = true;
    try { await fn(); } catch (e) { logEvent("alert", `Request failed: ${e.message}`); } finally { btn.disabled = false; }
  }

  $("nanBtn").addEventListener("click", () => withBusy($("nanBtn"), async () => {
    const desc = [10.0, 5.0, 0.92, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0];
    const obs = new Array(42).fill(0);
    obs.splice(0, 6, 0.5, 0.28, 3.1, 0, 1, 1);
    // JSON has no NaN literal; FastAPI's parser accepts the bare token, so build the body by hand.
    const body = `{"observation": [${obs.map((v, i) => (i === 2 ? "NaN" : v)).join(", ")}], ` +
      `"asset_descriptor": [${desc.join(", ")}], "asset_family": "battery_storage"}`;
    const res = await fetch(API + "/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body });
    const r = await res.json();
    if (!res.ok) throw new Error(`/predict returned ${res.status}: ${r.detail}`);
    logEvent(r.is_safe ? "warn" : "alert",
      `<strong>${r.is_safe ? "Action returned" : "Safe fallback used"}</strong> &middot; action ${JSON.stringify(r.action)} &middot; ${r.explanation} (${fmt(r.latency_ms, 1)} ms)`);
  }));

  $("staleBtn").addEventListener("click", () => withBusy($("staleBtn"), async () => {
    const r = await post("/shadow/telemetry", {
      timestamp: Date.now() / 1000 - 420,
      asset_id: "demo_battery_01",
      sensor_readings: { soc: 0.5, electricity_price: 0.28, power_kw: 3.1 },
    });
    logEvent(r.is_fallback ? "alert" : "warn",
      `<strong>${r.is_fallback ? "Safe fallback used" : "Sensor data accepted"}</strong> &middot; ${r.fallback_reason || "No safety issue found"} &middot; safe action ${JSON.stringify(r.policy_action)}`);
  }));

  const syncProbeLabels = () => {
    $("pSocVal").textContent = `${$("pSoc").value}%`;
    const a = Number($("pAct").value);
    $("pActVal").textContent = `${a >= 0 ? "+" : ""}${a.toFixed(2)}`;
  };
  $("pSoc").addEventListener("input", syncProbeLabels);
  $("pAct").addEventListener("input", syncProbeLabels);

  $("projectBtn").addEventListener("click", () => withBusy($("projectBtn"), async () => {
    const r = await post("/demo/safety/project", { soc: Number($("pSoc").value) / 100, requested_action: Number($("pAct").value) });
    const stage = (name, val, hit) => `<div class="stage-row ${hit ? "hit" : ""}"><span>${name}</span><span class="s-val">${val}</span></div>`;
    $("projection-out").innerHTML =
      stage("Requested action", `${r.raw_action >= 0 ? "+" : ""}${fmt(r.raw_action, 2)}`, false) +
      stage(r.output_bound_engaged ? "Controller limit: reduced" : "Controller limit: ok", `${fmt(r.bounded_action, 2)} = ${fmt(r.requested_kw, 2)} kW`, r.output_bound_engaged) +
      stage(r.feasibility_projection_engaged ? `Battery limit ${r.soc_limits[0] * 100}-${r.soc_limits[1] * 100}%: reduced` : "Battery limit: ok", `${fmt(r.executed_kw, 2)} kW allowed`, r.feasibility_projection_engaged) +
      stage("Battery level", `${fmt(r.soc_before * 100, 1)}% to ${fmt(r.soc_after * 100, 1)}%`, false);
    const engaged = r.output_bound_engaged || r.feasibility_projection_engaged;
    logEvent(engaged ? "warn" : "ok",
      `<strong>${engaged ? "Safety limit applied" : "Request within safe limits"}</strong> &middot; requested ${fmt(r.raw_action, 2)}, allowed ${fmt(r.executed_kw, 2)} kW (${fmt(r.curtailed_kw, 2)} kW reduced)`);
  }));

  // ═══════════════════ C. Neighbourhood feeder ═══════════════════
  const feeder = { data: null, hour: 18, coord: "on", timer: null };
  const BUILDINGS = [
    { id: "bldg_residential_01", label: "Homes + battery", short: "Residential" },
    { id: "bldg_commercial_02", label: "Office + 50 kW chiller", short: "Commercial" },
    { id: "bldg_ev_depot_03", label: "EV depot", short: "EV depot" },
  ];

  async function loadFeeder() {
    const cap = Number($("capInput").value);
    const surge = $("demandSel").value === "surge";
    try {
      const calls = Array.from({ length: 24 }, (_, h) => {
        const body = { hour: h, feeder_capacity_kw: cap };
        if (surge && h >= 17 && h <= 21) body.requested_actions = Object.fromEntries(BUILDINGS.map((b) => [b.id, 1.0]));
        return post("/district/coordinate", body);
      });
      feeder.data = await Promise.all(calls);
    } catch (e) { toast(e.message); return; }
    renderFeeder();
  }

  function renderFeeder() {
    const d = feeder.data;
    if (!d) return;
    const h = feeder.hour;
    const r = d[h];
    const on = feeder.coord === "on";
    const cap = r.feeder_capacity_kw;
    const total = on ? r.coordinated_demand_kw : r.uncoordinated_demand_kw;
    const overload = total > cap + 1e-6;
    $("feederClock").textContent = hh(h);

    // schematic
    const W = 640, H = 400;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Feeder schematic" });
    const tx = W / 2, ty = 70;
    const stateColor = overload ? "var(--bad)" : total > cap * 0.85 ? "var(--warn)" : "var(--good)";
    // transformer
    el("rect", { x: tx - 110, y: ty - 48, width: 220, height: 96, rx: 12, fill: "var(--panel-2)", stroke: stateColor, "stroke-width": 2 }, svg);
    el("text", { x: tx, y: ty - 24, "text-anchor": "middle", "font-size": 12, fill: "var(--muted)" }, svg).textContent = "Neighbourhood transformer";
    el("text", { x: tx, y: ty + 4, "text-anchor": "middle", "font-size": 24, "font-weight": 700, fill: stateColor }, svg).textContent = `${fmt(total, 1)} kW`;
    el("text", { x: tx, y: ty + 26, "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: stateColor }, svg).textContent =
      overload ? `OVERLOAD (limit ${cap} kW)` : `SAFE (limit ${cap} kW)`;
    // load bar
    const bx = tx - 90, bw = 180, frac = Math.min(1.4, total / cap) / 1.4;
    el("rect", { x: bx, y: ty + 34, width: bw, height: 6, rx: 3, fill: "var(--border)" }, svg);
    el("rect", { x: bx, y: ty + 34, width: bw * frac, height: 6, rx: 3, fill: stateColor }, svg);
    el("line", { x1: bx + bw / 1.4, x2: bx + bw / 1.4, y1: ty + 30, y2: ty + 44, stroke: "var(--text)", "stroke-width": 2 }, svg);

    BUILDINGS.forEach((b, i) => {
      const bd = r.building_dispatches[b.id] || {};
      const kw = on ? bd.coordinated_net_kw : Math.max(0, bd.unconstrained_net_kw);
      const bxC = 110 + i * 210, byC = 300;
      const width = 1.5 + Math.min(10, (kw || 0) / 6);
      el("path", { d: `M${bxC},${byC - 50} C${bxC},${ty + 120} ${tx},${ty + 110} ${tx},${ty + 48}`, stroke: "var(--border)", "stroke-width": width + 4, fill: "none" }, svg);
      el("path", { class: "flow", d: `M${bxC},${byC - 50} C${bxC},${ty + 120} ${tx},${ty + 110} ${tx},${ty + 48}`, stroke: stateColor, "stroke-width": width, fill: "none", opacity: 0.9 }, svg);
      el("rect", { x: bxC - 85, y: byC - 50, width: 170, height: 96, rx: 10, fill: "var(--panel-2)", stroke: "var(--border)" }, svg);
      el("text", { x: bxC, y: byC - 28, "text-anchor": "middle", "font-size": 12, fill: "var(--muted)" }, svg).textContent = b.label;
      el("text", { x: bxC, y: byC + 2, "text-anchor": "middle", "font-size": 20, "font-weight": 700, fill: "var(--text)" }, svg).textContent = `${fmt(kw, 1)} kW`;
      const asset = bd.requested_asset_kw || 0;
      const sub = on && overload === false && r.is_constrained && asset > 0
        ? `reduced from ${fmt(asset, 1)} kW`
        : `requested ${asset >= 0 ? "+" : ""}${fmt(asset, 1)} kW`;
      el("text", { x: bxC, y: byC + 26, "text-anchor": "middle", "font-size": 11, fill: "var(--muted)" }, svg).textContent = sub;
    });
    el("text", { x: 12, y: H - 10, "font-size": 11, fill: "var(--muted)" }, svg).textContent =
      `Voltage ${fmt(r.voltage_stability_pu, 3)} pu · power reduced ${fmt(r.curtailment_kw, 1)} kW · ${h >= 17 && h <= 21 ? "peak-price period" : h >= 6 && h <= 9 ? "peak-price period" : h >= 10 && h <= 16 ? "daytime price period" : "off-peak period"}`;
    $("schematic").replaceChildren(svg);

    // chart
    const hours = d.map((x) => x.hour);
    drawChart($("chartFeeder"), {
      hours, playhead: h, leftLabel: "Grid power (kW)",
      yRange: niceRange(d.flatMap((x) => [x.uncoordinated_demand_kw, x.coordinated_demand_kw, cap]), 0.1, true),
      series: [
        { values: d.map((x) => x.uncoordinated_demand_kw), color: "var(--bad)", dash: true, width: on ? 1.6 : 2.6 },
        { values: d.map((x) => x.coordinated_demand_kw), color: "var(--good)", width: on ? 2.6 : 1.6 },
      ],
      refs: [{ y: cap, color: "var(--text)", label: `limit ${cap} kW` }],
      aria: "Feeder load",
    });
    legend($("legendFeeder"), [
      { label: "Without coordinator", color: "var(--bad)", dash: true },
      { label: "With coordinator", color: "var(--good)" },
    ]);
  }

  $("feederHour").addEventListener("input", () => { feeder.hour = Number($("feederHour").value); renderFeeder(); });
  $("capInput").addEventListener("input", () => ($("capVal").textContent = `${$("capInput").value} kW`));
  $("capInput").addEventListener("change", loadFeeder);
  $("demandSel").addEventListener("change", loadFeeder);
  document.querySelectorAll("#coordSeg button").forEach((b) =>
    b.addEventListener("click", () => {
      feeder.coord = b.dataset.coord;
      document.querySelectorAll("#coordSeg button").forEach((x) => x.classList.toggle("on", x === b));
      renderFeeder();
    })
  );
  $("feederPlay").addEventListener("click", () => {
    if (feeder.timer) { clearInterval(feeder.timer); feeder.timer = null; $("feederPlay").textContent = "Play"; return; }
    $("feederPlay").textContent = "Pause";
    feeder.timer = setInterval(() => {
      feeder.hour = (feeder.hour + 1) % 24;
      $("feederHour").value = feeder.hour;
      renderFeeder();
    }, 700);
  });

  // ── Boot ────────────────────────────────────────────────────────────────
  function redrawAll() {
    renderReplay();
    renderTransfer();
    renderFeeder();
  }
  let resizeT;
  window.addEventListener("resize", () => { clearTimeout(resizeT); resizeT = setTimeout(redrawAll, 120); });

  (async () => {
    refreshStatus();
    setInterval(refreshStatus, 15000);
    try {
      await loadScenarios();
      await runReplay();
      await loadAssets();
      await loadFeeder();
    } catch (e) {
      toast(`Could not reach the serving API: ${e.message}`);
    }
  })();
})();
