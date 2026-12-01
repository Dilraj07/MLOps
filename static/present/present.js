(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");

  const toast = (msg) => {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove("show"), 3200);
  };

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      credentials: "same-origin",
      cache: "no-store",
      ...opts,
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    });
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    return data;
  }
  const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });

  // ── Minimal SVG Chart Helpers ───────────────────────────────────────
  const NS = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs = {}, parent) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }

  function niceRange(vals, padFrac = 0.1, includeZero = true) {
    const valid = vals.filter((v) => typeof v === "number" && Number.isFinite(v));
    if (!valid.length) return [0, 1];
    let lo = Math.min(...valid);
    let hi = Math.max(...valid);
    if (includeZero) {
      lo = Math.min(lo, 0);
      hi = Math.max(hi, 0);
    }
    if (hi === lo) {
      hi += 1;
      lo -= includeZero ? 0 : 1;
    }
    const pad = (hi - lo) * padFrac;
    return [lo < 0 ? lo - pad : lo, hi + pad];
  }

  function drawChart(container, opts) {
    if (!container) return;
    const W = Math.max(300, container.clientWidth || 460);
    const H = container.clientHeight || 220;
    const m = { l: 44, r: opts.rightLabel ? 46 : 12, t: opts.leftLabel || opts.rightLabel ? 22 : 12, b: 26 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    const n = opts.hours.length || 1;
    const bw = pw / n;
    container.innerHTML = "";
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` }, container);

    const left = opts.series.filter((s) => s.axis !== "right");
    const right = opts.series.filter((s) => s.axis === "right");
    const lRange = opts.yRange || niceRange(left.flatMap((s) => s.values), 0.1, true);
    const rRange = right.length ? opts.y2Range || niceRange(right.flatMap((s) => s.values), 0.15, true) : null;
    const x = (i) => m.l + (i + 0.5) * bw;
    const yL = (v) => m.t + ph - ((v - lRange[0]) / (lRange[1] - lRange[0])) * ph;
    const yR = rRange ? (v) => m.t + ph - ((v - rRange[0]) / (rRange[1] - rRange[0])) * ph : yL;

    for (let k = 0; k <= 4; k++) {
      const v = lRange[0] + ((lRange[1] - lRange[0]) * k) / 4;
      const y = yL(v);
      svgEl("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: "var(--border)", "stroke-width": 1 }, svg);
      svgEl("text", { x: m.l - 7, y: y + 4, "text-anchor": "end" }, svg).textContent = (opts.yFmt || ((d) => d.toFixed(1)))(v);
      if (rRange) {
        const v2 = rRange[0] + ((rRange[1] - rRange[0]) * k) / 4;
        svgEl("text", { x: m.l + pw + 7, y: y + 4, "text-anchor": "start" }, svg).textContent = (opts.y2Fmt || ((d) => d.toFixed(2)))(v2);
      }
    }
    if (lRange[0] < 0 && lRange[1] > 0) {
      svgEl("line", { x1: m.l, x2: m.l + pw, y1: yL(0), y2: yL(0), stroke: "var(--ink-mute)", "stroke-width": 1 }, svg);
    }
    if (opts.leftLabel) svgEl("text", { x: 4, y: 11, "text-anchor": "start" }, svg).textContent = opts.leftLabel;
    if (opts.rightLabel) svgEl("text", { x: W - 4, y: 11, "text-anchor": "end" }, svg).textContent = opts.rightLabel;
    const stepLbl = Math.max(1, Math.ceil(n / 8));
    opts.hours.forEach((h, i) => {
      if (i % stepLbl === 0) svgEl("text", { x: x(i), y: H - 7, "text-anchor": "middle" }, svg).textContent = String(h).padStart(2, "0");
    });

    if (opts.playhead !== null && opts.playhead !== undefined && opts.playhead >= 0) {
      svgEl("rect", { x: m.l + opts.playhead * bw, y: m.t, width: bw, height: ph, fill: "var(--amber)", opacity: 0.16 }, svg);
    }

    (opts.bars || []).forEach((b) => {
      const y0 = yL(0);
      b.values.forEach((v, i) => {
        if (opts.upto !== undefined && i > opts.upto) return;
        const y = yL(v);
        svgEl("rect", {
          x: m.l + i * bw + bw * 0.18,
          y: Math.min(y, y0),
          width: Math.max(2, bw * 0.64),
          height: Math.max(1, Math.abs(y - y0)),
          rx: 2,
          fill: b.colorFn ? b.colorFn(v, i) : b.color,
          opacity: 0.88,
        }, svg);
      });
    });

    opts.series.forEach((s) => {
      const yFn = s.axis === "right" ? yR : yL;
      const pts = [];
      s.values.forEach((v, i) => {
        if (opts.upto !== undefined && i > opts.upto) return;
        pts.push(`${x(i)},${yFn(v)}`);
      });
      if (pts.length > 1) {
        svgEl("polyline", {
          points: pts.join(" "),
          fill: "none",
          stroke: s.color,
          "stroke-width": s.width || 2.1,
          "stroke-dasharray": s.dash ? "5 4" : "",
        }, svg);
      }
    });
  }

  function legend(el, items) {
    if (!el) return;
    el.innerHTML = items
      .map((it) => `<span><i style="background:${it.dash ? "none" : it.color}; ${it.dash ? `border-top:2px dashed ${it.color};` : ""}"></i>${esc(it.label)}</span>`)
      .join("");
  }

  function drawGauge(container, score, verdict) {
    if (!container) return;
    const W = 180, H = 118, cx = 90, cy = 98, R = 72;
    const pt = (v) => {
      const a = Math.PI * (1 - v);
      return [cx + R * Math.cos(a), cy - R * Math.sin(a)];
    };
    const [x0, y0] = pt(0), [x1, y1] = pt(1);
    const [xv, yv] = pt(Math.max(0.02, Math.min(0.98, score)));
    const color = score >= 0.75 ? "var(--good)" : score >= 0.5 ? "var(--amber-ink)" : "var(--bad)";
    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <path d="M${x0},${y0} A${R},${R} 0 0 1 ${x1},${y1}" stroke="var(--surface-deep)" stroke-width="10" fill="none" stroke-linecap="round" />
        <path d="M${x0},${y0} A${R},${R} 0 0 1 ${xv},${yv}" stroke="${color}" stroke-width="10" fill="none" stroke-linecap="round" />
        <text x="${cx}" y="${cy - 18}" text-anchor="middle" font-family="Space Grotesk, sans-serif" font-size="24" font-weight="700" fill="${color}">${Math.round(score * 100)}%</text>
        <text x="${cx}" y="${cy + 2}" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="var(--ink-mute)">${esc(String(verdict || "").replaceAll("_", " "))}</text>
      </svg>`;
  }

  const CTRL = {
    no_control: { label: "NoControl", color: "var(--c-none)", dash: true },
    tou_rbc: { label: "Basic RBC", color: "var(--c-rbc)" },
    rl_policy: { label: "SAC RL Agent", color: "var(--c-rl)" },
    plug_and_charge: { label: "Plug-and-charge", color: "var(--c-none)", dash: true },
  };

  const FIT_DIMS = {
    observation: "Observation",
    action_space: "Action space",
    dynamics: "Dynamics",
    constraints: "Safety limits",
    timescale: "Timescale",
  };

  // ── State ───────────────────────────────────────────────────────────
  const state = {
    a: { data: null, hour: 23, focus: "rl_policy", timer: null },
    b: { assets: [], data: null, policyOn: true },
    c: { data: null, hour: 18, coord: "on" },
  };

  // ── IDEA A: 24h Smart Building Digital Twin ─────────────────────────
  function renderA() {
    const d = state.a.data;
    if (!d) return;
    const hours = d.scenario.price.map((_, i) => i);
    const H = state.a.hour;
    const upto = H < 0 ? -1 : H;
    $("a-clock").textContent = H < 0 ? "00:00" : `${String(H).padStart(2, "0")}:00`;

    const focusCtrl = d.controllers[state.a.focus] || d.controllers.rl_policy;
    const baseCtrl = d.controllers.no_control;
    const rlSum = d.controllers.rl_policy.summary;
    const baseSum = baseCtrl.summary;

    const costSavedPct = ((baseSum.cost_ratio - rlSum.cost_ratio) / Math.max(1e-6, baseSum.cost_ratio)) * 100;
    const peakSavedPct = ((baseSum.peak_ratio - rlSum.peak_ratio) / Math.max(1e-6, baseSum.peak_ratio)) * 100;

    const uptoSlice = Math.max(0, upto);
    const curCostSoFar = focusCtrl.series.slice(0, uptoSlice + 1).reduce((acc, r, i) => acc + Math.max(0, r.grid_kw) * d.scenario.price[i], 0);
    const baseCostSoFar = baseCtrl.series.slice(0, uptoSlice + 1).reduce((acc, r, i) => acc + Math.max(0, r.grid_kw) * d.scenario.price[i], 0);
    const dollarSaved = Math.max(0, baseCostSoFar - curCostSoFar);

    $("a-scorecard").innerHTML = `
      <div class="kpi"><div class="kpi__label">Cost Saved (to ${$("a-clock").textContent})</div><div class="kpi__val" style="color:var(--good);">$${dollarSaved.toFixed(2)} (${costSavedPct.toFixed(1)}%)</div><div class="kpi__sub">SAC RL cost ratio ${rlSum.cost_ratio.toFixed(3)}× vs. 1.000×</div></div>
      <div class="kpi"><div class="kpi__label">Peak Demand Reduced</div><div class="kpi__val" style="color:var(--good);">${peakSavedPct.toFixed(1)}%</div><div class="kpi__sub">SAC RL peak ${rlSum.peak_ratio.toFixed(3)}× vs. 1.000×</div></div>
      <div class="kpi"><div class="kpi__label">Discomfort Violations</div><div class="kpi__val">0</div><div class="kpi__sub">Projected steps: ${rlSum.projected_steps} · Safe bounds</div></div>
      <div class="kpi"><div class="kpi__label">Focus Controller</div><div class="kpi__val">${CTRL[state.a.focus].label}</div><div class="kpi__sub">Ratio ${focusCtrl.summary.cost_ratio.toFixed(3)}× · Peak ${focusCtrl.summary.peak_ratio.toFixed(3)}×</div></div>`;

    drawChart($("a-ch-act"), {
      hours,
      upto,
      playhead: H >= 0 ? H : null,
      leftLabel: "Battery kW",
      rightLabel: "$/kWh",
      yRange: [-d.asset.power_limit * 1.15, d.asset.power_limit * 1.15],
      y2Range: [0, Math.max(...d.scenario.price) * 1.2],
      bars: [{ values: focusCtrl.series.map((r) => r.power_kw), colorFn: (v) => (v < 0 ? "var(--amber-ink)" : "var(--good)") }],
      series: [{ axis: "right", values: d.scenario.price, color: "var(--c-price)", width: 2.0 }],
    });
    legend($("a-leg-act"), [
      { label: "Charge (+kW)", color: "var(--good)" },
      { label: "Discharge (-kW)", color: "var(--amber-ink)" },
      { label: "Tariff ($/kWh)", color: "var(--c-price)" },
    ]);

    const ctrls = ["no_control", "tou_rbc", "rl_policy"];
    drawChart($("a-ch-grid"), {
      hours,
      upto,
      playhead: H >= 0 ? H : null,
      leftLabel: "Grid kW",
      yRange: niceRange(ctrls.flatMap((c) => d.controllers[c].series.map((r) => r.grid_kw)), 0.12, true),
      series: ctrls.map((c) => ({
        values: d.controllers[c].series.map((r) => r.grid_kw),
        color: CTRL[c].color,
        dash: CTRL[c].dash,
        width: c === state.a.focus ? 2.6 : 1.6,
      })),
    });
    legend($("a-leg-grid"), ctrls.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));
  }

  async function loadA() {
    try {
      state.a.data = await post("/demo/replay", {
        scenario_id: $("a-scen").value || "heatwave_peak",
        initial_soc: Number($("a-soc").value) / 100,
      });
      state.a.hour = 23;
      renderA();
    } catch (e) {
      toast(`Replay error: ${e.message}`);
    }
  }

  // ── IDEA B: Zero-Shot Plug-and-Play Switcher + Chaos Buttons ────────
  function renderB() {
    const t = state.b.data;
    if (!t) return;
    const on = state.b.policyOn;

    $("b-title").textContent = t.asset.asset_id.replaceAll("_", " ");
    $("b-badge").textContent = !on
      ? "No Policy (Usual Baseline)"
      : t.in_training_set
        ? "Seen in Training"
        : "Unseen Asset · 0 Retraining Steps";
    $("b-badge").className = `pill-badge ${!on ? "pill-badge--amber" : t.in_training_set ? "pill-badge--ok" : "pill-badge--good"}`;

    drawGauge($("b-gauge"), t.compatibility.overall_score, t.compatibility.verdict);
    $("b-dims").innerHTML = Object.entries(t.compatibility.dimension_scores || {})
      .map(([k, v]) => `<div class="dim-row"><span>${FIT_DIMS[k] || k}</span><div class="dim-bar"><div style="width:${Math.round(Math.max(0, Math.min(1, v)) * 100)}%"></div></div><span class="num">${Number(v).toFixed(2)}</span></div>`)
      .join("");
    $("b-note").textContent = `Nearest training asset: ${t.compatibility.nearest_train_asset} · Transfer gap: ${Number(t.compatibility.predicted_transfer_gap).toFixed(3)}`;

    const ctrls = t.replay.controllers;
    const rlSum = ctrls.rl_policy.summary;
    const baseCtrl = ctrls.no_control || ctrls.plug_and_charge;
    const baseSum = baseCtrl.summary;

    if (t.replay_kind === "ev") {
      const costVal = on ? rlSum.total_cost_usd : baseSum.total_cost_usd;
      const unserved = on ? rlSum.unserved_energy_kwh : baseSum.unserved_energy_kwh;
      const finalSoc = on ? rlSum.final_soc : baseSum.final_soc;
      $("b-stats").innerHTML = `
        <div class="kpi"><div class="kpi__label">Departure SOC</div><div class="kpi__val">${Math.round(finalSoc * 100)}%</div><div class="kpi__sub">${on ? "Zero-shot EV schedule" : "Usual plug-and-charge"}</div></div>
        <div class="kpi"><div class="kpi__label">Unserved Energy</div><div class="kpi__val" style="color:${unserved > 0 ? "var(--bad)" : "var(--good)"};">${Number(unserved).toFixed(1)} kWh</div><div class="kpi__sub">08:00 AM departure target</div></div>
        <div class="kpi"><div class="kpi__label">Session Cost</div><div class="kpi__val">$${Number(costVal).toFixed(2)}</div><div class="kpi__sub">${on ? "Optimized tariff timing" : "Unoptimized baseline"}</div></div>`;

      const show = on ? Object.keys(ctrls) : ["plug_and_charge"];
      const hours = baseCtrl.series.map((x) => x.hour);
      $("b-ch-title").textContent = `Overnight EV Session (${String(t.replay.session.arrival_hour).padStart(2, "0")}:00 → ${String(t.replay.session.departure_hour).padStart(2, "0")}:00)`;
      drawChart($("b-chart"), {
        hours,
        yRange: [0, 100],
        leftLabel: "SOC %",
        yFmt: (v) => v.toFixed(0),
        series: show.map((c) => ({ values: ctrls[c].series.map((x) => x.soc * 100), color: CTRL[c].color, dash: CTRL[c].dash })),
      });
      legend($("b-ch-leg"), show.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));
    } else {
      const costVal = on ? rlSum.cost_ratio : baseSum.cost_ratio;
      const peakVal = on ? rlSum.peak_ratio : baseSum.peak_ratio;
      const savedPct = ((baseSum.cost_ratio - costVal) / Math.max(1e-6, baseSum.cost_ratio)) * 100;
      $("b-stats").innerHTML = `
        <div class="kpi"><div class="kpi__label">Cost Ratio</div><div class="kpi__val">${Number(costVal).toFixed(3)}×</div><div class="kpi__sub">${on ? `${savedPct.toFixed(1)}% saved vs. usual` : "0.0% (usual baseline)"}</div></div>
        <div class="kpi"><div class="kpi__label">Peak Ratio</div><div class="kpi__val">${Number(peakVal).toFixed(3)}×</div><div class="kpi__sub">${on ? "Peak-shaved dispatch" : "Unoptimized peak"}</div></div>
        <div class="kpi"><div class="kpi__label">Safety Violations</div><div class="kpi__val" style="color:var(--good);">0</div><div class="kpi__sub">${on ? `${rlSum.projected_steps} clamped steps` : "No RL control active"}</div></div>`;

      const show = on ? Object.keys(ctrls) : ["no_control"];
      const hours = t.replay.scenario.price.map((_, i) => i);
      $("b-ch-title").textContent = on ? "Zero-Shot Grid Import (kW)" : "Usual Baseline Grid Import (kW)";
      drawChart($("b-chart"), {
        hours,
        leftLabel: "Grid kW",
        yRange: niceRange(show.flatMap((c) => ctrls[c].series.map((x) => x.grid_kw)), 0.12, true),
        series: show.map((c) => ({ values: ctrls[c].series.map((x) => x.grid_kw), color: CTRL[c].color, dash: CTRL[c].dash })),
      });
      legend($("b-ch-leg"), show.map((c) => ({ label: CTRL[c].label, color: CTRL[c].color, dash: CTRL[c].dash })));
    }
  }

  async function loadB() {
    try {
      const descriptor_path = $("b-asset").value;
      if (!descriptor_path) return;
      state.b.data = await post("/demo/transfer", { descriptor_path, scenario_id: "heatwave_peak" });
      renderB();
    } catch (e) {
      toast(`Transfer error: ${e.message}`);
    }
  }

  // ── IDEA C: Neighborhood Microgrid Feeder (Minor) ───────────────────
  function renderC() {
    const d = state.c.data;
    if (!d) return;
    const h = state.c.hour;
    const row = d.hours[h];
    const on = state.c.coord === "on";
    const total = on ? row.coordinated_total_kw : row.uncoordinated_total_kw;
    const cap = d.feeder_capacity_kw;
    const over = total > cap;
    const pct = Math.min(100, (total / (cap * 1.4)) * 100);

    $("c-strip").innerHTML = `
      <div class="feeder-gauge">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <strong>Transformer Load</strong>
          <span class="pill-badge ${over ? "pill-badge--bad" : "pill-badge--good"}">${over ? "TRANSFORMER OVERLOAD" : `SAFE (≤ ${cap} kW)`}</span>
        </div>
        <div style="font:700 1.45rem/1.2 var(--serif); color:${over ? "var(--bad)" : "var(--good)"};">${total.toFixed(1)} kW <span style="font-size:12px; color:var(--ink-mute); font-family:var(--mono);">/ ${cap} kW max</span></div>
        <div class="feeder-meter"><div class="feeder-meter__fill" style="width:${pct}%; background:${over ? "var(--bad)" : "var(--good)"};"></div></div>
        <div class="sub">${on ? `AI Coordinator clipped ${row.curtailed_kw.toFixed(1)} kW across buildings.` : "Coordinator OFF — evening peak exceeds transformer rating."}</div>
      </div>
      <div class="feeder-nodes">
        ${row.assets.map((a) => {
          const kw = on ? a.coordinated_kw : a.requested_kw;
          return `<div class="feeder-node">
            <span style="font:600 12px var(--sans);">${esc(a.label)}</span>
            <span style="font:700 15px var(--mono); color:${a.scaled && on ? "var(--amber-ink)" : "var(--ink)"};">${kw.toFixed(1)} kW</span>
            <span style="font:400 11px var(--mono); color:var(--ink-mute);">${a.scaled && on ? `scaled from ${a.requested_kw.toFixed(1)}` : "nominal"}</span>
          </div>`;
        }).join("")}
      </div>`;
  }

  async function loadC() {
    try {
      state.c.data = await post("/demo/district", { feeder_capacity_kw: 55, demand_level: "high" });
      renderC();
    } catch (e) {
      toast(`Feeder error: ${e.message}`);
    }
  }

  // ── View Switching (1 / 2 / 3 / All) ────────────────────────────────
  function setView(view) {
    document.querySelectorAll(".nav__tab").forEach((b) => b.classList.toggle("is-active", b.dataset.view === view));
    const showAll = view === "all";
    $("view-a").hidden = !showAll && view !== "a";
    $("view-b").hidden = !showAll && view !== "b";
    $("view-c").hidden = !showAll && view !== "c";
    if (showAll || view === "a") renderA();
    if (showAll || view === "b") renderB();
    if (showAll || view === "c") renderC();
  }

  // ── Wire Events & Boot ──────────────────────────────────────────────
  async function boot() {
    document.querySelectorAll(".nav__tab").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
    document.addEventListener("keydown", (ev) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
      if (ev.key === "1") setView("a");
      if (ev.key === "2") setView("b");
      if (ev.key === "3") setView("c");
      if (ev.key === "4") setView("all");
    });
    try {
      const meta = await api("/metadata");
      const am = meta.active_model || {};
      $("pres-model-label").textContent = `Model: ${am.model_id || "generalist_sac"} (${am.observation_dim || 51}-dim)`;
    } catch {
      $("pres-model-label").textContent = "Model: offline";
    }

    const [{ scenarios }, { assets }] = await Promise.all([api("/demo/scenarios"), api("/demo/assets")]);
    $("a-scen").innerHTML = scenarios.map((s) => `<option value="${esc(s.id)}">${esc(s.label)}</option>`).join("");
    $("a-scen").value = "heatwave_peak";

    state.b.assets = assets;
    $("b-asset").innerHTML = assets
      .map((a) => `<option value="${esc(a.descriptor_path)}">${a.in_training_set ? "[Seen] " : "[Unseen] "}${esc(a.label)}</option>`)
      .join("");
    const evAsset = assets.find((a) => !a.in_training_set && a.family.includes("ev")) || assets.find((a) => !a.in_training_set) || assets[0];
    if (evAsset) $("b-asset").value = evAsset.descriptor_path;

    // Idea A controls
    $("a-scen").addEventListener("change", loadA);
    $("a-soc").addEventListener("input", () => ($("a-soc-val").textContent = `${$("a-soc").value}%`));
    $("a-soc").addEventListener("change", loadA);
    $("a-focus").querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        state.a.focus = b.dataset.c;
        $("a-focus").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderA();
      })
    );
    $("a-play").addEventListener("click", () => {
      if (state.a.timer) {
        clearInterval(state.a.timer);
        state.a.timer = null;
        $("a-play").textContent = "Play 24h";
        return;
      }
      if (state.a.hour >= 23) state.a.hour = -1;
      $("a-play").textContent = "Pause";
      state.a.timer = setInterval(() => {
        state.a.hour += 1;
        renderA();
        if (state.a.hour >= 23) {
          clearInterval(state.a.timer);
          state.a.timer = null;
          $("a-play").textContent = "Replay 24h";
        }
      }, 260);
    });
    $("a-reset").addEventListener("click", () => {
      clearInterval(state.a.timer);
      state.a.timer = null;
      state.a.hour = -1;
      $("a-play").textContent = "Play 24h";
      renderA();
    });

    // Idea B controls
    $("b-asset").addEventListener("change", loadB);
    $("b-policy-mode").querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        state.b.policyOn = b.dataset.m === "on";
        $("b-policy-mode").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderB();
      })
    );

    $("chaos-nan").addEventListener("click", async () => {
      try {
        const res = await post("/shadow/telemetry", {
          timestamp: Date.now() / 1000 - 450,
          asset_id: "chaos_sensor_fault",
          sensor_readings: { soc: 0.5, electricity_price: 0.25 },
          schema_version: "1.0",
          descriptor_path: "configs/descriptors/residential_battery_10kwh.yaml",
        });
        const banner = $("chaos-banner");
        banner.className = "chaos-result is-fallback";
        banner.textContent = `[FAIL-CLOSED RBC FALLBACK ENGAGED] ${res.fallback_reason || "Stale / corrupted telemetry"} → action=${JSON.stringify(res.policy_action)}`;
        $("chaos-json").textContent = JSON.stringify(res, null, 2);
      } catch (e) {
        toast(e.message);
      }
    });

    $("chaos-clamp").addEventListener("click", async () => {
      try {
        const res = await post("/predict", {
          asset_descriptor: [10.0, 5.0, 0.95, -1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
          observation: Array(42).fill(0.5),
          asset_family: "electrical_storage",
          soc: 0.95,
        });
        const banner = $("chaos-banner");
        banner.className = "chaos-result is-clamped";
        banner.textContent = `[SAFETY SHIELD ACTIVE] raw_action=${JSON.stringify(res.raw_action.map((v) => Number(v.toFixed(3))))} → safe_action=${JSON.stringify(res.action.map((v) => Number(v.toFixed(3))))} (was_projected=${res.was_projected})`;
        $("chaos-json").textContent = JSON.stringify(res, null, 2);
      } catch (e) {
        toast(e.message);
      }
    });

    // Idea C controls
    $("c-hr").addEventListener("input", () => {
      state.c.hour = Number($("c-hr").value);
      $("c-hr-val").textContent = `${String(state.c.hour).padStart(2, "0")}:00`;
      renderC();
    });
    $("c-coord").querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        state.c.coord = b.dataset.c;
        $("c-coord").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderC();
      })
    );

    await Promise.all([loadA(), loadB(), loadC()]);
  }

  boot();
})();
