/*
 * Operations chapters: service strip, hero ledger, versions and governance.
 * Versions come from GET /demo/versions (measured eval files + registry). Governance text states
 * what is implemented today and what is still planned; it shows no numbers of its own.
 */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const fmt = (v, d = 3) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // ── Service strip ─────────────────────────────────────────────────────
  const SERVICES = [
    { name: "API", url: "/health", same: true },
    { name: "Prometheus", url: "http://127.0.0.1:9090/-/ready" },
    { name: "Grafana", url: "http://127.0.0.1:3000/api/health" },
    { name: "Streamlit", url: "http://127.0.0.1:8501" },
  ];
  async function probe(s) {
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 2500);
      const r = await fetch(s.url, { mode: s.same ? "same-origin" : "no-cors", signal: ctrl.signal, cache: "no-store" });
      clearTimeout(t);
      return s.same ? r.ok : true; // no-cors: an opaque response still proves the port answered
    } catch {
      return false;
    }
  }
  async function refreshServices() {
    const states = await Promise.all(SERVICES.map(probe));
    $("services").innerHTML = SERVICES.map((s, i) => {
      const href = s.same ? "/docs" : s.url.replace(/\/(-\/ready|api\/health)$/, "");
      return `<a class="svc ${states[i] ? "is-up" : ""}" href="${href}" target="_blank" rel="noopener" title="${states[i] ? "up" : "not reachable"}">` +
        `<span class="svc__dot"></span><span class="svc__name">${s.name}</span></a>`;
    }).join("");
  }

  // ── Versions ──────────────────────────────────────────────────────────
  const GATE = { cost_total: 1.05, daily_peak_average: 1.05 };
  function gateRows(k) {
    const disc = (k.discomfort_cold || 0) + (k.discomfort_hot || 0);
    return [
      ["Cost vs no control", `≤ ${GATE.cost_total}`, fmt(k.cost_total), k.cost_total <= GATE.cost_total],
      ["Daily peak vs no control", `≤ ${GATE.daily_peak_average}`, fmt(k.daily_peak_average), k.daily_peak_average <= GATE.daily_peak_average],
      ["Comfort violations", "= 0 °C·h", fmt(disc, 2), disc <= 0],
      ["Unserved EV energy", "= 0 kWh", fmt(k.unserved_energy, 2), (k.unserved_energy || 0) <= 0],
    ];
  }

  function renderVersions(data) {
    const list = data.versions || [];
    if (!list.length) {
      $("lineage").innerHTML = `<li class="empty">No evaluated versions found in models/.</li>`;
      return;
    }
    $("lineage").innerHTML = list.map((v) => {
      const k = v.kpis;
      const pa = v.per_asset || {};
      const assets = Object.entries(pa).map(([f, r]) => `${f.replace(/_/g, " ")} <b>${fmt(r.cost_ratio)}</b>`).join(" · ");
      const pill = v.is_production ? `<span class="pill pill--Production">Production</span>` :
        `<span class="pill ${v.gate_decision === "PASS" ? "" : "pill--Archived"}">${v.gate_decision === "PASS" ? "Passed gate" : "Failed gate"}</span>`;
      return `<li class="ver ${v.is_production ? "is-prod" : ""}">
        <div class="ver__no">${esc(v.tag)}<br><small class="hash">seed ${v.seed}</small></div>
        <div>
          <div class="ver__head">${pill} <span class="mono">${esc(v.model_id)}</span></div>
          <p class="ver__reason">${(v.steps || 0).toLocaleString()} steps · buffer ${(v.sac.buffer_size || 0).toLocaleString()} · batch ${v.sac.batch_size}${v.weights_present ? "" : " · weights not on this machine"}</p>
          <div class="ver__metrics">cost <b>${fmt(k.cost_total)}</b> · peak <b>${fmt(k.daily_peak_average)}</b> · comfort <b>${fmt((k.discomfort_cold || 0) + (k.discomfort_hot || 0), 2)}</b> °C·h · unserved <b>${fmt(k.unserved_energy, 1)}</b> kWh</div>
          <div class="ver__metrics">${assets}</div>
          ${v.violations && v.violations.length ? `<p class="note">${v.violations.map(esc).join("; ")}</p>` : ""}
          ${!v.is_production && v.gate_decision === "PASS" && v.weights_present
            ? `<button class="btn btn--ghost btn--sm make-prod" type="button" data-model="${esc(v.model_id)}">Make Production</button>` : ""}
        </div>
      </li>`;
    }).join("");

    // Cost by seed, grouped by tag (ink bars, gate line at 1.05)
    drawCostChart($("cost-chart"), list);

    const prod = list.find((v) => v.is_production);
    const reg = data.registry || {};
    if (prod) {
      $("gate-panel").innerHTML = `<p class="gates__title h3">Gate checks · ${esc(prod.model_id)}</p>` +
        gateRows(prod.kpis).map(([name, rule, val, ok]) =>
          `<div class="gate"><span class="mono">${ok ? "PASS" : "FAIL"}</span><div>${name} <small>${rule} · measured ${val}</small></div></div>`).join("") +
        `<p class="note">Registry: ${reg.history_entries} promotion records, ${reg.staged_candidates} staged drift candidates. Older records carry scores from the broken evaluator and are not evidence.</p>`;
    }
  }

  function drawCostChart(box, list) {
    const NS = "http://www.w3.org/2000/svg";
    const W = Math.max(300, box.clientWidth), H = box.clientHeight || 240;
    const m = { l: 40, r: 10, t: 16, b: 40 };
    const items = [...list].sort((a, b) => (a.tag === b.tag ? a.seed - b.seed : a.tag.localeCompare(b.tag)));
    const max = Math.max(1.1, ...items.map((v) => v.kpis.cost_total || 0));
    const pw = W - m.l - m.r, ph = H - m.t - m.b, bw = pw / items.length;
    const y = (v) => m.t + ph - (v / max) * ph;
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const add = (tag, attrs, text) => {
      const e = document.createElementNS(NS, tag);
      Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
      if (text !== undefined) e.textContent = text;
      svg.appendChild(e);
    };
    [0, 0.5, 1].forEach((v) => {
      add("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: "var(--rule-soft)" });
      add("text", { x: m.l - 6, y: y(v) + 3, "text-anchor": "end" }, v.toFixed(1));
    });
    items.forEach((v, i) => {
      const val = v.kpis.cost_total || 0;
      const x = m.l + i * bw + bw * 0.2;
      add("rect", {
        x, y: y(val), width: bw * 0.6, height: Math.max(1, m.t + ph - y(val)),
        fill: v.is_production ? "var(--ink)" : v.tag === "v3" ? "var(--ink-soft)" : "none",
        stroke: "var(--ink)", "stroke-width": 1,
      });
      add("text", { x: x + bw * 0.3, y: H - 24, "text-anchor": "middle" }, `s${v.seed}`);
      if (i === 0 || items[i - 1].tag !== v.tag) add("text", { x, y: H - 8, "text-anchor": "start" }, v.tag);
    });
    add("line", { x1: m.l, x2: W - m.r, y1: y(1.05), y2: y(1.05), stroke: "var(--ink)", "stroke-dasharray": "4 4" });
    add("text", { x: W - m.r, y: y(1.05) - 5, "text-anchor": "end" }, "gate 1.05");
    box.replaceChildren(svg);
  }

  // ── Governance (draft: implemented vs planned) ───────────────────────
  const POLICIES = [
    ["GOV-01", "Human approval before Production", "Retrained candidates are only staged. A person promotes through POST /registry/approve, which re-runs the gate.", true],
    ["GOV-02", "Measured safety gate", "Cost and peak ≤ 1.05 of no control, zero comfort violations, zero unserved EV energy, scored by a fixed evaluator against an uncontrolled reference.", true],
    ["GOV-03", "Runtime safety layer", "Actions are clamped to [-1, 1] and to the battery's charge limits; NaN or stale (>300 s) telemetry switches to a fail-closed fallback.", true],
    ["GOV-04", "No live hardware control", "The system runs on simulators only. Controlling real electrical equipment needs a separate engineering safety case.", true],
    ["GOV-05", "Honest reporting", "Results are reported over 5 seeds as mean ± std, never only the best seed.", true],
    ["GOV-06", "Drift response is a decision", "Drift-triggered retrains are staged, never promoted. A recommendation step (retrain, fix sensors, block asset) is planned.", false],
    ["GOV-07", "Tamper-evident audit trail", "Hash-chained log of promotions, rollbacks, gate decisions and drift alarms, with a verify step.", false],
    ["GOV-08", "Fair service across buildings", "Comfort and EV service checked per building and asset type, so no group of occupants carries the savings.", false],
  ];
  function renderGovernance() {
    $("gov-out").innerHTML = `
      <div class="risk">
        <div><p class="risk__level">High <em>if deployed</em></p><p class="risk__label">Risk tier</p></div>
        <p>The controller decides when batteries, EV chargers and heating draw power from a shared grid. A wrong decision could leave a car uncharged, a home without hot water, or overload a feeder. This repository runs on simulators only; the controls below are set for the tier it would have in real use.</p>
      </div>
      <h3 class="h3">Policies</h3>
      <table class="data policy-table">
        <thead><tr><th>ID</th><th>Policy</th><th>How it works</th><th>Status</th></tr></thead>
        <tbody>${POLICIES.map(([id, name, how, live]) =>
          `<tr><td class="mono">${id}</td><td>${name}</td><td>${how}</td><td><span class="status-tag ${live ? "is-live" : ""}">${live ? "In place" : "Planned"}</span></td></tr>`).join("")}</tbody>
      </table>
      <h3 class="h3" style="margin-top:48px">Deliberately not automated</h3>
      <ul class="policies">
        <li><b>Promotion</b><span>A person approves; the gate can still refuse.</span></li>
        <li><b>Retraining on drift</b><span>An alarm stages a candidate; it never replaces Production on its own.</span></li>
        <li><b>Hardware actuation</b><span>Out of scope for this repository.</span></li>
      </ul>
      <p class="note">Draft. Roles (RACI) and official sources for each policy will be added with the governance backend.</p>`;
  }

  // ── Switch / roll back Production, with before/after proof ──────────
  function proofRows(b, a) {
    const row = (k, f) => `<tr><td>${k}</td><td class="mono">${f(b)}</td><td class="mono">${f(a)}</td></tr>`;
    const short = (h) => (h ? `${h.slice(0, 12)}…` : "–");
    return row("Model in memory", (x) => esc(x.model_id)) +
      row("Weights file SHA-256", (x) => short(x.sha256)) +
      row("Loaded at", (x) => esc(x.loaded_at_iso || "–")) +
      row("Actions on 8 fixed probe inputs", (x) => (x.probe_actions || []).map((v) => v.toFixed(2)).join(" ")) +
      row("Heatwave replay: cost / peak vs no control", (x) => x.heatwave_replay ? `${fmt(x.heatwave_replay.cost_ratio)} / ${fmt(x.heatwave_replay.peak_ratio)}` : "–");
  }
  async function switchProduction(url, payload) {
    const by = $("switch-by").value.trim();
    if (!by) { $("switch-proof").innerHTML = `<p class="empty">Enter who is approving the change.</p>`; $("switch-by").focus(); return; }
    $("switch-proof").innerHTML = `<p class="empty">Switching and re-loading the model…</p>`;
    try {
      const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...payload, approved_by: by, reason: $("switch-reason").value.trim() }) });
      const body = await r.json();
      if (!r.ok) throw new Error(body.detail || r.statusText);
      $("switch-proof").innerHTML = `
        <div class="switch-proof">
          <p class="h3">${esc(body.action)} · ${esc(body.from)} → ${esc(body.to)} · by ${esc(body.approved_by)}</p>
          <table class="data"><thead><tr><th>Evidence (read from the running API)</th><th>Before</th><th>After</th></tr></thead>
          <tbody>${proofRows(body.before, body.after)}</tbody></table>
          <p class="note">Values come from <a href="/serving/fingerprint" target="_blank" rel="noopener">/serving/fingerprint</a>, computed from the model in memory. A different hash, different probe actions and a different replay show the switch is real.</p>
        </div>`;
      await loadOps();
    } catch (e) {
      $("switch-proof").innerHTML = `<p class="empty">Refused: ${esc(e.message)}</p>`;
      await loadOps();
    }
  }
  document.addEventListener("click", (ev) => {
    const b = ev.target.closest(".make-prod");
    if (b) switchProduction("/registry/activate", { model_id: b.dataset.model });
  });
  $("rollback-btn").addEventListener("click", () => switchProduction("/registry/rollback-previous", {}));

  // ── Pipeline ──────────────────────────────────────────────────────────
  async function loadPipeline() {
    try {
      const r = await fetch("/demo/pipeline", { cache: "no-store" });
      const { phases } = await r.json();
      let n = 0;
      $("phases").innerHTML = phases.map((ph) => `
        <section class="phase">
          <header class="phase__head"><span class="phase__tag">${esc(ph.phase)}</span><h3>${esc(ph.title)}</h3></header>
          <ol class="phase__steps">${ph.steps.map((s) => {
            n += 1;
            const links = (s.links || []).map((l) => `<a class="proof__link" href="${esc(l.url)}" ${l.url.startsWith("#") ? "" : 'target="_blank" rel="noopener"'}>${esc(l.label)} ↗</a>`).join("");
            const missing = (s.missing_links || []).map((l) => `<span class="proof__missing" title="Set the URL in an environment variable">${esc(l)}: URL not set</span>`).join("");
            const files = (s.files || []).map((f) => f.url
              ? `<li><a class="mono" href="${esc(f.url)}" target="_blank" rel="noopener">${esc(f.path)}</a>${f.exists ? "" : " <em>(missing)</em>"}</li>`
              : `<li class="mono">${esc(f.path)}</li>`).join("");
            return `<li class="step"><div>
              <span class="step__no">${String(n).padStart(2, "0")}</span>
              <span class="step__body">
                <span class="step__name">${esc(s.name)}</span>
                <span class="step__tool">${esc(s.tool)}</span>
                <span class="step__what">${esc(s.what)}</span>
                <span class="flag ${s.live ? "flag--on" : ""} step__metric">${esc(s.metric)}</span>
                <details class="proof"><summary>Proof and code</summary>
                  <div class="proof__links">${links}${missing}</div>
                  <ul class="proof__files">${files}</ul>
                </details>
              </span></div></li>`;
          }).join("")}</ol>
        </section>`).join("");
    } catch (e) {
      $("phases").innerHTML = `<p class="empty">Could not load the pipeline: ${esc(e.message)}</p>`;
    }
  }

  // ── Boot ──────────────────────────────────────────────────────────────
  async function loadOps() {
    try {
      const r = await fetch("/demo/versions", { cache: "no-store" });
      const data = await r.json();
      renderVersions(data);
      const prod = data.production;
      if (prod) {
        $("led-prod").innerHTML = `${esc(prod.model_id)}<small>approved by ${esc((prod.metadata || {}).approved_by || "–")}</small>`;
        $("led-gate").innerHTML = `${esc(prod.gate_decision || "–")}<small>cost ${fmt((prod.kpis || {}).cost_total)} · peak ${fmt((prod.kpis || {}).daily_peak_average)}</small>`;
      }
    } catch (e) {
      $("lineage").innerHTML = `<li class="empty">Could not load versions: ${esc(e.message)}</li>`;
    }
  }

  $("signin-open").addEventListener("click", () => $("signin").showModal());

  renderGovernance();
  loadPipeline();
  loadOps();
  refreshServices();
  setInterval(refreshServices, 20000);
  let rt;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(loadOps, 200); });
})();
