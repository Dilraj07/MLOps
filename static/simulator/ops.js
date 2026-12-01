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
  const REPO_URL = "https://github.com/Dilraj07/MLPOS";
  const localServiceUrl = (port, path) => {
    const url = new URL(window.location.href);
    url.port = String(port);
    url.pathname = path;
    url.search = "";
    url.hash = "";
    return url.href;
  };
  const GRAFANA_URL = new URL(
    "/d/energy-rl-controller/energy-rl-controller-e28094-operational-monitoring?orgId=1&refresh=5s",
    localServiceUrl(3000, "/")
  ).href;
  const PROMETHEUS_URL = localServiceUrl(9090, "/");
  const WANDB_URL = "https://wandb.ai/dilraj07-r-v-c-e/energy-rl-controller";
  const PREFECT_URL = "https://app.prefect.cloud/account/191cbba9-4f7f-4b05-95a2-fd149a43a05c/workspace/93f9ef56-11f4-4df1-8373-1090c239d414";
  const SERVICES = [
    { name: "API", url: "/health", href: "/docs", same: true },
    { name: "Prometheus", url: localServiceUrl(9090, "/-/ready"), href: PROMETHEUS_URL },
    { name: "Grafana", url: localServiceUrl(3000, "/api/health"), href: GRAFANA_URL },
  ];
  async function probe(s) {
    if (!s.same && !["localhost", "127.0.0.1"].includes(window.location.hostname)) {
      return false;
    }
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
    SERVICES.forEach((s, i) => serviceStates.set(s.name, states[i]));
    const prevOpen = $("services").querySelector(".svc-menu")?.open;
    const upCount = states.filter(Boolean).length;
    const apiUp = states[0];
    const summaryLabel = apiUp
      ? (upCount === SERVICES.length ? `Stack ${upCount}/${SERVICES.length}` : "API ready")
      : "API offline";
    const items = SERVICES.map((s, i) => {
      const state = states[i] ? "Ready" : "Offline";
      return `<a class="svc ${states[i] ? "is-up" : ""}" href="${s.href}" target="_blank" rel="noopener noreferrer" title="${s.name}: ${state}. Open dashboard">` +
        `<span class="svc__dot"></span><span class="svc__name">${s.name}</span><span class="svc__state">${state}</span></a>`;
    }).join("");
    $("services").innerHTML = `<details class="svc-menu"${prevOpen ? " open" : ""}>` +
      `<summary class="${apiUp ? "is-up" : ""}" title="Service status (${upCount}/${SERVICES.length} online)">` +
      `<span class="svc__dot"></span><span>${summaryLabel}</span></summary>` +
      `<div class="svc-menu__panel">${items}</div></details>`;
    SERVICES.forEach((s, i) => {
      const node = $(`flow-${s.name.toLowerCase() === "api" ? "api" : s.name.toLowerCase()}`);
      if (!node) return;
      node.classList.toggle("is-ready", states[i]);
      node.classList.toggle("is-pending", !states[i]);
      node.querySelector(".flow-node__status").textContent = states[i] ? "Online" : "Offline";
    });
  }
  document.addEventListener("click", (ev) => {
    const menu = $("services")?.querySelector(".svc-menu[open]");
    if (menu && !menu.contains(ev.target)) menu.open = false;
  });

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
        `<p class="note">Registry: ${reg.history_entries} model decisions and ${reg.staged_candidates} candidates awaiting review. Older results used a different scoring method and should not be compared with these results.</p>`;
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
    ["GOV-01", "A person approves production models", "A model must pass its checks. An authorized person approves it before production use.", true],
    ["GOV-02", "Fixed safety limits", "Cost and peak demand must stay within 5% of doing nothing; comfort and EV charging problems must be zero.", true],
    ["GOV-03", "Limit unsafe actions", "Actions stay within battery limits. Invalid or old sensor readings use a safe fallback.", true],
    ["GOV-04", "Simulation only", "This project does not control real electrical equipment.", true],
    ["GOV-05", "Report all five runs", "Results show the average and spread across five training seeds, not just the best run.", true],
    ["GOV-06", "Respond to changed data", "A data warning will not automatically replace the production model. A recommendation step is planned.", false],
    ["GOV-07", "Protected change history", "A tamper-evident record of approvals, rollbacks and warnings is planned.", false],
    ["GOV-08", "Check every asset", "Comfort and EV charging are checked for each building and asset type.", false],
  ];
  function renderGovernance() {
    $("gov-out").innerHTML = `
      <div class="risk">
        <div><p class="risk__level">High <em>if deployed</em></p><p class="risk__label">Risk tier</p></div>
        <p>The controller decides when batteries, EV chargers and heating use power. A poor decision could leave a car undercharged or a building uncomfortable. This dashboard uses simulators only; it never controls real equipment.</p>
      </div>
      <h3 class="h3">Policies</h3>
      <table class="data policy-table">
        <thead><tr><th>ID</th><th>Policy</th><th>How it works</th><th>Status</th></tr></thead>
        <tbody>${POLICIES.map(([id, name, how, live]) =>
      `<tr><td class="mono">${id}</td><td>${name}</td><td>${how}</td><td><span class="status-tag ${live ? "is-live" : ""}">${live ? "In place" : "Planned"}</span></td></tr>`).join("")}</tbody>
      </table>
      <h3 class="h3" style="margin-top:48px">Deliberately not automated</h3>
      <ul class="policies">
        <li><b>Model approval</b><span>A person reviews the checks before a model is used.</span></li>
        <li><b>Data warnings</b><span>A warning does not replace the model or start a release by itself.</span></li>
        <li><b>Real equipment</b><span>Not controlled by this project.</span></li>
      </ul>
      <p class="note">${authState.github_configured
        ? `GitHub OAuth RBAC is ${authState.auth_required ? "enforced" : "enabled (optional mode)"}. A tamper-evident hash-chained history is still planned.`
        : "Some rules are in place; others are planned. GitHub OAuth sign-in and a protected change history are not enabled on this instance."}</p>`;
  }

  const authState = {
    user: null,
    github_configured: false,
    auth_required: false,
    approvers_configured: false,
  };

  function renderAuthUI() {
    const box = $("user-box");
    const byInput = $("switch-by");
    const rollbackBtn = $("rollback-btn");
    const ghBtn = $("github-signin-btn");
    const note = $("signin-note");
    const u = authState.user;

    if (ghBtn) {
      if (authState.github_configured) {
        ghBtn.setAttribute("href", "/auth/github/login?next=/sim");
        ghBtn.classList.remove("is-disabled");
        ghBtn.removeAttribute("aria-disabled");
      } else {
        ghBtn.removeAttribute("href");
        ghBtn.classList.add("is-disabled");
        ghBtn.setAttribute("aria-disabled", "true");
        if (note) note.textContent = "GitHub OAuth is not configured on this server (set GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET).";
      }
    }

    if (u) {
      box.innerHTML = `<span class="who"><strong>${esc(u.handle)}</strong><small>${esc(u.role)}</small></span><button type="button" id="signout-btn">Sign out</button>`;
      $("signout-btn").addEventListener("click", async () => {
        await fetch("/auth/logout", { method: "POST", credentials: "same-origin" });
        authState.user = null;
        renderAuthUI();
        await loadOps();
      });
      if (byInput) {
        byInput.value = u.handle;
        byInput.readOnly = true;
      }
    } else {
      box.innerHTML = `<button type="button" id="signin-open">Sign in</button>`;
      $("signin-open").addEventListener("click", () => $("signin").showModal());
      if (byInput) {
        byInput.readOnly = authState.auth_required;
        if (authState.auth_required) byInput.value = "";
        byInput.placeholder = authState.auth_required ? "Sign in via GitHub first" : "your name (or sign in)";
      }
    }

    const canApprove = !authState.auth_required || (u && u.role === "approver");
    if (rollbackBtn) rollbackBtn.disabled = !canApprove;
    document.querySelectorAll(".make-prod").forEach((b) => { b.disabled = !canApprove; });
  }

  async function loadAuth() {
    const params = new URLSearchParams(window.location.search);
    const err = params.get("auth_error");
    if (err) {
      const errEl = $("signin-error");
      if (errEl) errEl.textContent = err;
      $("signin").showModal();
      params.delete("auth_error");
      const clean = params.toString();
      window.history.replaceState({}, "", `${window.location.pathname}${clean ? `?${clean}` : ""}${window.location.hash}`);
    }
    try {
      const cfgResp = await fetch("/auth/config", { cache: "no-store" });
      if (cfgResp.ok) Object.assign(authState, await cfgResp.json());
    } catch { }
    try {
      const meResp = await fetch("/auth/me", { cache: "no-store", credentials: "same-origin" });
      authState.user = meResp.ok ? await meResp.json() : null;
    } catch {
      authState.user = null;
    }
    renderAuthUI();
    renderGovernance();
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
    if (authState.auth_required && (!authState.user || authState.user.role !== "approver")) {
      const roleMsg = authState.user
        ? `Signed in as ${authState.user.handle} (${authState.user.role}); approver role required.`
        : "Sign in with an authorized GitHub approver account first.";
      $("switch-proof").innerHTML = `<p class="empty">${esc(roleMsg)}</p>`;
      if (!authState.user) $("signin").showModal();
      return;
    }
    const by = authState.user ? authState.user.handle : $("switch-by").value.trim();
    if (!by) { $("switch-proof").innerHTML = `<p class="empty">Enter who is approving the change.</p>`; $("switch-by").focus(); return; }
    $("switch-proof").innerHTML = `<p class="empty">Switching and re-loading the model…</p>`;
    try {
      const r = await fetch(url, {
        method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...payload, approved_by: by, reason: $("switch-reason").value.trim() })
      });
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

  // ── Visual pipeline ───────────────────────────────────────────────────
  const FLOW_NODES = [
    { id: "data", x: 16, y: 32, title: "Energy data", tools: "DVC · CityLearn", logos: ["dvc"], href: "https://studio.iterative.ai/", source: "Ingest datasets", ready: "Data found", pending: "No data found" },
    { id: "eda", x: 156, y: 32, title: "Explore & check", tools: "Pandas · SciPy", logos: ["pandas"], href: `${REPO_URL}/blob/main/src/rle/eda.py`, source: "Explore data", ready: "Report ready", pending: "Run EDA" },
    { id: "features", x: 296, y: 32, title: "Prepare features", tools: "scikit-learn", logos: ["scikitlearn"], href: `${REPO_URL}/blob/main/src/rle/build_features.py`, source: "Features and forecast", ready: "Forecast ready", pending: "No forecast" },
    { id: "train", x: 436, y: 32, title: "Train policy", tools: "Stable-Baselines3 · SAC", logos: ["pytorch"], href: `${REPO_URL}/blob/main/src/training/train_generalist_runner.py`, source: "Train generalist", ready: "Runs evaluated", pending: "No results" },
    { id: "gate", x: 576, y: 32, title: "Test safety", tools: "Cost · peak · comfort · EV", glyph: "✓", href: "#versions", sameTab: true, source: "Evaluate and gate", ready: "Results ready", pending: "No evaluation" },
    { id: "approval", x: 716, y: 32, title: "Human review", tools: "Approval required", glyph: "◎", href: "#governance", sameTab: true, manual: true },
    { id: "registry", x: 856, y: 32, title: "Model registry", tools: "Weights & Biases", logos: ["weightsandbiases"], href: WANDB_URL, source: "Register", ready: "Production listed", pending: "Awaiting approval" },
    { id: "release", x: 996, y: 32, title: "Build & release", tools: "GitHub Actions · Docker", logos: ["githubactions", "docker"], href: `${REPO_URL}/actions`, ready: "Release configured", pending: "Release configured", fixed: true },
    { id: "api", x: 1136, y: 32, title: "Serve model", tools: "FastAPI · safety filter", logos: ["fastapi"], href: "/docs", sameTab: true, source: "Serve", ready: "API responding", pending: "API offline", service: "API" },
    { id: "runs", x: 436, y: 252, title: "Track training", tools: "Weights & Biases", logos: ["weightsandbiases"], href: WANDB_URL, source: "Train generalist", ready: "Runs logged", pending: "No runs yet" },
    { id: "prometheus", x: 996, y: 278, title: "Collect metrics", tools: "Prometheus", logos: ["prometheus"], href: PROMETHEUS_URL, service: "Prometheus" },
    { id: "grafana", x: 1136, y: 278, title: "View health", tools: "Grafana", logos: ["grafana"], href: GRAFANA_URL, service: "Grafana" },
    { id: "prefect", x: 576, y: 446, title: "Schedule checks", tools: "Prefect flows", logos: ["prefect"], href: PREFECT_URL, fixed: true, ready: "Flow defined", pending: "Flow defined" },
    { id: "drift", x: 716, y: 446, title: "Check for drift", tools: "KS · PSI · Drift Lab", glyph: "↗", href: "#drift", sameTab: true, source: "Detect drift", ready: "Drift check run", pending: "No run yet" },
    { id: "candidate", x: 856, y: 446, title: "Candidate retrain", tools: "Not an automatic release", logos: ["fastapi"], href: "/docs", sameTab: true, fixed: true, ready: "Human gate required", pending: "Human gate required" },
  ];

  const FLOW_EDGES = [
    { d: "M136 97 H152" }, { d: "M276 97 H292" }, { d: "M416 97 H432" },
    { d: "M556 97 H572", label: "MODEL WEIGHTS", lx: 548, ly: 190 },
    { d: "M696 97 H712" }, { d: "M836 97 H852" }, { d: "M976 97 H992" }, { d: "M1116 97 H1132" },
    { d: "M496 162 V238", secondary: true },
    { d: "M568 286 C690 232 786 172 916 162", secondary: true, label: "RUNS + ARTIFACTS", lx: 678, ly: 219 },
    { d: "M1196 162 C1196 214 1056 214 1056 264", secondary: true },
    { d: "M1116 338 H1132" },
    { d: "M696 507 H712", feedback: true },
    { d: "M836 507 H852", feedback: true },
    { d: "M916 576 V588 H12 V198 H636 V162", feedback: true, label: "CANDIDATE → SAFETY REVIEW", lx: 256, ly: 190 },
    { d: "M1196 162 V622 H636 V576", feedback: true, label: "API METRICS → SCHEDULED CHECKS", lx: 914, ly: 612 },
  ];

  const flowSteps = (phases) => Object.fromEntries((phases || []).flatMap((phase) =>
    (phase.steps || []).map((step) => [step.name, step])));

  function flowNodeState(node, steps) {
    if (node.service) {
      const online = serviceStates.get(node.service);
      return online === undefined ? { label: "Checking", ready: false } :
        { label: online ? "Online" : "Offline", ready: online };
    }
    if (node.manual) return { label: "Person approves", ready: false };
    if (node.fixed) return { label: node.ready, ready: true };
    const step = steps[node.source];
    if (!step) return { label: node.pending || "Not set up", ready: false };
    return { label: step.live ? node.ready : node.pending, ready: Boolean(step.live) };
  }

  function renderFlowNode(node, steps) {
    const state = flowNodeState(node, steps);
    const logos = (node.logos || []).map((slug) =>
      `<img class="flow-node__logo" src="https://cdn.simpleicons.org/${slug}" alt="" aria-hidden="true">`).join("");
    const glyph = node.glyph ? `<span class="flow-node__glyph" aria-hidden="true">${node.glyph}</span>` : "";
    const target = node.sameTab ? "" : ` target="_blank" rel="noopener noreferrer"`;
    const href = esc(node.href);
    return `<a class="flow-node ${state.ready ? "is-ready" : "is-pending"}" id="flow-${node.id}" href="${href}"${target} style="--node-x:${node.x}px;--node-y:${node.y}px;--node-index:${FLOW_NODES.indexOf(node)}" aria-label="${esc(`${node.title}. ${node.tools}. ${state.label}. Open ${node.title}.`)}">
      <span class="flow-node__brand">${glyph}${logos}</span>
      <span class="flow-node__title">${esc(node.title)}</span>
      <span class="flow-node__tools">${esc(node.tools)}</span>
      <span class="flow-node__status">${esc(state.label)}</span>
    </a>`;
  }

  function renderFlowMap(phases) {
    const map = $("pipeline-map");
    const steps = flowSteps(phases);
    const paths = FLOW_EDGES.map((edge) =>
      `<path class="flow-edge${edge.feedback ? " flow-edge--feedback" : edge.secondary ? " flow-edge--secondary" : ""}" d="${edge.d}" marker-end="url(#flow-arrow)"></path>` +
      (edge.label ? `<text class="flow-edge__label" x="${edge.lx}" y="${edge.ly}">${edge.label}</text>` : "")).join("");
    map.innerHTML = `<svg class="flow-connectors" viewBox="0 0 1280 660" role="img" aria-label="Arrows show data and model flow, with monitoring feeding back to safety review." preserveAspectRatio="xMinYMin meet">
        <defs><marker id="flow-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z"></path></marker></defs>
        ${paths}
      </svg>${FLOW_NODES.map((node) => renderFlowNode(node, steps)).join("")}`;
  }

  const serviceStates = new Map();
  async function loadPipeline() {
    try {
      const r = await fetch("/demo/pipeline", { cache: "no-store" });
      if (!r.ok) throw new Error(`Pipeline request failed (${r.status})`);
      const data = await r.json();
      renderFlowMap(data.phases);
    } catch (e) {
      $("pipeline-map").innerHTML = `<p class="empty">Could not load the pipeline: ${esc(e.message)}</p>`;
    }
  }

  // ── Legacy card renderer ──────────────────────────────────────────────
  const PIPELINE_GROUPS = {
    "Phase 1": {
      label: "01 · PREPARE",
      title: "Get the data ready",
      intro: "Check and describe the energy data before it is used.",
    },
    "Phase 2": {
      label: "02 · TRAIN",
      title: "Train and release",
      intro: "Train a model, check its safety, then make it available.",
    },
    "Phase 3": {
      label: "03 · RUN",
      title: "Monitor and improve",
      intro: "Watch the service and decide what needs attention.",
    },
  };
  const PIPELINE_STEPS = {
    "Ingest datasets": {
      title: "Collect energy data",
      summary: "DVC tracks data versions; CityLearn provides standard building-energy scenarios.",
      description: "These building, weather, price and EV datasets give the project consistent examples to work with.",
      input: "CityLearn building and EV datasets",
      output: "Versioned source files in data/raw",
      links: [
        { label: "Open DVC Studio", href: "https://studio.iterative.ai/" },
        { label: "CityLearn docs", href: "https://www.citylearn.net/" },
      ],
    },
    "Validate data": {
      title: "Check the data",
      summary: "Look for missing values, unexpected columns and invalid ranges.",
      description: "The validator checks each CSV before it is used for analysis or training.",
      input: "Source CSV files",
      output: "A report showing which files passed",
      links: [{ label: "Open validator code", href: `${REPO_URL}/blob/main/src/data/validator.py` }],
    },
    "Explore data": {
      title: "Explore the data",
      summary: "EDA means exploratory data analysis: summarize energy use and make charts.",
      description: "This step looks at load, solar, data quality and EV charging patterns before model training.",
      input: "Checked building and EV data",
      output: "Quality summaries and plots in reports/eda",
      links: [{ label: "Open EDA code", href: `${REPO_URL}/blob/main/src/rle/eda.py` }],
    },
    "Features and forecast": {
      title: "Prepare model inputs",
      summary: "Turn timestamps into useful features and estimate the next 24 hours of load.",
      description: "The forecast helps the controller understand upcoming energy demand.",
      input: "Hourly energy and weather readings",
      output: "Training features and a load forecast",
      links: [
        { label: "Feature code", href: `${REPO_URL}/blob/main/src/rle/build_features.py` },
        { label: "Forecast code", href: `${REPO_URL}/blob/main/src/rle/forecast.py` },
      ],
    },
    "Baselines": {
      title: "Set a comparison",
      summary: "Compare with doing nothing and simple rule-based controls.",
      description: "These reference results show whether the trained controller improves on simpler choices.",
      input: "The same energy scenarios",
      output: "Reference energy cost and peak demand",
      links: [{ label: "Baseline code", href: `${REPO_URL}/blob/main/src/rle/run_baselines.py` }],
    },
    "Train generalist": {
      title: "Train one controller",
      summary: "Train one policy across batteries, EV chargers and heating assets.",
      description: "Stable-Baselines3 trains the controller with SAC. Five independent runs help show how consistent it is.",
      input: "Prepared data and simulated assets",
      output: "Trained model files and run results",
      links: [
        { label: "Open W&B project", href: WANDB_URL },
        { label: "Training code", href: `${REPO_URL}/blob/main/src/training/train_generalist_runner.py` },
      ],
    },
    "Evaluate and gate": {
      title: "Check model safety",
      summary: "Test cost, peak demand, comfort and EV charging before approval.",
      description: "A model must meet the project’s fixed limits before it can be considered for production.",
      input: "Each trained model",
      output: "Measured results and a pass or fail decision",
      links: [
        { label: "View model results", href: "#versions", sameTab: true },
        { label: "Safety gate code", href: `${REPO_URL}/blob/main/src/registry/gate.py` },
      ],
    },
    "Register": {
      title: "Save the approved model",
      summary: "Keep the model and its results together; production use needs a person’s approval.",
      description: "The local registry records model status. W&B stores experiment and model tracking information.",
      input: "A model and its safety results",
      output: "A versioned registry record",
      links: [
        { label: "Open W&B project", href: WANDB_URL },
        { label: "View registered models", href: "#versions", sameTab: true },
      ],
    },
    "Serve": {
      title: "Run the model API",
      summary: "FastAPI accepts a request and returns an action after safety checks.",
      description: "Every response stays inside the action limits. Unsafe or invalid input uses the safe fallback.",
      input: "A simulated asset observation",
      output: "A bounded action from /predict",
      links: [{ label: "Open API docs", href: "/docs", sameTab: true }],
    },
    "Package and ship": {
      title: "Build a release",
      summary: "GitHub Actions runs checks and builds a Docker image.",
      description: "The release workflow loads approved Production weights, checks the container and publishes it to GHCR.",
      input: "Project code, tests and approved weights",
      output: "A verified Docker image published to GHCR",
      status: "Release workflow configured",
      links: [
        { label: "Open GitHub Actions", href: `${REPO_URL}/actions` },
        { label: "Docker docs", href: "https://docs.docker.com/" },
      ],
    },
    "Monitor": {
      title: "Watch service health",
      summary: "Prometheus collects service measures; Grafana turns them into charts.",
      description: "The dashboards show API speed, safety fallbacks, action limits and shared power use.",
      input: "Measures from the FastAPI service",
      output: "Service and energy-use dashboards",
      status: "Start the monitoring stack",
      links: [
        { label: "Open Grafana dashboard", href: GRAFANA_URL },
        { label: "Open Prometheus", href: PROMETHEUS_URL },
      ],
    },
    "Orchestrate": {
      title: "Run scheduled workflows",
      summary: "Prefect organizes asset setup and scheduled monitoring tasks.",
      description: "Workflows connect repeatable project steps and show their run status.",
      input: "Asset setup and monitoring jobs",
      output: "Tracked workflow runs",
      links: [{ label: "Open Prefect workspace", href: PREFECT_URL }],
    },
    "Detect drift": {
      title: "Check for changed data",
      summary: "The Prefect flow uses PSI and KS tests to compare new readings with training data.",
      description: "Drift checks are implemented in the monitoring flow. A dedicated dashboard is not ready yet.",
      input: "New readings and a fixed training reference",
      output: "A change report and candidate retraining request",
      status: "Dashboard not ready",
      links: [
        { label: "View drift section", href: "#drift", sameTab: true },
        { label: "Evidently docs", href: "https://docs.evidentlyai.com/" },
      ],
    },
    "Govern and audit": {
      title: "Review safety and changes",
      summary: "A person approves model releases; a protected change history is planned.",
      description: "Safety policies are listed below. A tamper-evident audit history is not available yet.",
      input: "Model results and approval decisions",
      output: "Human approval; audit history planned",
      status: "Audit history not built",
      links: [{ label: "View safety rules", href: "#governance", sameTab: true }],
    },
  };

  function renderPipelineLink(link) {
    const target = link.sameTab ? "" : ` target="_blank" rel="noopener noreferrer"`;
    return `<a class="flow-link" href="${esc(link.href)}"${target}>${esc(link.label)}<span aria-hidden="true"> ↗</span></a>`;
  }

  function animatePipeline(map) {
    map.querySelectorAll(".flow-lane__steps").forEach((steps) => {
      steps.style.setProperty("--flow-distance", `${Math.max(0, steps.scrollHeight - 24)}px`);
    });
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches || !("IntersectionObserver" in window)) {
      map.classList.add("is-visible");
      return;
    }
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        map.classList.add("is-visible");
        observer.disconnect();
      }
    }, { threshold: 0.08 });
    observer.observe(map);
  }

  async function loadLegacyPipeline() {
    try {
      const r = await fetch("/demo/pipeline", { cache: "no-store" });
      if (!r.ok) throw new Error(`Pipeline request failed (${r.status})`);
      const { phases } = await r.json();
      let n = 0;
      const map = $("pipeline-map");
      map.innerHTML = `<div class="flow-lanes">${phases.map((ph) => {
        const group = PIPELINE_GROUPS[ph.phase] || {
          label: esc(ph.phase),
          title: esc(ph.title),
          intro: "Open a step to learn what it does.",
        };
        return `
        <section class="flow-lane">
          <header class="flow-lane__head">
            <span class="flow-lane__label">${group.label}</span>
            <h3>${group.title}</h3>
            <p>${group.intro}</p>
          </header>
          <ol class="flow-lane__steps">${ph.steps.map((s, i) => {
          n += 1;
          const info = PIPELINE_STEPS[s.name] || {
            title: s.name,
            summary: s.what,
            description: s.what,
            input: "Project data or a model",
            output: "See the latest result below",
            links: [],
          };
          const state = info.status || (s.live ? "Result available" : "Not ready yet");
          const resultLabel = s.live ? "Latest result" : "Current status";
          const links = info.links.map(renderPipelineLink).join("");
          return `<li class="flow-lane__item" style="--step-index:${n - 1}">
              <details class="flow-card"${n === 1 ? " open" : ""}>
                <summary class="flow-card__summary">
                  <span class="flow-card__number">${String(n).padStart(2, "0")}</span>
                  <span class="flow-card__main">
                    <span class="flow-card__title">${esc(info.title)}</span>
                    <span class="flow-card__summary-text">${esc(info.summary)}</span>
                    <span class="flow-card__tools">${esc(info.tools || s.tool)}</span>
                  </span>
                  <span class="flow-card__toggle" aria-hidden="true"></span>
                </summary>
                <div class="flow-card__detail">
                  <div class="flow-card__content">
                    <p>${esc(info.description)}</p>
                    <dl class="flow-card__io">
                      <div><dt>Starts with</dt><dd>${esc(info.input)}</dd></div>
                      <div><dt>Produces</dt><dd>${esc(info.output)}</dd></div>
                    </dl>
                    <div class="flow-card__result">
                      <span>${resultLabel}</span>
                      <strong>${esc(s.metric)}</strong>
                      <small>${esc(state)}</small>
                    </div>
                    ${links ? `<div class="flow-card__links">${links}</div>` : ""}
                  </div>
                </div>
              </details>
            </li>`;
        }).join("")}</ol>
        </section>`;
      }).join("")}</div>`;
      animatePipeline(map);
    } catch (e) {
      $("pipeline-map").innerHTML = `<p class="empty">Could not load the workflow. Check that the API is running, then refresh.</p>`;
    }
  }

  // ── Boot ──────────────────────────────────────────────────────────────
  async function loadOps() {
    try {
      const r = await fetch("/demo/versions", { cache: "no-store" });
      const data = await r.json();
      renderVersions(data);
      renderAuthUI();
      const prod = data.production;
      if (prod) {
        $("led-prod").innerHTML = `${esc(prod.model_id)}<small>approved by ${esc((prod.metadata || {}).approved_by || "–")}</small>`;
        $("led-gate").innerHTML = `${esc(prod.gate_decision || "–")}<small>cost ${fmt((prod.kpis || {}).cost_total)} · peak ${fmt((prod.kpis || {}).daily_peak_average)}</small>`;
      }
    } catch (e) {
      $("lineage").innerHTML = `<li class="empty">Could not load versions: ${esc(e.message)}</li>`;
    }
  }

  renderGovernance();
  loadAuth();
  loadPipeline();
  loadOps();
  refreshServices();
  setInterval(refreshServices, 20000);
  let rt;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(loadOps, 200); });
})();
