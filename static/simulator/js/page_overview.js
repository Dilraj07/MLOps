/*
 * Page 1: Role-Specific Overview Dashboard + Single-Screen ML Pipeline Canvas
 * Fits the entire ML pipeline canvas cleanly in one viewport with zero scrollbars.
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  const REPO_URL = "https://github.com/Dilraj07/MLPOS";
  const localUrl = (port, path) => {
    const u = new URL(window.location.href);
    u.port = String(port);
    u.pathname = path;
    u.search = "";
    u.hash = "";
    return u.href;
  };
  const PROM_URL = localUrl(9090, "/");
  const GRAFANA_URL = localUrl(3000, "/d/energy-rl-controller");

  // Official crisp brand SVG marks (native brand colors, fixed 20x20 viewBox inside 28x28 tile)
  const BRAND_ICONS = {
    dvc: `<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#945DD6" d="M12 2L3 7v10l9 5 9-5V7l-9-5z"/><path fill="#13ADC7" d="M12 2v10l9-5-9-5z"/><path fill="#F46837" d="M3 7l9 5v10l-9-5V7z" opacity="0.88"/></svg>`,
    analysis: `<svg viewBox="0 0 24 24" fill="none" stroke="#0F766E" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 3v18h18"/><path d="M7 14l4-4 3 3 5-6"/><circle cx="19" cy="7" r="1.5" fill="#0F766E"/></svg>`,
    pytorch: `<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#EE4C2C" d="M12.005 2L6.3 7.705a8.065 8.065 0 1011.41 0l-1.414 1.414a6.065 6.065 0 11-8.582 0L12.005 4.828V2z"/><circle cx="14.9" cy="6.2" r="1.35" fill="#EE4C2C"/></svg>`,
    shield: `<svg viewBox="0 0 24 24" fill="none" stroke="#D97706" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 2l7 3.5v6c0 4.5-3 8.5-7 10.5-4-2-7-6-7-10.5v-6L12 2z"/><path d="M9 12l2 2 4-4" stroke="#0F766E"/></svg>`,
    github: `<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#181717" fill-rule="evenodd" clip-rule="evenodd" d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"/></svg>`,
    actions: `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9.5" fill="#2088FF"/><path fill="#FFFFFF" d="M10 8.2v7.6l6.2-3.8L10 8.2z"/></svg>`,
    docker: `<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#2496ED" d="M13.5 5h2.2v2.2h-2.2V5zm-2.8 0h2.2v2.2h-2.2V5zm-2.8 2.6h2.2v2.2H7.9V7.6zm2.8 0h2.2v2.2h-2.2V7.6zm2.8 0h2.2v2.2h-2.2V7.6zm-8.4 2.6h2.2v2.2H5.1v-2.2zm2.8 0h2.2v2.2H7.9v-2.2zm2.8 0h2.2v2.2h-2.2v-2.2zm2.8 0h2.2v2.2h-2.2v-2.2zm7.8 1.4c-.6-.4-1.8-.5-2.7-.3-.1-.9-.7-1.7-1.5-2.2l-.3-.2-.2.3c-.4.6-.5 1.5-.4 2.2.1.5.3 1 .7 1.4-.4.2-.9.3-1.4.3H2.6l-.1.4c-.2 1.6.2 3.3 1.2 4.6 1.2 1.5 3 2.3 5.3 2.3 5 0 8.8-2.3 10.6-6.5.7 0 2.2 0 3-1.5.1-.1.3-.5.3-.6l-.4-.2z"/></svg>`,
    wandb: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="2" y="2" width="20" height="20" rx="5" fill="#1F242D"/><circle cx="7.5" cy="9" r="2.1" fill="#FFBE00"/><circle cx="12" cy="15" r="2.1" fill="#FFBE00"/><circle cx="16.5" cy="9" r="2.1" fill="#FFBE00"/><path stroke="#FFBE00" stroke-width="1.8" stroke-linecap="round" d="M7.5 9l4.5 6 4.5-6"/></svg>`,
    fastapi: `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="#009688"/><path fill="#FFFFFF" d="M13.2 5.5L7.8 13h4.1l-1.1 5.5 5.4-7.5h-4.1l1.1-5.5z"/></svg>`,
    prefect: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="2" y="2" width="20" height="20" rx="5" fill="#070E18"/><path fill="#024DFD" d="M7 6.5l5.5 3v6L7 12.5v-6z"/><path fill="#458BFF" d="M12.5 9.5L17 7v6l-4.5 2.5v-6z"/><path fill="#FFFFFF" d="M7 12.5l5.5 3v3L7 15.5v-3z" opacity="0.9"/></svg>`,
    drift: `<svg viewBox="0 0 24 24" fill="none" stroke="#B45309" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12h3l2.5-6 4 12 3-8 2.5 2H22"/></svg>`,
    prometheus: `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="#E6522C"/><path fill="#FFFFFF" d="M12 5.2c1.2 1.8 3.2 3.3 3.2 6.1a3.2 3.2 0 11-6.4 0c0-1.4.6-2.6 1.3-3.5.1 1 .7 1.6 1.3 1.9-.3-1.4.1-3.1.6-4.5zM8.5 16.3h7v1.4h-7v-1.4zm1.2 2.2h4.6v1.2H9.7v-1.2z"/></svg>`,
    grafana: `<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="#1F242D"/><path fill="#F46800" d="M12 4.5a7.5 7.5 0 017.3 5.8l-1.9.4A5.6 5.6 0 0012 6.4V4.5z"/><path fill="#FF9830" d="M19.3 10.3a7.5 7.5 0 01-4.8 8.8l-.6-1.8a5.6 5.6 0 003.5-6.6l1.9-.4z"/><path fill="#F46800" d="M14.5 19.1a7.5 7.5 0 01-9.7-5.6l1.9-.3a5.6 5.6 0 007.2 4.1l.6 1.8z"/><circle cx="12" cy="12" r="3" fill="#FF9830"/></svg>`,
  };

  // 1200x390 single-screen MLOps architecture with tool logos & direct dashboard links
  const PIPELINE_NODES = [
    // Row 1: Data -> EDA -> Train & Test -> Safety Gate -> Human Review -> CI/CD -> Docker
    { id: "data", x: 16, y: 18, w: 146, h: 94, icon: "dvc", accent: "#945DD6", tag: "01 DATA", title: "Energy Data", tools: "DVC · CityLearn 3.0", source: "Ingest datasets", ready: "Data pinned", pending: "Missing", urlKey: "dvcFile" },
    { id: "eda", x: 180, y: 18, w: 148, h: 94, icon: "analysis", accent: "#0F766E", tag: "02 ANALYSIS", title: "EDA & Features", tools: "Pandas · SciPy · sklearn", source: "Features and forecast", ready: "Report & forecast", pending: "Run EDA", urlKey: "edaFile" },
    { id: "train", x: 346, y: 18, w: 152, h: 94, icon: "pytorch", accent: "#EE4C2C", tag: "03 TRAIN & TEST", title: "Train & Test", tools: "SB3 SAC · 5 Seeds · Pytest", source: "Train generalist", ready: "Seeds evaluated", pending: "No results", nav: "observability" },
    { id: "gate", x: 516, y: 18, w: 148, h: 94, icon: "shield", accent: "#D97706", tag: "04 GATE", title: "Safety Gate", tools: "Cost ≤ 1.05 · 0 Viol.", source: "Evaluate and gate", ready: "Gate active", pending: "Unchecked", isGate: true, permNav: "approve_models", nav: "approvals", fallbackNav: "observability" },
    { id: "approval", x: 682, y: 18, w: 148, h: 94, icon: "github", accent: "#181717", tag: "05 GOVERN", title: "Human Review", tools: "GitHub RBAC · Audit", manual: true, isGate: true, permNav: "approve_models", nav: "approvals", fallbackNav: "audit" },
    { id: "cicd", x: 848, y: 18, w: 156, h: 94, icon: "actions", accent: "#2088FF", tag: "06 CI/CD", title: "GitHub Actions", tools: "Ruff · Pytest · W&B Pull", fixed: true, ready: "Workflows green", urlKey: "actions" },
    { id: "docker", x: 1022, y: 18, w: 162, h: 94, icon: "docker", accent: "#2496ED", tag: "07 CONTAINER", title: "Docker · GHCR", tools: "Dockerfile · Compose", fixed: true, ready: "Image published", urlKey: "docker" },

    // Row 2: W&B Tracking -> W&B Artifacts/Registry -> FastAPI Serve
    { id: "wandb_runs", x: 346, y: 148, w: 158, h: 92, icon: "wandb", accent: "#FFBE00", tag: "W&B TRACK", title: "Weights & Biases", tools: "Experiment Runs", source: "Train generalist", ready: "Runs synced", pending: "No runs", urlKey: "wandb_runs" },
    { id: "wandb_reg", x: 522, y: 148, w: 168, h: 92, icon: "wandb", accent: "#FFBE00", tag: "W&B REGISTRY", title: "W&B Artifacts", tools: "Model Registry · :prod", source: "Register", ready: "Prod artifact", pending: "Unregistered", urlKey: "wandb_artifacts" },
    { id: "api", x: 1022, y: 148, w: 162, h: 92, icon: "fastapi", accent: "#009688", tag: "08 SERVE", title: "FastAPI Serve", tools: "/predict · /metrics", service: "API", urlKey: "api_docs" },

    // Row 3: Prefect Cloud <- Drift Monitor <- FastAPI, and Docker/FastAPI -> Prometheus -> Grafana
    { id: "prefect", x: 346, y: 276, w: 176, h: 92, icon: "prefect", accent: "#024DFD", tag: "CLOUD ORCH", title: "Prefect Cloud", tools: "Onboarding · Runs", source: "Orchestrate", ready: "Flows active", pending: "Offline", urlKey: "prefect_runs" },
    { id: "drift", x: 544, y: 276, w: 168, h: 92, icon: "drift", accent: "#B45309", tag: "DRIFT LAB", title: "Evidently Drift", tools: "KS · PSI · Domain AUC", source: "Detect drift", ready: "Monitor active", pending: "No run yet", nav: "drift" },
    { id: "prometheus", x: 848, y: 276, w: 156, h: 92, icon: "prometheus", accent: "#E6522C", tag: "METRICS", title: "Prometheus", tools: "Scrapes :8000/metrics", service: "Prometheus", urlKey: "prometheus" },
    { id: "grafana", x: 1022, y: 276, w: 162, h: 92, icon: "grafana", accent: "#F46800", tag: "DASHBOARDS", title: "Grafana", tools: "Ops & Drift Charts", service: "Grafana", urlKey: "grafana" },
  ];

  const PIPELINE_EDGES = [
    // Main horizontal spine
    { d: "M162 65 H180" },
    { d: "M328 65 H346" },
    { d: "M498 65 H516" },
    { d: "M664 65 H682" },
    { d: "M830 65 H848" },
    { d: "M1004 65 H1022" },
    // Docker -> FastAPI Serve
    { d: "M1103 112 V148" },
    // Train -> W&B Runs -> W&B Artifacts -> CI/CD (and Human Review -> W&B Artifacts)
    { d: "M422 112 V148", kind: "cloud" },
    { d: "M504 194 H522", kind: "cloud" },
    { d: "M756 112 V194 H690", kind: "cloud" },
    { d: "M690 176 H926 V112", kind: "cloud" },
    // FastAPI -> Prometheus -> Grafana
    { d: "M1022 214 H926 V276", kind: "telemetry" },
    { d: "M1004 322 H1022", kind: "telemetry" },
    // FastAPI -> Drift Monitor -> Prefect Cloud -> Train (closed-loop retrain)
    { d: "M1103 240 V258 H628 V276", kind: "feedback" },
    { d: "M544 322 H522", kind: "feedback" },
    { d: "M346 322 H334 V104 H346", kind: "feedback" },
  ];

  function resolveExternalUrl(urlKey, urls) {
    const repo = urls.repo || REPO_URL;
    const map = {
      dvcFile: `${repo}/blob/main/dvc.yaml`,
      edaFile: `${repo}/blob/main/src/rle/eda.py`,
      actions: urls.actions || `${repo}/actions`,
      docker: urls.docker || `${repo}/pkgs/container/controller-api`,
      wandb_runs: urls.wandb_runs || "https://wandb.ai",
      wandb_artifacts: urls.wandb_artifacts || (urls.wandb_runs ? `${urls.wandb_runs}/artifacts` : "https://wandb.ai"),
      prefect_runs: urls.prefect_runs || "https://app.prefect.cloud",
      prometheus: PROM_URL,
      grafana: urls.grafana_tunnel ? `${urls.grafana_tunnel}/d/energy-rl-controller` : GRAFANA_URL,
      api_docs: urls.api_docs || "/docs",
    };
    return map[urlKey] || repo;
  }

  function resolveNodeState(node, stepsByName) {
    if (node.service) {
      const up = UI.state.services.get(node.service);
      return up === undefined ? { label: "Checking…", ready: false } : { label: up ? "Online" : "Offline", ready: up };
    }
    if (node.manual) return { label: "Person approves", ready: false };
    if (node.fixed) return { label: node.ready, ready: true };
    const st = stepsByName[node.source];
    if (!st) return { label: node.pending || "Configured", ready: false };
    return { label: st.live ? node.ready : node.pending, ready: Boolean(st.live), metric: st.metric };
  }

  function renderPipelineCanvas(phases, urls) {
    const stepsByName = Object.fromEntries((phases || []).flatMap((ph) => (ph.steps || []).map((s) => [s.name, s])));
    const pathsHtml = PIPELINE_EDGES.map((e) => {
      const cls = e.kind ? `flow-edge flow-edge--${e.kind}` : "flow-edge";
      const marker = e.kind === "feedback" ? "url(#pipe-arrow-amber)" : e.kind === "cloud" ? "url(#pipe-arrow-cloud)" : "url(#pipe-arrow)";
      return `<path class="${cls}" d="${e.d}" marker-end="${marker}"></path>`;
    }).join("");

    const nodesHtml = PIPELINE_NODES.map((n, idx) => {
      const st = resolveNodeState(n, stepsByName);
      const cls = [
        "pipe-node",
        st.ready ? "is-ready" : "is-warn",
        n.isGate ? "is-gate" : "",
        n.urlKey ? "is-external" : "",
      ]
        .filter(Boolean)
        .join(" ");
      const targetNav = n.permNav ? (UI.can(n.permNav) ? n.nav : n.fallbackNav) : n.nav;
      const isInternal = Boolean(targetNav) && !n.urlKey;
      const href = isInternal ? `/app/${targetNav === "overview" ? "" : targetNav}` : resolveExternalUrl(n.urlKey, urls || {});
      const attrs = isInternal
        ? `href="${href}" data-pipe-nav="${targetNav}"`
        : `href="${UI.esc(href)}" target="_blank" rel="noopener noreferrer"`;
      const titleTip = `${n.title} (${n.tools})${st.metric ? ` — ${st.metric}` : ""}`;
      const iconSvg = BRAND_ICONS[n.icon] || "";
      const arrowGlyph = isInternal ? "→" : "↗";
      return `<a class="${cls}" ${attrs} title="${UI.esc(titleTip)}" style="--nx:${n.x};--ny:${n.y};--nw:${n.w};--nh:${n.h};--brand:${n.accent};--stagger:${idx};">
        <div class="pipe-node__head">
          <span class="pipe-node__logo">${iconSvg}</span>
          <div class="pipe-node__meta">
            <div class="pipe-node__tag-row">
              <span class="pipe-node__tag">${UI.esc(n.tag)}</span>
              <span class="pipe-node__dot"></span>
            </div>
            <div class="pipe-node__title">${UI.esc(n.title)}</div>
          </div>
        </div>
        <div class="pipe-node__tool">${UI.esc(n.tools)}</div>
        <div class="pipe-node__foot">
          <span class="pipe-node__status">${UI.esc(st.label)}</span>
          <span class="pipe-node__arrow" aria-hidden="true">${arrowGlyph}</span>
        </div>
      </a>`;
    }).join("");

    return `
      <div class="pipeline-canvas-wrap" aria-label="End-to-end MLOps pipeline diagram">
        <svg class="pipeline-svg" viewBox="0 0 1200 390" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <marker id="pipe-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z"></path>
            </marker>
            <marker id="pipe-arrow-cloud" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" fill="#2563EB"></path>
            </marker>
            <marker id="pipe-arrow-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" fill="#B45309"></path>
            </marker>
          </defs>
          ${pathsHtml}
        </svg>
        ${nodesHtml}
      </div>`;
  }

  function roleHeaderConfig(role) {
    if (role === "approver") {
      return {
        eyebrow: "Approver Control Center",
        title: "Release Governance & Model Operations",
        sub: "Monitor production model health, review staged retraining candidates, and manage verified rollbacks.",
        ctaLabel: "Review Approvals & Rollback",
        ctaNav: "approvals",
      };
    }
    if (role === "auditor" || role === "operator") {
      return {
        eyebrow: "Auditor Governance & Observability",
        title: "Compliance, Audit & Drift Oversight",
        sub: "Investigate model execution history, monitor resource access logs, and verify drift and safety compliance.",
        ctaLabel: "Open Audit & Access Logs",
        ctaNav: "audit",
      };
    }
    return {
      eyebrow: "Viewer Operations Workspace",
      title: "Energy RL Controller & Simulation",
      sub: "Run sandboxed asset simulations, inspect safety projections, and monitor live controller metrics.",
      ctaLabel: "Launch Model Usage & Sim",
      ctaNav: "use",
    };
  }

  UI.registerPage("overview", async (root) => {
    const role = UI.effectiveRole();
    const hdr = roleHeaderConfig(role);

    const [pipeRes, obsRes, auditRes] = await Promise.allSettled([
      UI.api("/demo/pipeline"),
      UI.api("/observability/summary"),
      UI.can("view_audit") ? UI.api("/audit/overview?limit=25") : Promise.resolve(null),
    ]);

    const phases = pipeRes.status === "fulfilled" ? pipeRes.value.phases : [];
    const pipeUrls = pipeRes.status === "fulfilled" ? (pipeRes.value.urls || {}) : {};
    const obs = obsRes.status === "fulfilled" ? obsRes.value : null;
    const audit = auditRes.status === "fulfilled" ? auditRes.value : null;

    const prod = obs?.governance_summary?.production_model || {};
    const activeModel = obs?.health?.active_model || {};
    const metrics = obs?.metrics || {};
    const driftStatus = obs?.health?.drift_monitor || {};
    const pendingCount = obs?.governance_summary?.pending_approvals || 0;
    const kpis = prod.kpis || {};

    let kpiCards = "";
    if (role === "approver") {
      kpiCards = `
        <div class="kpi-card ${pendingCount > 0 ? "is-highlight" : ""}">
          <span class="kpi-card__label">Pending Approvals</span>
          <span class="kpi-card__value">${pendingCount}</span>
          <span class="kpi-card__meta">${pendingCount > 0 ? "Awaiting human review" : "Queue clear"}</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Production Model</span>
          <span class="kpi-card__value">${UI.esc(activeModel.model_id || prod.model_id || "unloaded")}</span>
          <span class="kpi-card__meta">Cost ${UI.fmt(kpis.cost_total, 3)} · Peak ${UI.fmt(kpis.daily_peak_average, 3)}</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Safety & Fallbacks</span>
          <span class="kpi-card__value">${UI.fmt(metrics.safe_rate_pct ?? 100, 1)}%</span>
          <span class="kpi-card__meta">${metrics.projected_count || 0} projected · ${metrics.fallback_count || 0} fallbacks</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Alerts & Drift</span>
          <span class="kpi-card__value">${UI.esc(driftStatus.last_report?.status || "IDLE")}</span>
          <span class="kpi-card__meta">${driftStatus.current_buffer_size || 0}/${driftStatus.window_capacity || 200} buffer · ${(obs?.errors_and_alerts?.drift_incidents || []).length} historical incidents</span>
        </div>`;
    } else if (role === "auditor" || role === "operator") {
      const acc = audit?.access_summary || {};
      const policiesInPlace = (audit?.policies || []).filter((p) => p.in_place).length;
      kpiCards = `
        <div class="kpi-card">
          <span class="kpi-card__label">Active Model & Gate</span>
          <span class="kpi-card__value">${UI.esc(activeModel.model_id || "unloaded")}</span>
          <span class="kpi-card__meta">Gate: ${UI.esc(prod.gate_decision || "–")} · Approved by ${UI.esc(prod.metadata?.approved_by || "–")}</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Resource Access Events</span>
          <span class="kpi-card__value">${acc.total_events ?? 0}</span>
          <span class="kpi-card__meta">${acc.denied_count ?? 0} denied · ${acc.unique_authenticated_users ?? 0} users</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Drift Monitor Status</span>
          <span class="kpi-card__value">${UI.esc(driftStatus.last_report?.status || "IDLE")}</span>
          <span class="kpi-card__meta">${driftStatus.current_buffer_size || 0}/${driftStatus.window_capacity || 200} live buffer</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Compliance Policies</span>
          <span class="kpi-card__value">${policiesInPlace}/${(audit?.policies || []).length || 7}</span>
          <span class="kpi-card__meta">Verified controls active</span>
        </div>`;
    } else {
      kpiCards = `
        <div class="kpi-card">
          <span class="kpi-card__label">Active Model</span>
          <span class="kpi-card__value">${UI.esc(activeModel.model_id || "unloaded")}</span>
          <span class="kpi-card__meta">${UI.esc(activeModel.algorithm || "SAC")} · ${activeModel.observation_dim || 51} features</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Live Inferences</span>
          <span class="kpi-card__value">${metrics.total_inferences ?? 0}</span>
          <span class="kpi-card__meta">${UI.fmt(metrics.safe_rate_pct ?? 100, 1)}% safe · ${metrics.projected_count || 0} projected</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Latency (P95 / Mean)</span>
          <span class="kpi-card__value">${UI.fmt(metrics.latency?.p95_ms ?? 0, 1)} ms</span>
          <span class="kpi-card__meta">Mean ${UI.fmt(metrics.latency?.mean_ms ?? 0, 1)} ms</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Simulation Sandbox</span>
          <span class="kpi-card__value">4 Assets</span>
          <span class="kpi-card__meta">Battery · EV · Thermal · Feeder</span>
        </div>`;
    }

    const recentExecs = (obs?.recent_executions || []).slice(0, 4);
    const recentHtml = recentExecs.length
      ? `<ul class="event-feed">${recentExecs
          .map(
            (ex) => `<li>
            <div>
              <strong>${UI.esc(String(ex.asset_family || "asset").replace(/_/g, " "))}</strong>
              <span class="badge ${ex.is_safe ? "badge--ok" : "badge--bad"}" style="margin-left:6px;">${ex.is_safe ? (ex.was_projected ? "Projected" : "Safe") : "Fallback"}</span>
              <div class="card__sub">${UI.esc(ex.explanation || "")}</div>
            </div>
            <span class="mono" style="white-space:nowrap;">${UI.fmt(ex.latency_ms, 1)} ms</span>
          </li>`
          )
          .join("")}</ul>`
      : `<div class="empty-box">No live /predict executions recorded yet. Run an inference in Model Usage & Sim.</div>`;

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">${UI.esc(hdr.eyebrow)}</p>
          <h1 class="page-header__title">${UI.esc(hdr.title)}</h1>
          <p class="page-header__sub">${UI.esc(hdr.sub)}</p>
        </div>
        <div class="page-header__actions">
          <button class="btn btn--ghost" type="button" id="ov-obs-btn">Observability</button>
          <button class="btn btn--primary" type="button" id="ov-cta-btn">${UI.esc(hdr.ctaLabel)}</button>
        </div>
      </div>

      <section class="kpi-grid">${kpiCards}</section>

      <section class="card pipeline-card">
        <div class="card__head" style="margin-bottom:8px;">
          <div>
            <h2 class="card__title">ML Pipeline Architecture</h2>
            <p class="card__sub">Single-view live status from data ingestion and safety gating to serving and closed-loop drift feedback.</p>
          </div>
          <span class="badge badge--ok">Production: ${UI.esc(prod.model_id || activeModel.model_id || "none")}</span>
        </div>
        ${renderPipelineCanvas(phases, pipeUrls)}
        <div class="pipeline-legend">
          <span><i class="leg-dot leg-dot--ok"></i>Active / Verified</span>
          <span><i class="leg-dot leg-dot--warn"></i>Human Gate / Pending</span>
          <span><i class="leg-line leg-line--cloud"></i>W&B Cloud Sync</span>
          <span><i class="leg-line leg-line--telemetry"></i>Docker → Prometheus → Grafana</span>
          <span><i class="leg-line"></i>Drift → Prefect Retrain Loop</span>
          <span style="margin-left:auto;">Click any card to open its live dashboard (↗) or view (→)</span>
        </div>
      </section>

      <section class="grid-asymmetric">
        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Recent Model Activity</h2>
              <p class="card__sub">Latest verified inferences & safety filter outcomes</p>
            </div>
            <button class="btn btn--ghost btn--sm" type="button" id="ov-more-obs">View All</button>
          </div>
          ${recentHtml}
        </div>
        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Next Authorized Actions</h2>
              <p class="card__sub">Workflows available for your <code>${UI.esc(role)}</code> role</p>
            </div>
          </div>
          <div class="stack-16" style="gap:8px;">
            <button class="btn btn--ghost" style="justify-content:space-between;" data-go="use">
              <span>Run 24h Asset Replay, Transfer or /predict</span><span>→</span>
            </button>
            <button class="btn btn--ghost" style="justify-content:space-between;" data-go="observability">
              <span>Inspect Latency, Health & Execution Feed</span><span>→</span>
            </button>
            <button class="btn btn--ghost" style="justify-content:space-between;" data-go="drift">
              <span>Check Live Drift Buffer & Drift Lab</span><span>→</span>
            </button>
            ${UI.can("view_audit") ? `<button class="btn btn--ghost" style="justify-content:space-between;" data-go="audit"><span>Review Audit Trail & Resource Access</span><span>→</span></button>` : ""}
            ${UI.can("approve_models") ? `<button class="btn btn--primary" style="justify-content:space-between;" data-go="approvals"><span>Approvals (${pendingCount} pending) & Rollback</span><span>→</span></button>` : ""}
          </div>
        </div>
      </section>
    `;

    UI.$("ov-cta-btn")?.addEventListener("click", () => UI.navigate(hdr.ctaNav));
    UI.$("ov-obs-btn")?.addEventListener("click", () => UI.navigate("observability"));
    UI.$("ov-more-obs")?.addEventListener("click", () => UI.navigate("observability"));
    root.querySelectorAll("[data-go]").forEach((b) => b.addEventListener("click", () => UI.navigate(b.dataset.go)));
    root.querySelectorAll("[data-pipe-nav]").forEach((a) =>
      a.addEventListener("click", (ev) => {
        ev.preventDefault();
        UI.navigate(a.dataset.pipeNav);
      })
    );
  });
})();
