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

  // Compact 1200x355 single-screen coordinates so all 15 pipeline stages fit on 1 page without scrolling.
  const PIPELINE_NODES = [
    { id: "data", x: 16, y: 16, w: 118, h: 82, tag: "01 DATA", title: "Energy data", tools: "DVC · CityLearn", source: "Ingest datasets", ready: "Data found", pending: "Missing", nav: "use" },
    { id: "eda", x: 146, y: 16, w: 118, h: 82, tag: "02 EDA", title: "Explore data", tools: "Pandas · SciPy", source: "Explore data", ready: "Report ready", pending: "Run EDA", href: `${REPO_URL}/blob/main/src/rle/eda.py` },
    { id: "features", x: 276, y: 16, w: 118, h: 82, tag: "03 FEAT", title: "Features", tools: "scikit-learn", source: "Features and forecast", ready: "Forecast ready", pending: "No forecast", href: `${REPO_URL}/blob/main/src/rle/build_features.py` },
    { id: "train", x: 406, y: 16, w: 118, h: 82, tag: "04 TRAIN", title: "Train policy", tools: "SB3 · SAC", source: "Train generalist", ready: "Runs evaluated", pending: "No results", nav: "observability" },
    { id: "gate", x: 536, y: 16, w: 118, h: 82, tag: "05 GATE", title: "Safety gate", tools: "Cost·Peak·EV", source: "Evaluate and gate", ready: "Gate active", pending: "Unchecked", isGate: true, nav: "observability" },
    { id: "approval", x: 666, y: 16, w: 118, h: 82, tag: "06 REVIEW", title: "Human review", tools: "Approver RBAC", manual: true, isGate: true, permNav: "approve_models", nav: "approvals", fallbackNav: "audit" },
    { id: "registry", x: 796, y: 16, w: 118, h: 82, tag: "07 REG", title: "Model registry", tools: "JSON · W&B", source: "Register", ready: "Prod registered", pending: "Unregistered", permNav: "approve_models", nav: "approvals", fallbackNav: "observability" },
    { id: "release", x: 926, y: 16, w: 118, h: 82, tag: "08 SHIP", title: "Build & ship", tools: "CI · Docker", fixed: true, ready: "CI/CD ready", href: `${REPO_URL}/actions` },
    { id: "api", x: 1056, y: 16, w: 128, h: 82, tag: "09 SERVE", title: "Serve API", tools: "FastAPI · Filter", service: "API", nav: "use" },

    { id: "runs", x: 406, y: 138, w: 132, h: 78, tag: "TRACK", title: "Experiment runs", tools: "W&B Tracking", source: "Train generalist", ready: "Runs logged", pending: "No runs", nav: "observability" },
    { id: "prometheus", x: 926, y: 138, w: 118, h: 78, tag: "METRICS", title: "Prometheus", tools: "/metrics scrape", service: "Prometheus", href: PROM_URL },
    { id: "grafana", x: 1056, y: 138, w: 128, h: 78, tag: "CHARTS", title: "Grafana", tools: "Ops dashboards", service: "Grafana", href: GRAFANA_URL },

    { id: "prefect", x: 406, y: 254, w: 132, h: 78, tag: "FLOWS", title: "Orchestration", tools: "Prefect flows", source: "Orchestrate", ready: "Flows ready", pending: "Offline", nav: "observability" },
    { id: "drift", x: 566, y: 254, w: 132, h: 78, tag: "DRIFT", title: "Detect drift", tools: "KS · PSI · AUC", source: "Detect drift", ready: "Monitor active", pending: "No run yet", nav: "drift" },
    { id: "candidate", x: 726, y: 254, w: 142, h: 78, tag: "RETRAIN", title: "Candidate retrain", tools: "Staged · No auto-swap", fixed: true, ready: "Human gate req.", permNav: "approve_models", nav: "approvals", fallbackNav: "drift" },
  ];

  const PIPELINE_EDGES = [
    { d: "M134 57 H146" },
    { d: "M264 57 H276" },
    { d: "M394 57 H406" },
    { d: "M524 57 H536" },
    { d: "M654 57 H666" },
    { d: "M784 57 H796" },
    { d: "M914 57 H926" },
    { d: "M1044 57 H1056" },
    { d: "M465 98 V138", secondary: true },
    { d: "M538 177 H855 V98", secondary: true },
    { d: "M1115 98 V118 H985 V138", secondary: true },
    { d: "M1044 177 H1056", secondary: true },
    { d: "M1120 98 V344 H472 V332", feedback: true },
    { d: "M538 293 H566", feedback: true },
    { d: "M698 293 H726", feedback: true },
    { d: "M797 254 V232 H595 V98", feedback: true },
  ];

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

  function renderPipelineCanvas(phases) {
    const stepsByName = Object.fromEntries((phases || []).flatMap((ph) => (ph.steps || []).map((s) => [s.name, s])));
    const pathsHtml = PIPELINE_EDGES.map((e) => {
      const cls = e.feedback ? "flow-edge flow-edge--feedback" : e.secondary ? "flow-edge flow-edge--secondary" : "flow-edge";
      return `<path class="${cls}" d="${e.d}" marker-end="url(#pipe-arrow)"></path>`;
    }).join("");

    const nodesHtml = PIPELINE_NODES.map((n) => {
      const st = resolveNodeState(n, stepsByName);
      const cls = [
        "pipe-node",
        st.ready ? "is-ready" : "is-warn",
        n.isGate ? "is-gate" : "",
      ]
        .filter(Boolean)
        .join(" ");
      const targetNav = n.permNav ? (UI.can(n.permNav) ? n.nav : n.fallbackNav) : n.nav;
      const isInternal = Boolean(targetNav);
      const attrs = isInternal
        ? `href="/app/${targetNav === "overview" ? "" : targetNav}" data-pipe-nav="${targetNav}"`
        : `href="${UI.esc(n.href || "#")}" target="_blank" rel="noopener noreferrer"`;
      const titleTip = `${n.title} (${n.tools})${st.metric ? ` — ${st.metric}` : ""}`;
      return `<a class="${cls}" ${attrs} title="${UI.esc(titleTip)}" style="--nx:${n.x};--ny:${n.y};--nw:${n.w};--nh:${n.h};">
        <div class="pipe-node__top">
          <span class="pipe-node__tag">${UI.esc(n.tag)}</span>
          <span class="pipe-node__dot"></span>
        </div>
        <div class="pipe-node__title">${UI.esc(n.title)}</div>
        <div class="pipe-node__tool">${UI.esc(n.tools)}</div>
        <div class="pipe-node__status">${UI.esc(st.label)}</div>
      </a>`;
    }).join("");

    return `
      <div class="pipeline-canvas-wrap" aria-label="End-to-end MLOps pipeline diagram">
        <svg class="pipeline-svg" viewBox="0 0 1200 355" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <marker id="pipe-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z"></path>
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
          <span class="kpi-card__meta">${(obs?.errors_and_alerts?.drift_incidents || []).length} recorded incidents</span>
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
        ${renderPipelineCanvas(phases)}
        <div class="pipeline-legend">
          <span><i class="leg-dot leg-dot--ok"></i>Active / Verified</span>
          <span><i class="leg-dot leg-dot--warn"></i>Human Gate / Pending</span>
          <span><i class="leg-line"></i>Monitoring & Retrain Feedback</span>
          <span style="margin-left:auto;">Click any stage to inspect or act</span>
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
