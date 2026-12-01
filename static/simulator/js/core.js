/*
 * EnergyRL Core: Lean Router, Auth/RBAC, API Client, SVG Chart Engine, Modals.
 */
(() => {
  "use strict";

  const API_BASE = new URLSearchParams(window.location.search).get("api") || "";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "–" : Number(v).toFixed(d));
  const hh = (h) => String(((h % 24) + 24) % 24).padStart(2, "0") + ":00";
  const pct = (r) => {
    if (r === null || r === undefined) return "–";
    if (Math.abs(r - 1) < 5e-4) return "baseline";
    return `${r < 1 ? "-" : "+"}${Math.abs((1 - r) * 100).toFixed(1)}%`;
  };
  const relTime = (ts) => {
    if (!ts) return "–";
    const d = typeof ts === "number" ? new Date(ts * 1000) : new Date(ts);
    return Number.isNaN(d.getTime()) ? String(ts) : d.toLocaleString();
  };

  function toast(msg, duration = 4000) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => el.classList.remove("show"), duration);
  }

  async function api(path, opts = {}) {
    const res = await fetch(API_BASE + path, {
      credentials: "same-origin",
      cache: "no-store",
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let body;
    try {
      body = JSON.parse(text);
    } catch {
      body = { detail: text };
    }
    if (!res.ok) {
      const err = new Error(body.detail || res.statusText || `HTTP ${res.status}`);
      err.status = res.status;
      err.body = body;
      throw err;
    }
    return body;
  }

  const post = (path, payload) => api(path, { method: "POST", body: JSON.stringify(payload) });

  function confirmModal({ eyebrow = "Confirm Action", title, body, requireReason = false, reasonPlaceholder = "Enter reason…", okLabel = "Confirm", danger = false }) {
    return new Promise((resolve) => {
      const dlg = $("confirm-dialog");
      const form = $("confirm-form");
      const reasonWrap = $("confirm-reason-wrap");
      const reasonInput = $("confirm-reason");
      const okBtn = $("confirm-ok");
      const cancelBtn = $("confirm-cancel");

      $("confirm-eyebrow").textContent = eyebrow;
      $("confirm-title").textContent = title;
      $("confirm-body").textContent = body;
      reasonWrap.hidden = !requireReason;
      reasonInput.value = "";
      reasonInput.placeholder = reasonPlaceholder;
      reasonInput.required = requireReason;
      okBtn.textContent = okLabel;
      okBtn.className = danger ? "btn btn--danger" : "btn btn--primary";

      const cleanup = (val) => {
        form.removeEventListener("submit", onSubmit);
        cancelBtn.removeEventListener("click", onCancel);
        dlg.removeEventListener("cancel", onCancel);
        if (dlg.open) dlg.close();
        resolve(val);
      };
      const onSubmit = (ev) => {
        ev.preventDefault();
        const reason = reasonInput.value.trim();
        if (requireReason && !reason) {
          reasonInput.focus();
          return;
        }
        cleanup({ confirmed: true, reason });
      };
      const onCancel = () => cleanup({ confirmed: false, reason: "" });

      form.addEventListener("submit", onSubmit);
      cancelBtn.addEventListener("click", onCancel);
      dlg.addEventListener("cancel", onCancel);
      dlg.showModal();
      if (requireReason) reasonInput.focus();
    });
  }

  // ── SVG Chart Engine ───────────────────────────────────────────────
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
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.aria || "chart" });

    const left = opts.series.filter((s) => s.axis !== "right");
    const right = opts.series.filter((s) => s.axis === "right");
    const lRange = opts.yRange || niceRange(left.flatMap((s) => s.values).concat((opts.refs || []).filter((r) => r.axis !== "right").map((r) => r.y)), 0.1, opts.includeZero !== false);
    const rRange = right.length ? opts.y2Range || niceRange(right.flatMap((s) => s.values), 0.15, true) : null;
    const x = (i) => m.l + (i + 0.5) * bw;
    const yL = (v) => m.t + ph - ((v - lRange[0]) / (lRange[1] - lRange[0])) * ph;
    const yR = rRange ? (v) => m.t + ph - ((v - rRange[0]) / (rRange[1] - rRange[0])) * ph : yL;

    for (let k = 0; k <= 4; k++) {
      const v = lRange[0] + ((lRange[1] - lRange[0]) * k) / 4;
      const y = yL(v);
      svgEl("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: "var(--border)", "stroke-width": 1, "stroke-dasharray": k === 0 ? "none" : "3 3" }, svg);
      svgEl("text", { x: m.l - 7, y: y + 4, "text-anchor": "end" }, svg).textContent = (opts.yFmt || ((d) => d.toFixed(1)))(v);
      if (rRange) {
        const v2 = rRange[0] + ((rRange[1] - rRange[0]) * k) / 4;
        svgEl("text", { x: m.l + pw + 7, y: y + 4, "text-anchor": "start" }, svg).textContent = (opts.y2Fmt || ((d) => d.toFixed(2)))(v2);
      }
    }
    if (lRange[0] < 0 && lRange[1] > 0) svgEl("line", { x1: m.l, x2: m.l + pw, y1: yL(0), y2: yL(0), stroke: "var(--ink-mute)", "stroke-width": 1 }, svg);
    if (opts.leftLabel) svgEl("text", { x: 4, y: 11, "text-anchor": "start" }, svg).textContent = opts.leftLabel;
    if (opts.rightLabel) svgEl("text", { x: W - 4, y: 11, "text-anchor": "end" }, svg).textContent = opts.rightLabel;
    const stepLbl = Math.max(1, Math.ceil(n / 8));
    opts.hours.forEach((h, i) => {
      if (i % stepLbl === 0) svgEl("text", { x: x(i), y: H - 7, "text-anchor": "middle" }, svg).textContent = String(h).padStart(2, "0");
    });

    (opts.bands || []).forEach((b) => svgEl("rect", { x: m.l + b.from * bw, y: m.t, width: (b.to - b.from + 1) * bw, height: ph, fill: b.color, opacity: b.opacity || 0.08 }, svg));
    if (opts.playhead !== null && opts.playhead !== undefined && opts.playhead >= 0) {
      svgEl("rect", { x: m.l + opts.playhead * bw, y: m.t, width: bw, height: ph, fill: "var(--accent)", opacity: 0.14 }, svg);
    }

    for (const s of opts.series) {
      const y = s.axis === "right" ? yR : yL;
      const upto = s.upto === undefined ? n - 1 : s.upto;
      if (upto < 0) continue;
      const vals = s.values.slice(0, upto + 1);
      if (s.type === "bar") {
        const w = bw * (s.barWidth || 0.6);
        const off = (s.barOffset || 0) * bw;
        vals.forEach((v, i) => {
          const y0 = y(0);
          const y1 = y(v);
          svgEl("rect", { x: x(i) - w / 2 + off, y: Math.min(y0, y1), width: w, height: Math.max(1, Math.abs(y1 - y0)), fill: typeof s.color === "function" ? s.color(v, i) : s.color, rx: 2, opacity: s.opacity || 0.9 }, svg);
        });
      } else {
        let d = "";
        vals.forEach((v, i) => {
          if (s.type === "step") {
            const x0 = m.l + i * bw;
            const x1 = m.l + (i + 1) * bw;
            d += `${i === 0 ? "M" : "L"}${x0},${y(v)} L${x1},${y(v)} `;
          } else {
            d += `${i === 0 ? "M" : "L"}${x(i)},${y(v)} `;
          }
        });
        svgEl("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width || 2.2, "stroke-dasharray": s.dash ? "6 4" : "none", "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
        if (s.dots && vals.length) svgEl("circle", { cx: x(vals.length - 1), cy: y(vals[vals.length - 1]), r: 3.5, fill: s.color }, svg);
      }
    }

    for (const r of opts.refs || []) {
      const y = r.axis === "right" ? yR(r.y) : yL(r.y);
      svgEl("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: r.color, "stroke-width": 1.4, "stroke-dasharray": "4 4" }, svg);
      if (r.label) svgEl("text", { x: m.l + pw - 4, y: y - 5, "text-anchor": "end", style: `fill:${r.color}` }, svg).textContent = r.label;
    }

    const crosshair = svgEl("line", { x1: 0, x2: 0, y1: m.t, y2: m.t + ph, stroke: "var(--ink-mute)", "stroke-width": 1, "stroke-dasharray": "3 3", opacity: 0 }, svg);
    const tip = document.createElement("div");
    tip.className = "chart-tooltip";
    tip.hidden = true;
    container.replaceChildren(svg, tip);

    const overlay = svgEl("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent", style: "cursor:crosshair" }, svg);
    overlay.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const px = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * W;
      const idx = Math.max(0, Math.min(n - 1, Math.floor((px - m.l) / bw)));
      const cx = x(idx);
      crosshair.setAttribute("x1", cx);
      crosshair.setAttribute("x2", cx);
      crosshair.setAttribute("opacity", "0.75");
      const hLabel = opts.hours[idx];
      const title = typeof hLabel === "number" ? hh(hLabel) : String(hLabel ?? idx);
      const rows = opts.series
        .filter((s) => s.values && s.values[idx] !== undefined && s.values[idx] !== null)
        .map((s) => {
          const val = s.values[idx];
          const c = typeof s.color === "function" ? s.color(val, idx) : s.color;
          const lbl = s.label || s.name || "Value";
          const formatted = typeof val === "number" && Number.isFinite(val) ? (s.axis === "right" && opts.y2Fmt ? opts.y2Fmt(val) : opts.yFmt ? opts.yFmt(val) : val.toFixed(2)) : String(val);
          return `<div class="chart-tooltip__row"><span class="chart-tooltip__dot" style="background:${c}"></span><span>${esc(lbl)}</span><strong>${esc(formatted)}</strong></div>`;
        })
        .join("");
      if (!rows) { tip.hidden = true; return; }
      tip.innerHTML = `<div class="chart-tooltip__head">${esc(title)}</div>${rows}`;
      tip.hidden = false;
      const pctX = (cx / W) * 100;
      tip.style.left = pctX > 65 ? "auto" : `calc(${pctX}% + 10px)`;
      tip.style.right = pctX > 65 ? `calc(${100 - pctX}% + 10px)` : "auto";
    });
    overlay.addEventListener("mouseleave", () => {
      crosshair.setAttribute("opacity", "0");
      tip.hidden = true;
    });
  }

  function legend(container, items) {
    if (!container) return;
    container.innerHTML = items
      .map((it) => `<span><i class="${it.box ? "box" : it.dash ? "dash" : ""}" style="${it.box ? "background" : "border-top-color"}:${it.color}"></i>${esc(it.label)}</span>`)
      .join("");
  }

  // ── 5 Consolidated Workspaces (supports all 8 backend /app/* URLs) ─
  const TOP_NAV = [
    { id: "overview", label: "Overview", path: "/app", perm: "use_model", match: ["overview"] },
    { id: "use", label: "Simulator", path: "/app/use", perm: "use_model", match: ["use", "reuse"] },
    { id: "observability", label: "Monitoring", path: "/app/observability", perm: "view_observability", match: ["observability", "drift"] },
    { id: "approvals", label: "Model Staging", path: "/app/approvals", perm: "approve_models", match: ["approvals"], badgeId: "nav-pending-badge" },
    { id: "governance", label: "Governance", path: "/app/governance", perm: "view_governance", match: ["governance", "audit"] },
  ];

  const PAGE_META = {
    overview: { title: "Overview", perm: "use_model", target: "overview" },
    use: { title: "Simulator", perm: "use_model", target: "use" },
    reuse: { title: "Simulator · Transfer", perm: "use_model", target: "use", tab: "transfer" },
    observability: { title: "Monitoring", perm: "view_observability", target: "observability" },
    drift: { title: "Monitoring · Drift", perm: "view_drift", target: "observability", tab: "drift" },
    approvals: { title: "Model Staging", perm: "approve_models", target: "approvals" },
    governance: { title: "Governance", perm: "view_governance", target: "governance" },
    audit: { title: "Governance · Audit", perm: "view_audit", target: "governance", tab: "audit" },
  };

  const PAGES = {};
  const state = {
    page: "overview",
    subtab: null,
    auth: {
      auth_required: false,
      github_configured: false,
      user: null,
      role: "sandbox",
      permissions: {
        use_model: true, view_observability: true, view_drift: true, run_drift_lab: true,
        view_audit: true, view_access_logs: true, export_reports: true,
        approve_models: true, reject_models: true, rollback_models: true, manage_serving: true,
        view_governance: true, train_models: true, register_models: true, manage_model_cards: true,
        review_models: true, assess_risk: true, manage_policies: true, manage_raci: true,
        manage_incidents: true, deploy_models: true, manage_users: true, manage_permissions: true, verify_audit: true,
      },
    },
    services: new Map(),
    pendingCount: 0,
  };

  function can(perm) { return Boolean(state.auth.permissions && state.auth.permissions[perm]); }
  function effectiveRole() {
    if (state.auth.user) return state.auth.user.role;
    return state.auth.auth_required ? "unauthenticated" : "approver";
  }

  function resolveInitialPage() {
    const p = window.location.pathname.replace(/\/+$/, "");
    if (p.startsWith("/app/")) {
      const sub = p.slice(5).toLowerCase();
      if (PAGE_META[sub]) return sub;
    }
    return "overview";
  }

  function renderNav() {
    const container = $("nav-groups");
    if (!container) return;
    container.innerHTML = TOP_NAV.filter((it) => can(it.perm))
      .map((it) => {
        const isActive = it.match.includes(state.page);
        const badge = it.badgeId ? `<span class="nav-badge" id="${it.badgeId}" ${state.pendingCount ? "" : "hidden"}>${state.pendingCount}</span>` : "";
        return `<a class="topnav__item ${isActive ? "is-active" : ""}" href="${it.path}" data-nav="${it.id}"><span>${esc(it.label)}</span>${badge}</a>`;
      })
      .join("");
    container.querySelectorAll("[data-nav]").forEach((a) => {
      a.addEventListener("click", (ev) => {
        ev.preventDefault();
        navigate(a.dataset.nav);
      });
    });
  }

  function renderAuthChrome() {
    const gate = $("auth-gate");
    const shell = $("app-shell");
    const u = state.auth.user;
    const needsAuth = state.auth.auth_required && !u;
    gate.hidden = !needsAuth;
    shell.hidden = needsAuth;
    if (needsAuth) {
      const ghBtn = $("gate-signin-btn");
      const nextUrl = window.location.pathname.startsWith("/app") ? window.location.pathname : "/app";
      if (state.auth.github_configured) ghBtn.href = `/auth/github/login?next=${encodeURIComponent(nextUrl)}`;
      else {
        ghBtn.removeAttribute("href");
        ghBtn.setAttribute("aria-disabled", "true");
        $("auth-gate-note").textContent = "GitHub OAuth is not configured on this server.";
      }
      return false;
    }
    const actionBtn = $("auth-action-btn");
    const topBadge = $("top-role-badge");
    if (u) {
      topBadge.textContent = `${u.handle} · ${u.role.toUpperCase()}`;
      actionBtn.hidden = false;
      actionBtn.textContent = "Sign out";
      actionBtn.onclick = async () => { await post("/auth/logout", {}); window.location.reload(); };
    } else {
      topBadge.textContent = "SANDBOX";
      if (state.auth.github_configured) {
        actionBtn.hidden = false;
        actionBtn.textContent = "Sign in";
        actionBtn.onclick = () => { window.location.href = `/auth/github/login?next=${encodeURIComponent(window.location.pathname)}`; };
      } else {
        actionBtn.hidden = true;
      }
    }
    return true;
  }

  function renderDenied(pageId, reason) {
    const meta = PAGE_META[pageId] || { title: pageId };
    $("page-root").innerHTML = `
      <div class="card" style="max-width:520px; margin:32px auto; padding:26px;">
        <p class="denied-code">403 · PERMISSION REQUIRED</p>
        <h1 style="font-size:1.3rem; margin-top:6px;">Access restricted for ${esc(meta.title)}</h1>
        <p class="card__sub" style="margin-top:8px;">${esc(reason)}</p>
        <div style="margin-top:16px;"><button class="btn btn--primary" type="button" id="denied-back-btn">Return to Overview</button></div>
      </div>`;
    $("denied-back-btn").addEventListener("click", () => navigate("overview"));
  }

  async function navigate(pageId, pushHistory = true) {
    const raw = PAGE_META[pageId] ? pageId : "overview";
    const meta = PAGE_META[raw];
    state.page = raw;
    state.subtab = meta.tab || null;

    const url = raw === "overview" ? "/app" : `/app/${raw}`;
    if (pushHistory && window.location.pathname !== url) window.history.pushState({ page: raw }, "", url);

    renderNav();
    document.title = `${meta.title} · EnergyRL`;

    if (!can(meta.perm)) {
      renderDenied(raw, `Your current role (${effectiveRole()}) lacks '${meta.perm}'.`);
      return;
    }

    const root = $("page-root");
    root.innerHTML = `<div class="empty-box">Loading ${esc(meta.title)}…</div>`;
    const renderer = PAGES[meta.target];
    if (renderer) await renderer(root, state.subtab);
  }

  async function refreshTopStatus() {
    try {
      const meta = await api("/metadata");
      const pill = $("top-model-pill");
      const m = meta.active_model || {};
      pill.className = `pill-status ${m.model_id ? "is-ok" : "is-warn"}`;
      $("top-model-label").textContent = m.model_id || "unloaded";
    } catch {
      $("top-model-pill").className = "pill-status is-bad";
      $("top-model-label").textContent = "API offline";
    }

    if (can("approve_models")) {
      try {
        const { candidates } = await api("/registry/candidates?limit=50");
        state.pendingCount = (candidates || []).filter((c) => c.status === "PENDING_APPROVAL").length;
        const b = $("nav-pending-badge");
        if (b) { b.textContent = state.pendingCount; b.hidden = state.pendingCount === 0; }
      } catch { }
    }

    try {
      const svcStatus = await api("/ops/services");
      Object.entries(svcStatus || {}).forEach(([k, v]) => state.services.set(k, Boolean(v)));
    } catch { }
  }

  async function boot() {
    const params = new URLSearchParams(window.location.search);
    const authErr = params.get("auth_error");
    if (authErr) {
      const errEl = $("auth-gate-error");
      if (errEl) { errEl.textContent = authErr; errEl.hidden = false; }
      params.delete("auth_error");
      window.history.replaceState({}, "", `${window.location.pathname}${params.toString() ? `?${params.toString()}` : ""}`);
    }
    try { Object.assign(state.auth, await api("/auth/config")); } catch { }
    try {
      const me = await api("/auth/me");
      state.auth.user = me;
      state.auth.role = me.role;
      state.auth.permissions = me.permissions || {};
    } catch {
      state.auth.user = null;
      if (state.auth.auth_required) { state.auth.role = "unauthenticated"; state.auth.permissions = {}; }
    }
    if (!renderAuthChrome()) return;

    $("top-model-pill")?.addEventListener("click", (ev) => { ev.preventDefault(); navigate("observability"); });
    document.querySelector(".brand")?.addEventListener("click", (ev) => { ev.preventDefault(); navigate("overview"); });
    window.addEventListener("popstate", () => navigate(resolveInitialPage(), false));

    await refreshTopStatus();
    setInterval(refreshTopStatus, 20000);
    await navigate(resolveInitialPage(), false);
  }

  window.EnergyUI = {
    $, esc, fmt, hh, pct, relTime, toast, api, post, confirmModal,
    svgEl, niceRange, drawChart, legend, state, can, effectiveRole,
    navigate, refreshTopStatus,
    registerPage: (id, fn) => { PAGES[id] = fn; },
  };

  document.addEventListener("DOMContentLoaded", boot);
})();
