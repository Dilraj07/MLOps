/*
 * EnergyRL Core: Router, Auth/RBAC State, API Client, SVG Chart Engine, Modals.
 */
(() => {
  "use strict";

  const API_BASE = new URLSearchParams(window.location.search).get("api") || "";

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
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

  function toast(msg, duration = 4500) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => el.classList.remove("show"), duration);
  }

  const ACT_AS_KEY = "energyrl_act_as_role";
  const getActAsRole = () => {
    try {
      return (sessionStorage.getItem(ACT_AS_KEY) || "").trim().toLowerCase();
    } catch {
      return "";
    }
  };
  const setActAsRole = (role) => {
    try {
      if (role) sessionStorage.setItem(ACT_AS_KEY, role);
      else sessionStorage.removeItem(ACT_AS_KEY);
    } catch { }
  };

  async function api(path, opts = {}) {
    const actAs = getActAsRole();
    const extraHeaders = actAs ? { "X-Act-As-Role": actAs } : {};
    const res = await fetch(API_BASE + path, {
      credentials: "same-origin",
      cache: "no-store",
      headers: { "Content-Type": "application/json", ...extraHeaders, ...(opts.headers || {}) },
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

  // ── Confirmation Modal ─────────────────────────────────────────────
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

  // ── SVG Chart Helpers ──────────────────────────────────────────────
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
    const lRange =
      opts.yRange ||
      niceRange(
        left.flatMap((s) => s.values).concat((opts.refs || []).filter((r) => r.axis !== "right").map((r) => r.y)),
        0.1,
        opts.includeZero !== false
      );
    const rRange = right.length ? opts.y2Range || niceRange(right.flatMap((s) => s.values), 0.15, true) : null;
    const x = (i) => m.l + (i + 0.5) * bw;
    const yL = (v) => m.t + ph - ((v - lRange[0]) / (lRange[1] - lRange[0])) * ph;
    const yR = rRange ? (v) => m.t + ph - ((v - rRange[0]) / (rRange[1] - rRange[0])) * ph : yL;

    for (let k = 0; k <= 4; k++) {
      const v = lRange[0] + ((lRange[1] - lRange[0]) * k) / 4;
      const y = yL(v);
      svgEl("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: "var(--border)", "stroke-width": 1, "stroke-dasharray": k > 0 && k < 4 ? "2 3" : "none" }, svg);
      svgEl("text", { x: m.l - 7, y: y + 3.5, "text-anchor": "end", "font-size": 10, "font-family": "var(--mono)", fill: "var(--ink-mute)" }, svg).textContent = (opts.yFmt || ((d) => d.toFixed(1)))(v);
      if (rRange) {
        const v2 = rRange[0] + ((rRange[1] - rRange[0]) * k) / 4;
        svgEl("text", { x: m.l + pw + 7, y: y + 3.5, "text-anchor": "start", "font-size": 10, "font-family": "var(--mono)", fill: "var(--ink-mute)" }, svg).textContent = (opts.y2Fmt || ((d) => d.toFixed(2)))(v2);
      }
    }
    if (lRange[0] < 0 && lRange[1] > 0) {
      svgEl("line", { x1: m.l, x2: m.l + pw, y1: yL(0), y2: yL(0), stroke: "var(--ink-mute)", "stroke-width": 1 }, svg);
    }
    if (opts.leftLabel) svgEl("text", { x: m.l, y: 12, "text-anchor": "start", "font-size": 10, "font-weight": 600, "font-family": "var(--mono)", fill: "var(--ink-soft)" }, svg).textContent = opts.leftLabel;
    if (opts.rightLabel) svgEl("text", { x: m.l + pw, y: 12, "text-anchor": "end", "font-size": 10, "font-weight": 600, "font-family": "var(--mono)", fill: "var(--ink-soft)" }, svg).textContent = opts.rightLabel;
    const stepLbl = Math.max(1, Math.ceil(n / 8));
    opts.hours.forEach((h, i) => {
      if (i % stepLbl === 0) svgEl("text", { x: x(i), y: H - 7, "text-anchor": "middle", "font-size": 10, "font-family": "var(--mono)", fill: "var(--ink-mute)" }, svg).textContent = String(h).padStart(2, "0");
    });

    (opts.bands || []).forEach((b) => {
      svgEl("rect", { x: m.l + b.from * bw, y: m.t, width: (b.to - b.from + 1) * bw, height: ph, fill: b.color, opacity: b.opacity || 0.08 }, svg);
    });
    if (opts.playhead !== null && opts.playhead !== undefined && opts.playhead >= 0) {
      svgEl("rect", { x: m.l + opts.playhead * bw, y: m.t, width: bw, height: ph, fill: "var(--amber)", opacity: 0.16 }, svg);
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
          svgEl(
            "rect",
            {
              x: x(i) - w / 2 + off,
              y: Math.min(y0, y1),
              width: w,
              height: Math.max(1, Math.abs(y1 - y0)),
              fill: typeof s.color === "function" ? s.color(v, i) : s.color,
              rx: 2,
              opacity: s.opacity || 0.9,
            },
            svg
          );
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
        svgEl(
          "path",
          {
            d,
            fill: "none",
            stroke: s.color,
            "stroke-width": s.width || 2.2,
            "stroke-dasharray": s.dash ? "6 4" : "none",
            "stroke-linejoin": "round",
            "stroke-linecap": "round",
          },
          svg
        );
        if (s.dots && vals.length) {
          const i = vals.length - 1;
          svgEl("circle", { cx: x(i), cy: y(vals[i]), r: 3.5, fill: s.color }, svg);
        }
      }
    }

    for (const r of opts.refs || []) {
      const y = r.axis === "right" ? yR(r.y) : yL(r.y);
      svgEl("line", { x1: m.l, x2: m.l + pw, y1: y, y2: y, stroke: r.color, "stroke-width": 1.4, "stroke-dasharray": "4 4" }, svg);
      if (r.label) svgEl("text", { x: m.l + pw - 4, y: y - 5, "text-anchor": "end", "font-size": 10, "font-family": "var(--mono)", style: `fill:${r.color}` }, svg).textContent = r.label;
    }

    if (typeof opts.onHourClick === "function") {
      opts.hours.forEach((h, i) => {
        const hit = svgEl("rect", { x: m.l + i * bw, y: m.t, width: bw, height: ph, fill: "transparent", style: "cursor:pointer;" }, svg);
        hit.addEventListener("click", () => opts.onHourClick(h, i));
      });
    }

    container.replaceChildren(svg);
  }

  function legend(container, items) {
    if (!container) return;
    container.innerHTML = items
      .map((it) => `<span><i class="${it.box ? "box" : it.dash ? "dash" : ""}" style="${it.box ? "background" : "border-top-color"}:${it.color}"></i>${esc(it.label)}</span>`)
      .join("");
  }

  // ── Navigation & Role-Based Permissions ────────────────────────────
  const NAV_GROUPS = [
    {
      label: "Workspace",
      items: [
        { id: "overview", label: "Overview & Pipeline", path: "/app", perm: "use_model", icon: '<path d="M3 13h8V3H3v10zm0 8h8v-6H3v6zm10 0h8V11h-8v10zm0-18v6h8V3h-8z"/>' },
        { id: "use", label: "Model Usage & Sim", path: "/app/use", perm: "use_model", icon: '<path d="M8 5v14l11-7z"/>' },
      ],
    },
    {
      label: "Model Intelligence",
      items: [
        { id: "reuse", label: "Models & Observability", path: "/app/reuse", perm: "use_model", icon: '<path d="M3 17l6-6 4 4 8-8v5h2V3h-9v2h5l-6 6-4-4-7 7z"/>' },
      ],
    },
    {
      label: "Operations & Monitoring",
      items: [
        { id: "drift", label: "Drift Monitoring", path: "/app/drift", perm: "view_drift", icon: '<path d="M12 2L2 19h20L12 2zm0 5l6.5 11h-13L12 7z"/>' },
      ],
    },
    {
      label: "Governance & Control",
      items: [
        { id: "governance", label: "Governance", path: "/app/governance", perm: "view_governance", icon: '<path d="M12 1L3 5v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V5l-9-4z"/>' },
        { id: "audit", label: "Audit & Access", path: "/app/audit", perm: "view_audit", icon: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8l-6-6zm-1 7V3.5L18.5 9H13z"/>' },
        { id: "approvals", label: "Approvals & Rollback", path: "/app/approvals", perm: "approve_models", icon: '<path d="M9 16.2L4.8 12l-1.4 1.4L9 19 21 7l-1.4-1.4L9 16.2z"/>', badgeId: "nav-pending-badge" },
      ],
    },
  ];

  const PAGE_META = {
    overview: { group: "Workspace", title: "Overview & ML Pipeline" },
    use: { group: "Workspace", title: "Model Usage & Simulation" },
    reuse: { group: "Model Intelligence", title: "Models & Observability" },
    observability: { group: "Model Intelligence", title: "Models & Observability" },
    drift: { group: "Operations & Monitoring", title: "Drift Monitoring" },
    audit: { group: "Governance & Control", title: "Audit & Access Monitoring" },
    approvals: { group: "Governance & Control", title: "Approvals & Rollback" },
    governance: { group: "Governance & Control", title: "MLOps Governance" },
  };

  const PAGES = {};
  const state = {
    page: "overview",
    auth: {
      auth_required: false,
      github_configured: false,
      user: null,
      role: "sandbox",
      permissions: {
        use_model: true,
        view_observability: true,
        view_drift: true,
        run_drift_lab: true,
        view_audit: true,
        view_access_logs: true,
        export_reports: true,
        approve_models: true,
        reject_models: true,
        rollback_models: true,
        manage_serving: true,
        view_governance: true,
        train_models: true,
        register_models: true,
        manage_model_cards: true,
        review_models: true,
        assess_risk: true,
        manage_policies: true,
        manage_raci: true,
        manage_incidents: true,
        deploy_models: true,
        manage_users: true,
        manage_permissions: true,
        verify_audit: true,
      },
    },
    services: new Map(),
    pendingCount: 0,
  };

  function can(perm) {
    return Boolean(state.auth.permissions && state.auth.permissions[perm]);
  }

  function effectiveRole() {
    if (state.auth.user) return state.auth.user.role;
    if (state.auth.auth_required) return "unauthenticated";
    return state.auth.role && state.auth.role !== "sandbox" ? state.auth.role : "platform_admin";
  }

  function resolveInitialPage() {
    const p = window.location.pathname.replace(/\/+$/, "");
    if (p.startsWith("/app/")) {
      const sub = p.slice(5).toLowerCase();
      if (PAGE_META[sub]) return sub;
    }
    const hash = window.location.hash.replace("#", "").toLowerCase();
    if (hash === "drift") return "drift";
    if (hash === "versions") return can("approve_models") ? "approvals" : "observability";
    if (hash === "governance" || hash === "audit") return can("view_audit") ? "audit" : "overview";
    if (hash === "transfer" || hash === "replay" || hash === "feeder") return "use";
    return "overview";
  }

  function renderSidebar() {
    const container = $("nav-groups");
    if (!container) return;
    const html = NAV_GROUPS.map((grp) => {
      const visibleItems = grp.items.filter((it) => can(it.perm));
      if (!visibleItems.length) return "";
      return `
        <div>
          <div class="nav-group__label">${esc(grp.label)}</div>
          <div class="nav-list">
            ${visibleItems
              .map((it) => {
                const active = state.page === it.id ? "is-active" : "";
                const badge = it.badgeId ? `<span class="nav-badge" id="${it.badgeId}" ${state.pendingCount ? "" : "hidden"}>${state.pendingCount}</span>` : "";
                return `<a class="nav-item ${active}" href="${it.path}" data-nav="${it.id}">
                  <svg viewBox="0 0 24 24" fill="currentColor">${it.icon}</svg>
                  <span>${esc(it.label)}</span>${badge}
                </a>`;
              })
              .join("")}
          </div>
        </div>`;
    }).join("");
    container.innerHTML = html;
    container.querySelectorAll("[data-nav]").forEach((a) => {
      a.addEventListener("click", (ev) => {
        ev.preventDefault();
        navigate(a.dataset.nav);
        $("app-sidebar").classList.remove("is-open");
      });
    });
    renderNotchNav();
  }

  function setNotchOpen(open) {
    const wrap = $("notch-nav-wrap");
    const trigger = $("notch-trigger");
    const dropdown = $("notch-dropdown");
    if (!wrap || !trigger || !dropdown) return;
    wrap.classList.toggle("is-open", open);
    trigger.setAttribute("aria-expanded", open ? "true" : "false");
    dropdown.hidden = !open;
  }

  function renderNotchNav() {
    const dropdown = $("notch-dropdown");
    const labelEl = $("notch-active-label");
    const iconEl = $("notch-active-icon");
    if (!dropdown || !labelEl || !iconEl) return;

    const allItems = NAV_GROUPS.flatMap((g) => g.items).filter((it) => can(it.perm));
    const current = allItems.find((it) => it.id === state.page) || allItems[0];
    if (current) {
      labelEl.textContent = current.label;
      iconEl.innerHTML = `<svg viewBox="0 0 24 24" fill="currentColor">${current.icon}</svg>`;
    }

    dropdown.innerHTML = allItems
      .map((it) => {
        const active = it.id === state.page;
        return `<a class="notch-dropdown__item ${active ? "is-active" : ""}" href="${it.path}" data-notch-nav="${it.id}" role="menuitem">
          <span class="notch-dropdown__left">
            <svg viewBox="0 0 24 24" fill="currentColor">${it.icon}</svg>
            <span>${esc(it.label)}</span>
          </span>
          ${active ? '<span class="notch-dropdown__check" aria-hidden="true">✓</span>' : ""}
        </a>`;
      })
      .join("");

    dropdown.querySelectorAll("[data-notch-nav]").forEach((a) => {
      a.addEventListener("click", (ev) => {
        ev.preventDefault();
        setNotchOpen(false);
        navigate(a.dataset.notchNav);
      });
    });

    const trigger = $("notch-trigger");
    if (trigger && !trigger.dataset.bound) {
      trigger.dataset.bound = "1";
      trigger.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setProfileMenuOpen(false);
        const isOpen = $("notch-nav-wrap")?.classList.contains("is-open");
        setNotchOpen(!isOpen);
      });
      document.addEventListener("click", (ev) => {
        const wrap = $("notch-nav-wrap");
        if (wrap && !wrap.contains(ev.target)) setNotchOpen(false);
        const profWrap = $("notch-profile-wrap");
        if (profWrap && !profWrap.contains(ev.target)) setProfileMenuOpen(false);
      });
      document.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape") {
          setNotchOpen(false);
          setProfileMenuOpen(false);
        }
      });
    }

    const profBtn = $("notch-profile-btn");
    if (profBtn && !profBtn.dataset.bound) {
      profBtn.dataset.bound = "1";
      profBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setNotchOpen(false);
        const menu = $("notch-profile-menu");
        setProfileMenuOpen(menu ? menu.hidden : false);
      });
    }
  }

  function setProfileMenuOpen(open) {
    const btn = $("notch-profile-btn");
    const menu = $("notch-profile-menu");
    if (!btn || !menu) return;
    menu.hidden = !open;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  const ROLE_LABELS = {
    platform_admin: "Platform Admin (Full Access)",
    approver: "Approver (Approve & Deploy)",
    auditor: "Operator / Auditor (Drift & Audit)",
    viewer: "Viewer (Simulator & Read-Only)",
  };
  const BROAD_ROLES = ["platform_admin", "approver", "auditor", "viewer"];

  function renderRoleSwitcher() {
    const wrap = $("act-as-wrap");
    const sel = $("act-as-role-sel");
    const banner = $("role-preview-banner");
    if (!wrap || !sel || !banner) return;

    const u = state.auth.user;
    const hier = state.auth.role_hierarchy || {};
    const permMap = state.auth.role_permissions || {};
    const actualRole = u ? (u.actual_role || u.role) : (state.auth.auth_required ? "unauthenticated" : "platform_admin");
    const actualLevel = hier[actualRole] || (u ? 1 : 4);
    const currentRole = u ? u.role : (getActAsRole() || "platform_admin");
    const switchable = u && Array.isArray(u.switchable_roles)
      ? u.switchable_roles
      : BROAD_ROLES.filter((r) => (hier[r] || 0) <= actualLevel);

    if (switchable.length <= 1) {
      wrap.hidden = true;
      banner.hidden = true;
      return;
    }

    const labelFor = (r) => ROLE_LABELS[r] || r.replace(/_/g, " ");
    wrap.hidden = false;
    sel.innerHTML = switchable
      .map((r) => `<option value="${esc(r)}" ${r === currentRole ? "selected" : ""}>${esc(labelFor(r))}${r === actualRole ? " ★" : ""}</option>`)
      .join("");
    sel.onchange = () => switchAuthorityRole(sel.value === actualRole ? "" : sel.value);

    const isPreviewing = currentRole !== actualRole;
    if (!isPreviewing) {
      banner.hidden = true;
      return;
    }
    const actualPerms = (u && u.actual_permissions) || permMap[actualRole] || {};
    const effPerms = (u && u.permissions) || permMap[currentRole] || {};
    const extra = Object.keys(actualPerms)
      .filter((p) => actualPerms[p] && !effPerms[p])
      .sort()
      .map((p) => p.replace(/_/g, " "));
    banner.hidden = false;
    banner.innerHTML = `
      <div>
        <strong>Previewing:</strong> <span class="badge badge--amber">${esc(labelFor(currentRole))}</span>
        <span style="color:var(--ink-mute);"> · Your role: <strong>${esc(labelFor(actualRole))}</strong></span>
        <div style="margin-top:4px; color:var(--ink-mute); font-size:0.78rem;">
          <strong>Extra access you have:</strong>
          ${extra.length ? esc(extra.join(", ")) : "None (same permissions)"}
        </div>
      </div>
      <button type="button" class="btn btn--sm btn--primary" id="restore-role-btn">Back to ${esc(actualRole.replace(/_/g, " "))}</button>`;
    $("restore-role-btn")?.addEventListener("click", () => switchAuthorityRole(""));
  }

  async function switchAuthorityRole(targetRole) {
    setActAsRole(targetRole);
    if (state.auth.user) {
      try {
        const me = await api("/auth/me");
        state.auth.user = me;
        state.auth.role = me.role;
        state.auth.permissions = me.permissions || {};
      } catch (e) {
        toast(`Failed to switch role: ${e.message}`);
      }
    } else if (!state.auth.auth_required) {
      const permMap = state.auth.role_permissions || {};
      const eff = targetRole || "platform_admin";
      state.auth.role = eff;
      if (permMap[eff]) {
        state.auth.permissions = permMap[eff];
      }
    }
    renderAuthChrome();
    renderRoleSwitcher();
    await navigate(state.page || "overview", false);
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
      if (state.auth.github_configured) {
        ghBtn.href = `/auth/github/login?next=${encodeURIComponent(nextUrl)}`;
        ghBtn.classList.remove("is-disabled");
      } else {
        ghBtn.removeAttribute("href");
        ghBtn.setAttribute("aria-disabled", "true");
        $("auth-gate-note").textContent = "GitHub OAuth is not configured on this server (missing GITHUB_CLIENT_ID / GITHUB_CLIENT_SECRET).";
      }
      return false;
    }

    const avatarEl = $("user-avatar");
    const nameEl = $("user-name");
    const roleEl = $("user-role");
    const actionBtn = $("auth-action-btn");
    const topBadge = $("top-role-badge");

    const notchAvatar = $("notch-profile-avatar");
    const notchName = $("notch-profile-name");
    const notchMenuName = $("notch-profile-menu-name");
    const notchMenuRole = $("notch-profile-menu-role");
    const notchSignoutBtn = $("notch-signout-btn");
    const notchSignoutLabel = $("notch-signout-label");

    if (u) {
      const avatarHtml = u.avatar_url ? `<img src="${esc(u.avatar_url)}" alt="">` : esc((u.login || "U")[0].toUpperCase());
      avatarEl.innerHTML = avatarHtml;
      nameEl.textContent = u.handle;
      roleEl.textContent = `${u.role} role`;
      topBadge.textContent = u.role.toUpperCase();
      actionBtn.textContent = "Sign out";
      actionBtn.onclick = async () => {
        await post("/auth/logout", {});
        window.location.reload();
      };
      if (notchAvatar) notchAvatar.innerHTML = avatarHtml;
      if (notchName) notchName.textContent = u.handle;
      if (notchMenuName) notchMenuName.textContent = u.handle;
      if (notchMenuRole) notchMenuRole.textContent = `${u.role} role`;
      if (notchSignoutLabel) notchSignoutLabel.textContent = "Sign out";
      if (notchSignoutBtn) {
        notchSignoutBtn.disabled = false;
        notchSignoutBtn.onclick = actionBtn.onclick;
      }
    } else {
      const preview = getActAsRole();
      avatarEl.textContent = "S";
      nameEl.textContent = "Local Sandbox";
      roleEl.textContent = preview ? `Viewing as ${preview}` : "Auth Disabled (platform_admin)";
      topBadge.textContent = preview ? preview.toUpperCase() : "SANDBOX";
      if (notchAvatar) notchAvatar.textContent = "S";
      if (notchName) notchName.textContent = "Local Sandbox";
      if (notchMenuName) notchMenuName.textContent = "Local Sandbox";
      if (notchMenuRole) notchMenuRole.textContent = preview ? `Viewing as ${preview}` : "Auth Disabled (platform_admin)";
      if (state.auth.github_configured) {
        actionBtn.textContent = "Sign in with GitHub";
        actionBtn.onclick = () => {
          window.location.href = `/auth/github/login?next=${encodeURIComponent(window.location.pathname)}`;
        };
        if (notchSignoutLabel) notchSignoutLabel.textContent = "Sign in with GitHub";
        if (notchSignoutBtn) {
          notchSignoutBtn.disabled = false;
          notchSignoutBtn.onclick = actionBtn.onclick;
        }
      } else {
        actionBtn.hidden = true;
        if (notchSignoutLabel) notchSignoutLabel.textContent = "GitHub OAuth not configured";
        if (notchSignoutBtn) notchSignoutBtn.disabled = true;
      }
    }
    return true;
  }

  function renderDenied(pageId, reason) {
    const meta = PAGE_META[pageId] || { group: "Restricted", title: pageId };
    $("breadcrumbs").innerHTML = `<span>${esc(meta.group)}</span><span class="sep">/</span><strong>Access Restricted</strong>`;
    $("page-root").innerHTML = `
      <div class="card" style="max-width:560px; margin:32px auto; padding:28px;">
        <p class="denied-code">403 · PERMISSION REQUIRED</p>
        <h1 style="font-size:1.35rem; margin-top:6px;">You do not have access to ${esc(meta.title)}</h1>
        <p class="card__sub" style="margin-top:8px; font-size:0.9rem;">${esc(reason)}</p>
        <div style="margin-top:16px;">
          <button class="btn btn--primary" type="button" id="denied-back-btn">Return to Overview</button>
        </div>
      </div>`;
    $("denied-back-btn").addEventListener("click", () => navigate("overview"));
  }

  async function navigate(pageId, pushHistory = true) {
    const target = PAGE_META[pageId] ? pageId : "overview";
    state.page = target;

    const url = target === "overview" ? "/app" : `/app/${target}`;
    if (pushHistory && window.location.pathname !== url) {
      window.history.pushState({ page: target }, "", url);
    }

    renderSidebar();
    const meta = PAGE_META[target];
    $("breadcrumbs").innerHTML = `<span>Workspace</span><span class="sep">/</span><span>${esc(meta.group)}</span><span class="sep">/</span><strong>${esc(meta.title)}</strong>`;

    // Check role permissions locally AND validate against backend /audit/page-view
    const item = NAV_GROUPS.flatMap((g) => g.items).find((i) => i.id === target);
    if (item && !can(item.perm)) {
      renderDenied(target, `Your current role (${effectiveRole()}) lacks the '${item.perm}' permission required for this page.`);
      return;
    }

    if (state.auth.user) {
      try {
        await post("/audit/page-view", { page: target });
      } catch (e) {
        if (e.status === 403) {
          renderDenied(target, e.message);
          return;
        }
      }
    }

    const root = $("page-root");
    root.innerHTML = `<div class="empty-box">Loading ${esc(meta.title)}…</div>`;
    const renderer = PAGES[target];
    if (renderer) {
      await renderer(root);
    }
  }

  // ── Topbar Status & External Services ──────────────────────────────
  const localServiceUrl = (port, path) => {
    const u = new URL(window.location.href);
    u.port = String(port);
    u.pathname = path;
    u.search = "";
    u.hash = "";
    return u.href;
  };
  const SERVICES = [
    { name: "API", url: "/health", href: "/docs", same: true },
    { name: "Prometheus", url: localServiceUrl(9090, "/-/ready"), href: localServiceUrl(9090, "/") },
    { name: "Grafana", url: localServiceUrl(3000, "/api/health"), href: localServiceUrl(3000, "/d/energy-rl-controller") },
  ];

  async function probeService(s) {
    if (!s.same && !["localhost", "127.0.0.1"].includes(window.location.hostname)) {
      return false;
    }
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 2200);
      const r = await fetch(s.url, { mode: s.same ? "same-origin" : "no-cors", signal: ctrl.signal, cache: "no-store" });
      clearTimeout(t);
      return s.same ? r.ok : true;
    } catch {
      return false;
    }
  }

  let lastServicesSig = "";

  async function refreshTopStatus() {
    try {
      const meta = await api("/metadata");
      const pill = $("top-model-pill");
      const m = meta.active_model || {};
      pill.className = `pill-status ${m.model_id ? "is-ok" : "is-warn"}`;
      $("top-model-label").textContent = `Model: ${m.model_id || "unloaded"}`;
    } catch {
      const pill = $("top-model-pill");
      pill.className = "pill-status is-bad";
      $("top-model-label").textContent = "API offline";
    }

    if (can("approve_models")) {
      try {
        const { candidates } = await api("/registry/candidates?limit=50");
        state.pendingCount = (candidates || []).filter((c) => c.status === "PENDING_APPROVAL").length;
        const b = $("nav-pending-badge");
        if (b) {
          b.textContent = state.pendingCount;
          b.hidden = state.pendingCount === 0;
        }
      } catch { }
    }

    let states;
    try {
      const svcStatus = await api("/ops/services");
      states = SERVICES.map((s) => Boolean(svcStatus[s.name]));
    } catch {
      states = SERVICES.map((s) => (s.same ? false : false));
    }
    SERVICES.forEach((s, i) => state.services.set(s.name, states[i]));
    const sig = states.map((v) => (v ? "1" : "0")).join("");
    if (sig === lastServicesSig && $("services")?.querySelector(".svc-menu")) {
      return;
    }
    lastServicesSig = sig;
    const up = states.filter(Boolean).length;
    const prevOpen = $("services")?.querySelector(".svc-menu")?.open;
    $("services").innerHTML = `
      <details class="svc-menu"${prevOpen ? " open" : ""}>
        <summary><span class="svc__dot" style="background:${states[0] ? "var(--good)" : "var(--bad)"}"></span>Stack ${up}/${SERVICES.length}</summary>
        <div class="svc-menu__panel">
          ${SERVICES.map((s, i) => `
            <a class="svc ${states[i] ? "is-up" : ""}" href="${s.href}" target="_blank" rel="noopener noreferrer">
              <span class="svc__dot"></span><span>${s.name}</span>
              <span class="svc__state">${states[i] ? "Online" : "Offline"}</span>
            </a>`).join("")}
        </div>
      </details>`;
  }

  // ── Boot Sequence ──────────────────────────────────────────────────
  async function boot() {
    const params = new URLSearchParams(window.location.search);
    const authErr = params.get("auth_error");
    if (authErr) {
      const errEl = $("auth-gate-error");
      if (errEl) {
        errEl.textContent = authErr;
        errEl.hidden = false;
      }
      params.delete("auth_error");
      const clean = params.toString();
      window.history.replaceState({}, "", `${window.location.pathname}${clean ? `?${clean}` : ""}`);
    }

    try {
      const cfg = await api("/auth/config");
      Object.assign(state.auth, cfg);
    } catch { }

    try {
      const me = await api("/auth/me");
      state.auth.user = me;
      state.auth.role = me.role;
      state.auth.permissions = me.permissions || {};
    } catch {
      state.auth.user = null;
      if (state.auth.auth_required) {
        state.auth.role = "unauthenticated";
        state.auth.permissions = {};
      } else {
        const preview = getActAsRole();
        const permMap = state.auth.role_permissions || {};
        if (preview && permMap[preview]) {
          state.auth.role = preview;
          state.auth.permissions = permMap[preview];
        }
      }
    }

    const ok = renderAuthChrome();
    if (!ok) return;
    renderRoleSwitcher();

    $("menu-toggle")?.addEventListener("click", () => $("app-sidebar").classList.toggle("is-open"));
    $("top-model-pill")?.addEventListener("click", (ev) => {
      ev.preventDefault();
      navigate("observability");
    });
    document.querySelector(".brand")?.addEventListener("click", (ev) => {
      ev.preventDefault();
      navigate("overview");
    });
    window.addEventListener("popstate", () => navigate(resolveInitialPage(), false));

    await refreshTopStatus();
    setInterval(refreshTopStatus, 20000);
    await navigate(resolveInitialPage(), false);
  }

  window.EnergyUI = {
    $,
    esc,
    fmt,
    hh,
    pct,
    relTime,
    toast,
    api,
    post,
    confirmModal,
    svgEl,
    niceRange,
    drawChart,
    legend,
    state,
    can,
    effectiveRole,
    navigate,
    refreshTopStatus,
    registerPage: (id, fn) => {
      PAGES[id] = fn;
    },
  };

  document.addEventListener("DOMContentLoaded", boot);
})();

