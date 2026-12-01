/*
 * Page 2: Model Operations & Observability Dashboard
 * Connected exclusively to real backend telemetry (/observability/summary, /serving/fingerprint, /demo/versions, /reload).
 */
(() => {
  "use strict";
  const UI = window.EnergyUI;

  function drawCostBars(container, versions) {
    if (!container) return;
    if (!versions || !versions.length) {
      container.innerHTML = `<div class="empty-box">No evaluated version files found in models/.</div>`;
      return;
    }
    const items = [...versions].sort((a, b) => (a.tag === b.tag ? a.seed - b.seed : a.tag.localeCompare(b.tag)));
    UI.drawChart(container, {
      hours: items.map((v) => `${v.tag} s${v.seed}`),
      leftLabel: "cost ratio",
      yRange: [0, Math.max(1.15, ...items.map((v) => v.kpis?.cost_total || 0))],
      series: [
        {
          values: items.map((v) => v.kpis?.cost_total || 0),
          type: "bar",
          barWidth: 0.55,
          color: (val, i) => (items[i].is_production ? "var(--amber-ink)" : val <= 1.05 ? "var(--ink)" : "var(--bad)"),
        },
      ],
      refs: [{ y: 1.05, color: "var(--bad)", label: "Gate limit 1.05" }],
      aria: "Evaluated model cost ratios",
    });
  }

  function drawLatencyTrend(container, series) {
    if (!container) return;
    if (!series || !series.length) {
      container.innerHTML = `<div class="empty-box">No live /predict latency samples recorded yet.</div>`;
      return;
    }
    UI.drawChart(container, {
      hours: series.map((_, i) => i + 1),
      leftLabel: "ms",
      yRange: UI.niceRange(series.map((s) => s.latency_ms), 0.15, true),
      series: [
        {
          values: series.map((s) => s.latency_ms),
          color: "var(--amber-ink)",
          dots: true,
          width: 2.2,
        },
      ],
      refs: [{ y: 50, color: "var(--warn)", label: "SLA 50 ms" }],
      aria: "Recent inference latency trend",
    });
  }

  UI.registerPage("observability", async (root) => {
    const [obsRes, fpRes, verRes] = await Promise.allSettled([
      UI.api("/observability/summary"),
      UI.api("/serving/fingerprint"),
      UI.api("/demo/versions"),
    ]);

    if (obsRes.status !== "fulfilled") {
      root.innerHTML = `<div class="empty-box">Could not load observability telemetry: ${UI.esc(obsRes.reason?.message || "API error")}</div>`;
      return;
    }

    const obs = obsRes.value;
    const fp = fpRes.status === "fulfilled" ? fpRes.value : {};
    const vers = verRes.status === "fulfilled" ? verRes.value : { versions: [] };

    const health = obs.health || {};
    const active = health.active_model || {};
    const m = obs.metrics || {};
    const lat = m.latency || {};
    const drift = health.drift_monitor || {};
    const byFamily = m.by_asset_family || {};
    const maxFam = Math.max(1, ...Object.values(byFamily));

    const executions = obs.recent_executions || [];
    const warnings = obs.errors_and_alerts?.serving_warnings || [];
    const driftIncidents = obs.errors_and_alerts?.drift_incidents || [];
    const govEvents = obs.governance_summary?.recent_events || [];

    let filterMode = "all";

    const renderExecRows = () => {
      const filtered = executions.filter((ex) => {
        if (filterMode === "safe") return ex.is_safe && !ex.was_projected;
        if (filterMode === "projected") return ex.was_projected;
        if (filterMode === "fallback") return ex.is_safe === false;
        return true;
      });
      const tbody = UI.$("obs-exec-body");
      if (!tbody) return;
      if (!filtered.length) {
        tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; color:var(--ink-mute);">No executions matching filter "${UI.esc(filterMode)}".</td></tr>`;
        return;
      }
      tbody.innerHTML = filtered
        .slice(0, 25)
        .map(
          (ex) => `<tr>
          <td class="mono">${UI.esc(ex.timestamp_iso || UI.relTime(ex.timestamp))}</td>
          <td>${UI.esc(String(ex.asset_family || "unknown").replace(/_/g, " "))}</td>
          <td class="mono">${UI.esc((ex.action || []).map((v) => Number(v).toFixed(3)).join(", "))}</td>
          <td><span class="badge ${ex.is_safe === false ? "badge--bad" : ex.was_projected ? "badge--warn" : "badge--ok"}">${
            ex.is_safe === false ? "Fallback" : ex.was_projected ? "Projected" : "Safe"
          }</span></td>
          <td class="num">${UI.fmt(ex.latency_ms, 2)} ms</td>
          <td>${UI.esc(ex.explanation || "")}</td>
        </tr>`
        )
        .join("");
    };

    root.innerHTML = `
      <div class="page-header">
        <div>
          <p class="page-header__eyebrow">Model Operations & Observability</p>
          <h1 class="page-header__title">Live Serving State, Telemetry & Health</h1>
          <p class="page-header__sub">Real-time execution counters, latency percentiles, safety projections, and exception logs from the running API.</p>
        </div>
        <div class="page-header__actions">
          <button class="btn btn--ghost" type="button" id="obs-refresh-btn">Refresh</button>
          ${UI.can("manage_serving") ? `<button class="btn btn--primary" type="button" id="obs-reload-btn">Hot-Reload Model</button>` : ""}
        </div>
      </div>

      <section class="kpi-grid kpi-grid--6">
        <div class="kpi-card">
          <span class="kpi-card__label">Model Status</span>
          <span class="kpi-card__value">${health.model_loaded ? "ONLINE" : "UNLOADED"}</span>
          <span class="kpi-card__meta">Uptime ${Math.round(health.uptime_seconds || 0)} s</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Total Inferences</span>
          <span class="kpi-card__value">${m.total_inferences ?? 0}</span>
          <span class="kpi-card__meta">${Object.keys(byFamily).length || 0} asset families</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Safe Rate</span>
          <span class="kpi-card__value">${UI.fmt(m.safe_rate_pct ?? 100, 1)}%</span>
          <span class="kpi-card__meta">${m.fallback_count || 0} fail-closed fallbacks</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Safety Projections</span>
          <span class="kpi-card__value">${m.projected_count ?? 0}</span>
          <span class="kpi-card__meta">Actions clamped to limits</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Latency P50 / P95</span>
          <span class="kpi-card__value">${UI.fmt(lat.p50_ms, 1)} / ${UI.fmt(lat.p95_ms, 1)} ms</span>
          <span class="kpi-card__meta">P99: ${UI.fmt(lat.p99_ms, 1)} ms</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-card__label">Live Drift Buffer</span>
          <span class="kpi-card__value">${drift.current_buffer_size || 0}/${drift.window_capacity || 200}</span>
          <span class="kpi-card__meta">Status: ${UI.esc(drift.last_report?.status || "UNINITIALIZED")}</span>
        </div>
      </section>

      <section class="grid-asymmetric" style="margin-bottom:16px;">
        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Active Model Runtime & Memory Fingerprint</h2>
              <p class="card__sub">Verified directly from <code>/serving/fingerprint</code> in server memory</p>
            </div>
            <span class="badge ${health.model_loaded ? "badge--ok" : "badge--bad"}">${UI.esc(active.algorithm || "SAC")}</span>
          </div>
          <div class="table-wrap">
            <table class="data">
              <tbody>
                <tr><td>Model ID</td><td class="mono">${UI.esc(active.model_id || "none")}</td></tr>
                <tr><td>Checkpoint Path</td><td class="mono">${UI.esc(active.model_path || "–")}</td></tr>
                <tr><td>Observation / Action</td><td class="mono">${active.observation_dim || "–"} dims · ${UI.esc(active.action_space || "Box([-1, 1])")}</td></tr>
                <tr><td>Loaded At</td><td class="mono">${UI.esc(active.loaded_at_iso || "–")}</td></tr>
                <tr><td>Weights SHA-256</td><td class="mono">${fp.sha256 ? UI.esc(fp.sha256.slice(0, 24) + "…") : "–"}</td></tr>
                <tr><td>8-Probe Outputs</td><td class="mono">${(fp.probe_actions || []).map((x) => Number(x).toFixed(2)).join(" ") || "–"}</td></tr>
                <tr><td>In-Memory Heatwave Replay</td><td class="mono">${fp.heatwave_replay ? `cost ${UI.fmt(fp.heatwave_replay.cost_ratio, 3)} · peak ${UI.fmt(fp.heatwave_replay.peak_ratio, 3)}` : "–"}</td></tr>
              </tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Workload by Asset Family</h2>
              <p class="card__sub">Live inference distribution & shadow SLA metrics</p>
            </div>
          </div>
          <div class="stack-16" style="gap:10px;">
            ${
              Object.keys(byFamily).length
                ? Object.entries(byFamily)
                    .map(
                      ([fam, cnt]) => `
                    <div>
                      <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:4px;">
                        <span>${UI.esc(fam.replace(/_/g, " "))}</span>
                        <strong class="mono">${cnt}</strong>
                      </div>
                      <div class="dim-bar"><div style="width:${Math.round((cnt / maxFam) * 100)}%"></div></div>
                    </div>`
                    )
                    .join("")
                : `<div class="empty-box">No per-family inference counts recorded yet.</div>`
            }
          </div>
          <div style="margin-top:16px; padding-top:12px; border-top:1px solid var(--border); display:grid; grid-template-columns:1fr 1fr; gap:10px; font-size:0.8rem;">
            <div><span class="card__sub">Shadow Evaluations</span><div class="mono" style="font-weight:600;">${m.shadow_benchmarks?.total_evaluations ?? 0}</div></div>
            <div><span class="card__sub">Shadow SLA Compliance</span><div class="mono" style="font-weight:600;">${m.shadow_benchmarks?.sla_compliance_pct ?? 100}%</div></div>
          </div>
        </div>
      </section>

      <section class="grid-2" style="margin-bottom:16px;">
        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Recent Inference Latency</h2>
              <p class="card__sub">Last ${obs.latency_series?.length || 0} live executions (ms)</p>
            </div>
          </div>
          <div class="chart chart--sm" id="obs-latency-chart"></div>
        </div>
        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Evaluated Models vs. Safety Gate (1.05)</h2>
              <p class="card__sub">Measured cost ratio across seeds (amber = Production)</p>
            </div>
          </div>
          <div class="chart chart--sm" id="obs-cost-chart"></div>
        </div>
      </section>

      <section class="grid-asymmetric">
        <div class="card">
          <div class="card__head">
            <div>
              <h2 class="card__title">Execution History</h2>
              <p class="card__sub">Live <code>/predict</code> requests logged by <code>ProductionActivityLogger</code></p>
            </div>
            <div class="segmented" id="obs-exec-filter">
              <button type="button" data-f="all" class="on">All</button>
              <button type="button" data-f="safe">Safe</button>
              <button type="button" data-f="projected">Projected</button>
              <button type="button" data-f="fallback">Fallback</button>
            </div>
          </div>
          <div class="table-wrap" style="max-height:340px; overflow:auto;">
            <table class="data">
              <thead><tr><th>Time</th><th>Asset</th><th>Action</th><th>Safety</th><th class="num">Latency</th><th>Explanation</th></tr></thead>
              <tbody id="obs-exec-body"></tbody>
            </table>
          </div>
        </div>

        <div class="stack-16">
          <div class="card">
            <div class="card__head">
              <div>
                <h2 class="card__title">Warnings, Fallbacks & Drift Alerts</h2>
                <p class="card__sub">Recent anomalies from <code>serving.log</code> and <code>drift_incidents.jsonl</code></p>
              </div>
            </div>
            ${
              warnings.length || driftIncidents.length
                ? `<ul class="event-feed" style="max-height:220px; overflow:auto;">
                    ${driftIncidents
                      .slice(0, 5)
                      .map(
                        (d) => `<li><div><span class="badge badge--warn">Drift</span> <strong>${UI.esc(d.dataset_name || d.source || "alert")}</strong><div class="card__sub">${UI.esc(d.action_taken || d.status)} · ${UI.esc((d.drifted_features || []).join(", "))}</div></div><span class="mono">${UI.esc((d.timestamp_iso || "").slice(11, 19))}</span></li>`
                      )
                      .join("")}
                    ${warnings
                      .slice(0, 6)
                      .map(
                        (w) => `<li><div><span class="badge ${w.level === "ERROR" ? "badge--bad" : "badge--warn"}">${UI.esc(w.level)}</span> <span style="font-size:0.8rem;">${UI.esc(w.message)}</span></div><span class="mono">${UI.esc((w.timestamp_iso || "").slice(11, 19))}</span></li>`
                      )
                      .join("")}
                  </ul>`
                : `<div class="empty-box">No warnings or drift incidents logged.</div>`
            }
          </div>

          ${
            UI.can("view_audit")
              ? `<div class="card">
                  <div class="card__head">
                    <div>
                      <h2 class="card__title">Recent Governance Activity</h2>
                      <p class="card__sub">Authorized view of registry changes</p>
                    </div>
                    <button class="btn btn--ghost btn--sm" type="button" id="obs-go-audit">Full Audit →</button>
                  </div>
                  ${
                    govEvents.length
                      ? `<ul class="event-feed">${govEvents
                          .slice(0, 4)
                          .map(
                            (ev) => `<li><div><strong>${UI.esc(ev.event)}</strong> · <span class="mono">${UI.esc(ev.model_id)}</span><div class="card__sub">by ${UI.esc(ev.by)} · ${UI.esc(ev.reason || "")}</div></div><span class="mono">${UI.esc((ev.at_iso || "").slice(0, 10))}</span></li>`
                          )
                          .join("")}</ul>`
                      : `<div class="empty-box">No governance events recorded yet.</div>`
                  }
                </div>`
              : ""
          }
        </div>
      </section>
    `;

    drawLatencyTrend(UI.$("obs-latency-chart"), obs.latency_series || []);
    drawCostBars(UI.$("obs-cost-chart"), vers.versions || []);
    renderExecRows();

    UI.$("obs-exec-filter")?.querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => {
        filterMode = b.dataset.f;
        UI.$("obs-exec-filter").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
        renderExecRows();
      })
    );
    UI.$("obs-refresh-btn")?.addEventListener("click", () => UI.navigate("observability", false));
    UI.$("obs-go-audit")?.addEventListener("click", () => UI.navigate("audit"));
    UI.$("obs-reload-btn")?.addEventListener("click", async () => {
      const btn = UI.$("obs-reload-btn");
      btn.disabled = true;
      btn.textContent = "Reloading…";
      try {
        const res = await UI.post("/reload", {});
        UI.toast(`Reloaded active model: ${res.active_model?.model_id || "ok"}`);
        await UI.refreshTopStatus();
        await UI.navigate("observability", false);
      } catch (e) {
        UI.toast(`Reload failed: ${e.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = "Hot-Reload Model";
      }
    });
  });
})();

