/* Stage 16 Heavy Metal Soil Contamination ML Research Dashboard Client */

(() => {
  const TAB_META = {
    overview: ["1. Dataset Overview", "Cleaned dataset (n = 448), master 70/30 regional split, missingness, and target distributions."],
    eda: ["2. Exploratory Data Analysis", "Feature & target distributions, correlations, scatter exploration, outliers, and spatial cluster maps."],
    lab: ["3. Experiment Laboratory", "Configure and run leakage-safe 5-fold Stratified CV experiments strictly on train_dev.csv (n = 313 / As = 305)."],
    comparison: ["4. Model Comparison", "Filter, rank, and compare all completed Stages 7–13 & Lab experiments with OOF Predicted-vs-Actual plots."],
    ensembles: ["5. Ensemble Laboratory", "Base learners, 13 ensemble methods, learned simplex/stacking weights, and fold-level validation vs. single models."],
    explainability: ["6. Explainability (XAI)", "Intrinsic MDI & Huber coefficients, Dev OOF vs. Test permutation importance, exact SHAP, PDP, and sample waterfalls."],
    prediction: ["7. Final Prediction", "Validated soil input inference using frozen Stage 14 primary ensembles with live exact 128-coalition SHAP."],
    final_eval: ["8. Final Model Evaluation", "Locked unseen 30% test_holdout (n = 135 / As = 129) evaluation separated cleanly from 5-fold Dev CV."],
  };

  const METAL_ORDER = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"];
  const EFFECTIVE_FEATURES = ["soil_ph", "soil_ec_dSm", "soc_pct", "clay_pct", "silt_pct", "sand_pct", "region_cluster"];
  const FEATURE_LABELS = {
    region_cluster: "Region Cluster",
    soc_pct: "SOC (%)",
    clay_pct: "Clay (%)",
    silt_pct: "Silt (%)",
    sand_pct: "Sand (%)",
    soil_ph: "Soil pH",
    soil_ec_dSm: "Soil EC (dS/m)",
  };

  const cache = {};
  const loadedTabs = new Set();

  async function apiGet(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function regionLegendHtml() {
    return `<div class="legend-row">${Object.entries(Charts.REGION_COLORS)
      .map(([k, c]) => `<span class="legend-item"><span class="legend-swatch" style="background:${c}"></span>${k}</span>`)
      .join("")}</div>`;
  }

  function renderFigureGallery(figures) {
    return `<div class="figure-grid">${figures
      .map(
        (f) => `<div class="figure-card" data-fig-url="${f.url}" data-fig-title="${f.title}">
          <img src="${f.url}" alt="${f.title}" loading="lazy" />
          <div class="figure-cap"><span>${f.title}</span><span class="subtitle">Click to zoom</span></div>
        </div>`
      )
      .join("")}</div>`;
  }

  function bindFigureClicks(rootEl) {
    const modal = document.getElementById("figure-modal");
    const mImg = document.getElementById("modal-img");
    const mTitle = document.getElementById("modal-title");
    rootEl.querySelectorAll(".figure-card").forEach((card) => {
      card.addEventListener("click", () => {
        mTitle.textContent = card.dataset.figTitle;
        mImg.src = card.dataset.figUrl;
        modal.showModal();
      });
    });
  }

  function fmt(v, dec = 4) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(dec);
    return String(v);
  }

  // -------------------------------------------------------------------------
  // Module 1: Dataset Overview
  // -------------------------------------------------------------------------
  async function renderOverview() {
    const el = document.getElementById("tab-overview");
    el.innerHTML = "<div class='card'>Loading dataset overview...</div>";
    const data = (cache.overview = await apiGet("/api/overview"));
    updateIntegrityFooter(data.integrity);

    const d = data.dimensions;
    const ch = data.characteristics;
    const regionRows = Object.entries(ch.regions)
      .map(([reg, r]) => `<tr><td>${reg}</td><td>${r.total}</td><td>${r.train_dev} (${r.train_dev_pct}%)</td><td>${r.test_holdout} (${r.test_holdout_pct}%)</td></tr>`)
      .join("");
    const landRows = Object.entries(ch.land_use)
      .map(([lu, r]) => `<tr><td>${lu}</td><td>${r.total}</td><td>${r.train_dev} (${r.train_dev_pct}%)</td><td>${r.test_holdout} (${r.test_holdout_pct}%)</td></tr>`)
      .join("");

    el.innerHTML = `
      <div class="grid-kpi">
        <div class="kpi-card"><div class="kpi-label">Raw Dataset</div><div class="kpi-value">${d.raw_rows} × ${d.raw_columns}</div><div class="kpi-sub">${d.duplicates_removed} exact dupes &amp; ${d.zero_variance_removed.length} constant cols removed</div></div>
        <div class="kpi-card"><div class="kpi-label">Cleaned Dataset</div><div class="kpi-value">${d.cleaned_rows} × ${d.cleaned_columns}</div><div class="kpi-sub">Unique soil samples across 5 Tamil Nadu clusters</div></div>
        <div class="kpi-card"><div class="kpi-label">Master 70/30 Split</div><div class="kpi-value">${d.train_dev_rows} / ${d.test_holdout_rows}</div><div class="kpi-sub">Stratified by region_cluster (random_state=42)</div></div>
        <div class="kpi-card"><div class="kpi-label">Task Type</div><div class="kpi-value">7-Target Reg.</div><div class="kpi-sub">Continuous mg/kg (Classification: false)</div></div>
        <div class="kpi-card"><div class="kpi-label">FE1b Effective Inputs</div><div class="kpi-value">${ch.effective_fe1b_features.length} Features</div><div class="kpi-sub">6 soil properties + region_cluster</div></div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>Contamination Target Distribution</h3>
          <p class="card-desc">Inspect heavy metal concentration distributions across cleaned_soil_dataset.csv (n = 448; As n = 434).</p>
          <div class="controls-row">
            <div class="field">
              <label for="ov-metal-sel">Target Metal</label>
              <select id="ov-metal-sel">${data.target_summaries.map((t) => `<option value="${t.symbol}">${t.symbol} — ${t.name} (${t.unit})</option>`).join("")}</select>
            </div>
            <div class="field">
              <label for="ov-scale-sel">Scale</label>
              <select id="ov-scale-sel"><option value="raw">Raw (mg/kg)</option><option value="log1p">Diagnostic log1p(mg/kg)</option></select>
            </div>
          </div>
          <div id="ov-target-hist" class="chart-box"></div>
        </div>

        <div class="card">
          <h3>Target Variables Summary (Cleaned Dataset)</h3>
          <p class="card-desc">All targets are right-skewed continuous concentrations; Arsenic missing targets (14 rows) are excluded rather than imputed.</p>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Symbol</th><th>Valid n</th><th>Missing</th><th>Median</th><th>Mean</th><th>P95</th><th>Max</th><th>Skew</th><th>Status</th></tr></thead>
              <tbody>
                ${data.target_summaries.map((t) => `
                  <tr>
                    <td><strong>${t.symbol}</strong></td>
                    <td>${t.valid_n}</td>
                    <td>${t.missing_n}</td>
                    <td>${fmt(t.median, 2)}</td>
                    <td>${fmt(t.mean, 2)}</td>
                    <td>${fmt(t.p95, 2)}</td>
                    <td>${fmt(t.max, 2)}</td>
                    <td>${fmt(t.skewness, 2)}</td>
                    <td><span class="pill ${t.predictability === "PREDICTIVE" ? "pill-ok" : "pill-warn"}">${t.predictability === "PREDICTIVE" ? "Predictive" : "Near-Baseline"}</span></td>
                  </tr>`).join("")}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>Input Features &amp; Missing-Value Summary</h3>
          <p class="card-desc">Only soil_ec_dSm (6 rows = 1.34%) and arsenic_mg_kg (14 rows = 3.12%) have missing values.</p>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Feature</th><th>Kind</th><th>FE1b</th><th>Missing</th><th>Min / Categories</th><th>Median / Mean</th><th>Max</th></tr></thead>
              <tbody>
                ${data.feature_summaries.map((f) => {
                  if (f.kind === "numerical") {
                    return `<tr><td><code>${f.name}</code></td><td>Numeric</td><td>${f.retained_in_fe1b ? "Retained" : "Pruned"}</td><td>${f.missing_n}</td><td>${fmt(f.min, 2)}</td><td>${fmt(f.median, 2)} / ${fmt(f.mean, 2)}</td><td>${fmt(f.max, 2)}</td></tr>`;
                  }
                  return `<tr><td><code>${f.name}</code></td><td>Categorical</td><td>${f.retained_in_fe1b ? "Retained" : "Pruned"}</td><td>${f.missing_n}</td><td colspan="3">${Object.entries(f.categories).map(([k, v]) => `${k}: ${v}`).join(", ")}</td></tr>`;
                }).join("")}
              </tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <h3>Dataset Characteristics &amp; Split Stratification</h3>
          <p class="card-desc">Exact compositional closure: clay_pct + silt_pct + sand_pct = 100.000%. Documented clamping flags preserved unmodified.</p>
          <div class="table-wrap" style="margin-bottom:10px;">
            <table>
              <thead><tr><th>Region Cluster</th><th>Total</th><th>train_dev (70%)</th><th>test_holdout (30%)</th></tr></thead>
              <tbody>${regionRows}</tbody>
            </table>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Land Use</th><th>Total</th><th>train_dev</th><th>test_holdout</th></tr></thead>
              <tbody>${landRows}</tbody>
            </table>
          </div>
        </div>
      </div>
    `;

    function drawHist() {
      const sym = document.getElementById("ov-metal-sel").value;
      const sc = document.getElementById("ov-scale-sel").value;
      const t = data.target_summaries.find((x) => x.symbol === sym);
      const vals = sc === "log1p" ? t.values.map((v) => Math.log1p(v)) : t.values;
      Charts.renderHistogram(document.getElementById("ov-target-hist"), vals, {
        xLabel: sc === "log1p" ? `log1p(${t.column})` : `${t.column} (mg/kg)`,
        color: "#0f5c6e",
      });
    }
    document.getElementById("ov-metal-sel").addEventListener("change", drawHist);
    document.getElementById("ov-scale-sel").addEventListener("change", drawHist);
    drawHist();
  }

  // -------------------------------------------------------------------------
  // Module 2: Exploratory Data Analysis
  // -------------------------------------------------------------------------
  async function renderEda() {
    const el = document.getElementById("tab-eda");
    el.innerHTML = "<div class='card'>Loading EDA data...</div>";
    const data = (cache.eda = await apiGet("/api/eda"));

    const cols = data.numeric_columns;
    const colOpts = (def) => cols.map((c) => `<option value="${c}" ${c === def ? "selected" : ""}>${c}</option>`).join("");

    el.innerHTML = `
      <div class="notice">
        <strong>Exploratory Integrity:</strong> All statistics and plots reflect the un-transformed cleaned dataset (<code>n = 448</code>). High global inter-metal and spatial correlations (Moran's <em>I</em> = 0.27–0.50) drop near zero within regions (within-region Moran's <em>I</em> ≈ 0), revealing a regional-cluster step effect rather than local continuous gradients.
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>Interactive Feature / Target Distribution</h3>
          <div class="controls-row">
            <div class="field"><label for="eda-dist-col">Variable</label><select id="eda-dist-col">${colOpts("soc_pct")}</select></div>
            <div class="field"><label for="eda-dist-reg">Region Filter</label><select id="eda-dist-reg"><option value="ALL">All Regions (n=448)</option>${Object.keys(Charts.REGION_COLORS).map((r) => `<option value="${r}">${r}</option>`).join("")}</select></div>
          </div>
          <div id="eda-dist-chart" class="chart-box"></div>
        </div>

        <div class="card">
          <h3>Interactive Scatter Plot (Colored by Region)</h3>
          <div class="controls-row">
            <div class="field"><label for="eda-x">X Axis</label><select id="eda-x">${colOpts("soc_pct")}</select></div>
            <div class="field"><label for="eda-y">Y Axis</label><select id="eda-y">${colOpts("nickel_mg_kg")}</select></div>
          </div>
          <div id="eda-scatter-chart" class="chart-box"></div>
          ${regionLegendHtml()}
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>Interactive Correlation Matrix</h3>
          <div class="controls-row">
            <div class="field"><label for="eda-corr-type">Correlation Method</label><select id="eda-corr-type"><option value="spearman">Spearman Rank (ρ)</option><option value="pearson">Pearson Linear (r)</option></select></div>
          </div>
          <div id="eda-corr-chart" class="chart-box" style="overflow-x:auto;"></div>
        </div>

        <div class="card">
          <h3>Geographical Spatial Visualization (Tamil Nadu Clusters)</h3>
          <div class="controls-row">
            <div class="field"><label for="eda-geo-mode">Color / Size Encoding</label>
              <select id="eda-geo-mode">
                <option value="region">Region Cluster</option>
                <option value="lead_mg_kg">Pb Hotspot Intensity</option>
                <option value="chromium_mg_kg">Cr Hotspot Intensity</option>
                <option value="nickel_mg_kg">Ni Hotspot Intensity</option>
                <option value="zinc_mg_kg">Zn Hotspot Intensity</option>
                <option value="copper_mg_kg">Cu Hotspot Intensity</option>
                <option value="cadmium_mg_kg">Cd Hotspot Intensity</option>
              </select>
            </div>
          </div>
          <div id="eda-geo-chart" class="chart-box"></div>
          <p class="subtitle" style="margin-top:6px;">Note: 28 samples sit on the eastern longitude bound 80.30°E (Stage 2 EDA clamping diagnostic).</p>
        </div>
      </div>

      <div class="card">
        <h3>Outlier Analysis (1.5×IQR and 3×IQR Diagnostics)</h3>
        <p class="card-desc">All extreme values lie in the upper contamination tail and correspond to legitimate regional industrial/geogenic hotspots (preserved unmodified).</p>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Variable</th><th>n</th><th>Q1</th><th>Median</th><th>Q3</th><th>&gt; Q3 + 1.5×IQR</th><th>&gt; Q3 + 3×IQR</th><th>Max Value</th><th>Max Sample (Region)</th></tr></thead>
            <tbody>
              ${data.outlier_summary.map((r) => `<tr><td><code>${r.variable}</code></td><td>${r.n}</td><td>${r.q1}</td><td>${r.median}</td><td>${r.q3}</td><td>${r.n_high_15iqr}</td><td><strong>${r.n_extreme_3iqr}</strong></td><td>${r.max_value}</td><td>${r.max_sample_id} (${r.max_region})</td></tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h3>Stage 2 Published EDA Diagnostic Figures</h3>
        ${renderFigureGallery(data.figures)}
      </div>
    `;
    bindFigureClicks(el);

    function drawDist() {
      const col = document.getElementById("eda-dist-col").value;
      const reg = document.getElementById("eda-dist-reg").value;
      const vals = data.records.filter((r) => (reg === "ALL" || r.region_cluster === reg) && r[col] !== null).map((r) => r[col]);
      Charts.renderHistogram(document.getElementById("eda-dist-chart"), vals, { xLabel: col, color: Charts.REGION_COLORS[reg] || "#0f5c6e" });
    }
    function drawScatter() {
      const xc = document.getElementById("eda-x").value;
      const yc = document.getElementById("eda-y").value;
      const pts = data.records.filter((r) => r[xc] !== null && r[yc] !== null).map((r) => ({
        x: r[xc], y: r[yc], region: r.region_cluster,
        tooltip: `<strong>${r.sample_id}</strong> (${r.region_cluster})<br/>${xc}: ${r[xc]}<br/>${yc}: ${r[yc]}<br/>Land Use: ${r.land_use}`,
      }));
      Charts.renderScatterPlot(document.getElementById("eda-scatter-chart"), pts, { xLabel: xc, yLabel: yc });
    }
    function drawCorr() {
      const kind = document.getElementById("eda-corr-type").value;
      const mat = kind === "spearman" ? data.spearman_matrix : data.pearson_matrix;
      Charts.renderHeatmap(document.getElementById("eda-corr-chart"), cols, mat, { cellSize: 30, leftPad: 118, topPad: 98 });
    }
    function drawGeo() {
      const mode = document.getElementById("eda-geo-mode").value;
      let pts;
      if (mode === "region") {
        pts = data.records.map((r) => ({
          x: r.longitude, y: r.latitude, region: r.region_cluster, r: 4.3,
          tooltip: `<strong>${r.sample_id}</strong><br/>${r.region_cluster}<br/>Lat: ${r.latitude}, Lon: ${r.longitude}`,
        }));
      } else {
        const vals = data.records.map((r) => r[mode]).filter((v) => v !== null);
        const maxV = Math.max(...vals, 1);
        pts = data.records.filter((r) => r[mode] !== null).map((r) => {
          const ratio = Math.max(0, Math.min(1, r[mode] / maxV));
          const red = Math.round(35 + ratio * 205);
          const blue = Math.round(200 - ratio * 170);
          return {
            x: r.longitude, y: r.latitude, color: `rgb(${red}, 65, ${blue})`, r: 3.2 + ratio * 5.8,
            tooltip: `<strong>${r.sample_id}</strong> (${r.region_cluster})<br/>${mode}: ${r[mode]} mg/kg<br/>(${r.latitude}, ${r.longitude})`,
          };
        });
      }
      Charts.renderScatterPlot(document.getElementById("eda-geo-chart"), pts, { xLabel: "Longitude (°E)", yLabel: "Latitude (°N)" });
    }

    document.getElementById("eda-dist-col").addEventListener("change", drawDist);
    document.getElementById("eda-dist-reg").addEventListener("change", drawDist);
    document.getElementById("eda-x").addEventListener("change", drawScatter);
    document.getElementById("eda-y").addEventListener("change", drawScatter);
    document.getElementById("eda-corr-type").addEventListener("change", drawCorr);
    document.getElementById("eda-geo-mode").addEventListener("change", drawGeo);
    drawDist(); drawScatter(); drawCorr(); drawGeo();
  }

  // -------------------------------------------------------------------------
  // Module 3: Experiment Laboratory
  // -------------------------------------------------------------------------
  async function renderLab() {
    const el = document.getElementById("tab-lab");
    el.innerHTML = "<div class='card'>Loading Experiment Laboratory...</div>";
    const [opts, hist] = await Promise.all([apiGet("/api/lab/options"), apiGet("/api/lab/history")]);
    cache.labOpts = opts;

    el.innerHTML = `
      <div class="notice ok">
        <strong>Leakage-Safe Laboratory Protocol:</strong> Every experiment fits strictly inside <code>train_dev.csv</code> (<code>include_test=False</code>) using the established 5-fold <code>StratifiedKFold</code> CV (<code>random_state=42</code>). Runs are persisted to <code>experiments/stage16_dashboard/lab_experiments.jsonl</code>.
      </div>

      <div class="card">
        <h3>Configure &amp; Run Development Experiment</h3>
        <div class="controls-row">
          <div class="field"><label for="lab-target">Target Metal</label><select id="lab-target">${opts.targets.map((t) => `<option value="${t.symbol}">${t.symbol} (${t.column})</option>`).join("")}</select></div>
          <div class="field"><label for="lab-model">ML Model</label><select id="lab-model">${Object.keys(opts.models).map((m) => `<option value="${m}">${m}</option>`).join("")}</select></div>
          <div class="field"><label for="lab-fe">Feature Engineering Config</label><select id="lab-fe">${opts.fe_configs.map((f) => `<option value="${f}">${f}</option>`).join("")}</select></div>
          <div class="field"><label for="lab-transform">Target Transform</label><select id="lab-transform"><option value="raw">raw (mg/kg)</option><option value="log1p">log1p / expm1</option></select></div>
        </div>
        <div id="lab-hparams" class="controls-row"></div>
        <div class="controls-row" style="margin-bottom:0;">
          <button id="lab-run-btn" class="btn btn-primary" type="button">Run 5-Fold Stratified CV on train_dev</button>
          <span id="lab-status" class="pill pill-dev">Status: Ready (train_dev only)</span>
        </div>
      </div>

      <div id="lab-latest-result"></div>

      <div class="card">
        <h3>Stored Laboratory Experiment History (<span id="lab-hist-count">${hist.runs.length}</span> runs)</h3>
        <p class="card-desc">All custom runs stored in structured JSONL format with SHA-256 provenance.</p>
        <div class="table-wrap" id="lab-history-wrap"></div>
      </div>
    `;

    function renderHyperparamInputs() {
      const mkey = document.getElementById("lab-model").value;
      const spec = opts.models[mkey].params;
      const box = document.getElementById("lab-hparams");
      box.innerHTML = Object.entries(spec)
        .map(([pname, pmeta]) => {
          const defVal = pmeta.default === null ? "" : String(pmeta.default);
          const ph = pmeta.type === "int_or_none" ? "blank = None" : `${pmeta.min}..${pmeta.max}`;
          return `<div class="field"><label for="hp-${pname}">${pname} (${ph})</label><input id="hp-${pname}" data-param="${pname}" type="text" value="${defVal}" /></div>`;
        })
        .join("");
    }

    function renderHistoryTable(runs) {
      document.getElementById("lab-hist-count").textContent = String(runs.length);
      const wrap = document.getElementById("lab-history-wrap");
      if (runs.length === 0) {
        wrap.innerHTML = "<p style='padding:12px;' class='subtitle'>No custom Stage 16 lab runs yet. Configure parameters above and click Run.</p>";
        return;
      }
      wrap.innerHTML = `<table>
        <thead><tr><th>Run ID</th><th>Metal</th><th>Model</th><th>FE Config</th><th>CV R² (±SD)</th><th>CV RMSE</th><th>CV MAE</th><th>Spearman ρ</th><th>Overfit Gap</th><th>Hyperparameters</th></tr></thead>
        <tbody>
          ${runs.map((r) => `<tr>
            <td><code>${r.run_id}</code></td>
            <td><strong>${r.symbol}</strong></td>
            <td>${r.model_name}</td>
            <td>${r.fe_config}</td>
            <td>${fmt(r.summary.cv_r2_mean, 4)} ± ${fmt(r.summary.cv_r2_std, 4)}</td>
            <td>${fmt(r.summary.cv_rmse_mean, 3)}</td>
            <td>${fmt(r.summary.cv_mae_mean, 3)}</td>
            <td>${fmt(r.summary.cv_spearman_rho_mean, 4)}</td>
            <td>${fmt(r.summary.overfit_gap, 4)}</td>
            <td><code>${JSON.stringify(r.hyperparameters)}</code></td>
          </tr>`).join("")}
        </tbody>
      </table>`;
    }

    function renderLatestResult(run) {
      const box = document.getElementById("lab-latest-result");
      const s = run.summary;
      box.innerHTML = `
        <div class="grid-2">
          <div class="card">
            <h3>Latest Run Result: ${run.symbol} | ${run.model_name} (${run.fe_config})</h3>
            <p class="card-desc">Run ID: <code>${run.run_id}</code> | Partition: <code>${run.data_partition}</code> (n = ${s.n_samples})</p>
            <div class="grid-kpi" style="margin-bottom:12px;">
              <div class="kpi-card"><div class="kpi-label">5-Fold CV R²</div><div class="kpi-value">${fmt(s.cv_r2_mean, 4)}</div><div class="kpi-sub">± ${fmt(s.cv_r2_std, 4)} SD</div></div>
              <div class="kpi-card"><div class="kpi-label">5-Fold CV RMSE</div><div class="kpi-value">${fmt(s.cv_rmse_mean, 2)}</div><div class="kpi-sub">mg/kg (± ${fmt(s.cv_rmse_std, 2)})</div></div>
              <div class="kpi-card"><div class="kpi-label">5-Fold CV MAE</div><div class="kpi-value">${fmt(s.cv_mae_mean, 2)}</div><div class="kpi-sub">mg/kg (± ${fmt(s.cv_mae_std, 2)})</div></div>
              <div class="kpi-card"><div class="kpi-label">Overfit Gap</div><div class="kpi-value">${fmt(s.overfit_gap, 4)}</div><div class="kpi-sub">Train R² ${fmt(s.train_r2_mean, 4)}</div></div>
            </div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Fold</th><th>n_train / n_val</th><th>R²</th><th>RMSE</th><th>MAE</th><th>MedAE</th><th>Spearman ρ</th></tr></thead>
                <tbody>
                  ${run.fold_metrics.map((f) => `<tr><td>Fold ${f.fold}</td><td>${f.n_train} / ${f.n_val}</td><td>${fmt(f.r2, 4)}</td><td>${fmt(f.rmse, 3)}</td><td>${fmt(f.mae, 3)}</td><td>${fmt(f.medae, 3)}</td><td>${fmt(f.spearman_rho, 4)}</td></tr>`).join("")}
                </tbody>
              </table>
            </div>
          </div>
          <div class="card">
            <h3>Out-of-Fold (OOF) Actual vs. Predicted</h3>
            <div id="lab-oof-scatter" class="chart-box"></div>
            ${regionLegendHtml()}
          </div>
        </div>
      `;
      const pts = run.oof_points.map((p) => ({
        x: p.y_true, y: p.y_pred, region: p.region_cluster,
        tooltip: `<strong>${p.sample_id}</strong> (${p.region_cluster})<br/>Actual: ${p.y_true} mg/kg<br/>OOF Pred: ${p.y_pred} mg/kg`,
      }));
      Charts.renderScatterPlot(document.getElementById("lab-oof-scatter"), pts, {
        xLabel: `Observed ${run.symbol} (mg/kg)`, yLabel: `OOF Predicted ${run.symbol} (mg/kg)`,
        equalAxes: true, diagonal1to1: true,
      });
    }

    document.getElementById("lab-model").addEventListener("change", renderHyperparamInputs);
    document.getElementById("lab-run-btn").addEventListener("click", async () => {
      const btn = document.getElementById("lab-run-btn");
      const status = document.getElementById("lab-status");
      btn.disabled = true;
      status.className = "pill pill-warn";
      status.textContent = "Running 5-fold Stratified CV on train_dev...";
      try {
        const hparams = {};
        document.querySelectorAll("#lab-hparams input[data-param]").forEach((inp) => {
          hparams[inp.dataset.param] = inp.value;
        });
        const run = await apiPost("/api/lab/run", {
          target: document.getElementById("lab-target").value,
          model: document.getElementById("lab-model").value,
          fe_config: document.getElementById("lab-fe").value,
          target_transform: document.getElementById("lab-transform").value,
          hyperparameters: hparams,
        });
        status.className = "pill pill-ok";
        status.textContent = `Completed: ${run.run_id} (CV R²=${fmt(run.summary.cv_r2_mean, 4)})`;
        renderLatestResult(run);
        const refreshed = await apiGet("/api/lab/history");
        renderHistoryTable(refreshed.runs);
      } catch (err) {
        status.className = "pill pill-danger";
        status.textContent = `Error: ${err.message}`;
      } finally {
        btn.disabled = false;
      }
    });

    renderHyperparamInputs();
    renderHistoryTable(hist.runs);
    if (hist.runs.length > 0) renderLatestResult(hist.runs[0]);
  }

  // -------------------------------------------------------------------------
  // Module 4: Model Comparison
  // -------------------------------------------------------------------------
  async function renderComparison() {
    const el = document.getElementById("tab-comparison");
    el.innerHTML = "<div class='card'>Loading completed experiment leaderboard...</div>";
    const [data, labHist] = await Promise.all([apiGet("/api/experiments"), apiGet("/api/lab/history")]);
    cache.experiments = data;

    // Include any Stage 16 lab runs in comparison table
    const labRows = labHist.runs.map((r) => ({
      stage: r.stage, target: r.target, symbol: r.symbol, model_name: r.model_name,
      family: r.family, feature_config: r.fe_config, target_transform: r.target_transform,
      tuning_status: "Stage16_Lab",
      cv_r2_mean: r.summary.cv_r2_mean, cv_r2_std: r.summary.cv_r2_std,
      cv_rmse_mean: r.summary.cv_rmse_mean, cv_rmse_std: r.summary.cv_rmse_std,
      cv_mae_mean: r.summary.cv_mae_mean, cv_mae_std: r.summary.cv_mae_std,
      cv_medae_mean: r.summary.cv_medae_mean, cv_spearman_rho_mean: r.summary.cv_spearman_rho_mean,
      train_r2_mean: r.summary.train_r2_mean, overfit_gap: r.summary.overfit_gap,
      experiment_id: r.run_id,
    }));
    const allRows = [...labRows, ...data.rows];
    const stageOpts = ["ALL", ...new Set(allRows.map((r) => r.stage))];
    const famOpts = ["ALL", ...new Set(allRows.map((r) => r.family))];

    el.innerHTML = `
      <div class="notice">
        <strong>Regression Task Notice:</strong> ${data.task_note}
      </div>

      <div class="card">
        <h3>Filter Completed Experiments (Development 5-Fold Stratified CV)</h3>
        <div class="controls-row">
          <div class="field"><label for="cmp-metal">Target Metal</label><select id="cmp-metal">${METAL_ORDER.map((m) => `<option value="${m}">${m}</option>`).join("")}</select></div>
          <div class="field"><label for="cmp-stage">Stage</label><select id="cmp-stage">${stageOpts.map((s) => `<option value="${s}">${s}</option>`).join("")}</select></div>
          <div class="field"><label for="cmp-family">Model Family</label><select id="cmp-family">${famOpts.map((f) => `<option value="${f}">${f}</option>`).join("")}</select></div>
          <div class="field"><label for="cmp-metric">Sort / Plot Metric</label><select id="cmp-metric"><option value="cv_r2_mean">CV R² (Higher Better)</option><option value="cv_mae_mean">CV MAE mg/kg (Lower Better)</option><option value="cv_rmse_mean">CV RMSE mg/kg (Lower Better)</option><option value="cv_spearman_rho_mean">Spearman ρ (Higher Better)</option></select></div>
        </div>

        <div class="grid-2">
          <div>
            <h4 style="margin:0 0 6px;">Top 12 Filtered Configurations (Mean ± 1 CV SD)</h4>
            <div id="cmp-bar-chart" class="chart-box"></div>
          </div>
          <div>
            <h4 style="margin:0 0 6px;">Predicted vs. Actual (Development OOF Scatter)</h4>
            <div class="controls-row" style="margin-bottom:6px;">
              <div class="field"><label for="cmp-oof-src">Source</label><select id="cmp-oof-src"><option value="stage13_ensembles">Stage 13 Ensembles</option><option value="stage11_tuned">Stage 11 Tuned Singles</option></select></div>
              <div class="field" style="flex:1;"><label for="cmp-oof-model">Model / Configuration</label><select id="cmp-oof-model"></select></div>
            </div>
            <div id="cmp-oof-chart" class="chart-box"></div>
            ${regionLegendHtml()}
          </div>
        </div>
      </div>

      <div class="card">
        <h3>Completed Experiments Leaderboard (<span id="cmp-row-count">0</span> matching rows)</h3>
        <div class="table-wrap" id="cmp-table-wrap"></div>
      </div>

      <div class="card">
        <h3>Stage 12 Cross-Stage Comparison Figures</h3>
        ${renderFigureGallery(data.figures)}
      </div>
    `;
    bindFigureClicks(el);

    function populateOofModels() {
      const src = document.getElementById("cmp-oof-src").value;
      const list = data.oof_options[src];
      const sel = document.getElementById("cmp-oof-model");
      sel.innerHTML = list.map((m) => `<option value="${m}" ${m === "Ens_SimpleAvg_TreeLinearPair_FE1b" ? "selected" : ""}>${m}</option>`).join("");
    }

    async function drawOofScatter() {
      const src = document.getElementById("cmp-oof-src").value;
      const mkey = document.getElementById("cmp-oof-model").value;
      const sym = document.getElementById("cmp-metal").value;
      const out = await apiGet(`/api/oof_scatter?source=${encodeURIComponent(src)}&model_key=${encodeURIComponent(mkey)}&symbol=${encodeURIComponent(sym)}`);
      const pts = out.points.map((p) => ({
        x: p.y_true, y: p.y_pred, region: p.region_cluster,
        tooltip: `<strong>${p.sample_id}</strong> (${p.region_cluster})<br/>Actual: ${fmt(p.y_true, 2)}<br/>OOF Pred: ${fmt(p.y_pred, 2)}`,
      }));
      Charts.renderScatterPlot(document.getElementById("cmp-oof-chart"), pts, {
        xLabel: `Observed ${sym} (mg/kg)`, yLabel: `Dev OOF Predicted ${sym} (mg/kg)`,
        equalAxes: true, diagonal1to1: true,
      });
    }

    function updateComparisonView() {
      const sym = document.getElementById("cmp-metal").value;
      const stg = document.getElementById("cmp-stage").value;
      const fam = document.getElementById("cmp-family").value;
      const metric = document.getElementById("cmp-metric").value;
      const lowerBetter = metric === "cv_mae_mean" || metric === "cv_rmse_mean";
      const stdCol = metric.replace("_mean", "_std");

      let filtered = allRows.filter((r) => r.symbol === sym && (stg === "ALL" || r.stage === stg) && (fam === "ALL" || r.family === fam));
      filtered = filtered.filter((r) => r[metric] !== null && r[metric] !== undefined);
      filtered.sort((a, b) => (lowerBetter ? a[metric] - b[metric] : b[metric] - a[metric]));

      document.getElementById("cmp-row-count").textContent = String(filtered.length);
      const top12 = filtered.slice(0, 12).reverse().map((r) => ({
        label: `${r.model_name} (${String(r.feature_config).slice(0, 10)})`,
        value: Number(r[metric]),
        err: r[stdCol] ? Number(r[stdCol]) : 0,
      }));
      Charts.renderBarChart(document.getElementById("cmp-bar-chart"), top12, { horizontal: true, xLabel: metric });

      document.getElementById("cmp-table-wrap").innerHTML = `<table>
        <thead><tr><th>Rank</th><th>Stage</th><th>Model</th><th>Family</th><th>FE Config</th><th>Transform</th><th>CV R² (±SD)</th><th>CV RMSE (±SD)</th><th>CV MAE (±SD)</th><th>Spearman ρ</th><th>Overfit Gap</th></tr></thead>
        <tbody>
          ${filtered.slice(0, 150).map((r, i) => `<tr class="${r.model_name === "Ens_SimpleAvg_TreeLinearPair_FE1b" ? "highlight-row" : ""}">
            <td>${i + 1}</td><td>${r.stage}</td><td><strong>${r.model_name}</strong></td><td>${r.family}</td><td>${r.feature_config}</td><td>${r.target_transform}</td>
            <td>${fmt(r.cv_r2_mean, 4)} ± ${fmt(r.cv_r2_std, 4)}</td>
            <td>${fmt(r.cv_rmse_mean, 3)} ± ${fmt(r.cv_rmse_std, 3)}</td>
            <td>${fmt(r.cv_mae_mean, 3)} ± ${fmt(r.cv_mae_std, 3)}</td>
            <td>${fmt(r.cv_spearman_rho_mean, 4)}</td>
            <td>${fmt(r.overfit_gap, 4)}</td>
          </tr>`).join("")}
        </tbody>
      </table>`;
    }

    document.getElementById("cmp-metal").addEventListener("change", () => { updateComparisonView(); drawOofScatter(); });
    document.getElementById("cmp-stage").addEventListener("change", updateComparisonView);
    document.getElementById("cmp-family").addEventListener("change", updateComparisonView);
    document.getElementById("cmp-metric").addEventListener("change", updateComparisonView);
    document.getElementById("cmp-oof-src").addEventListener("change", () => { populateOofModels(); drawOofScatter(); });
    document.getElementById("cmp-oof-model").addEventListener("change", drawOofScatter);

    populateOofModels();
    updateComparisonView();
    drawOofScatter();
  }

  // -------------------------------------------------------------------------
  // Module 5: Ensemble Laboratory
  // -------------------------------------------------------------------------
  async function renderEnsembles() {
    const el = document.getElementById("tab-ensembles");
    el.innerHTML = "<div class='card'>Loading Stage 13 Ensemble Laboratory...</div>";
    const data = (cache.ensembles = await apiGet("/api/ensembles"));
    const rec = data.recommendation;

    el.innerHTML = `
      <div class="notice ok">
        <strong>Stage 13 Primary Recommendation (Pre-Registered on Dev CV):</strong> <code>${rec.recommended_primary_ensemble}</code> (50% <code>ExtraTrees_Raw</code> + 50% <code>Huber_Log1p</code> on <code>FE1b</code>) — 6-metal Dev CV R² = <strong>${rec["6metal_mean_cv"].r2}</strong>, MAE = <strong>${rec["6metal_mean_cv"].mae} mg/kg</strong>, Overfit Gap = <strong>${rec["6metal_mean_cv"].overfit_gap}</strong>.
      </div>

      <div class="card">
        <h3>6-Metal Aggregate Ensemble Leaderboard (5-Fold Dev CV, Inner-OOF Stacking/Weights)</h3>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Rank</th><th>Ensemble Name</th><th>Method</th><th>Base Pool</th><th>Mean CV R² (±SD)</th><th>Mean RMSE</th><th>Mean MAE</th><th>Spearman ρ</th><th>Overfit Gap</th></tr></thead>
            <tbody>
              ${data.aggregate_6metal.map((r, i) => `<tr class="${r.ensemble_name === rec.recommended_primary_ensemble ? "highlight-row" : ""}">
                <td>${i + 1}</td><td><strong>${r.ensemble_name}</strong></td><td>${r.family_label}</td><td>${r.pool}</td>
                <td>${fmt(r.cv_r2_mean, 4)} ± ${fmt(r.cv_r2_std, 4)}</td><td>${fmt(r.cv_rmse_mean, 2)}</td><td>${fmt(r.cv_mae_mean, 2)}</td><td>${fmt(r.cv_spearman_rho_mean, 4)}</td><td>${fmt(r.overfit_gap, 4)}</td>
              </tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>Best Ensemble vs. Best Single Tuned Model by Metal</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Metal</th><th>Best Single (R²)</th><th>Best Ensemble (R²)</th><th>Δ R²</th><th>Best Single (MAE)</th><th>Best Ensemble (MAE)</th><th>Δ MAE</th></tr></thead>
              <tbody>
                ${data.vs_best_single.map((r) => `<tr>
                  <td><strong>${r.symbol}</strong></td>
                  <td>${r.best_single_by_r2}: ${fmt(r.single_r2, 4)}</td>
                  <td>${r.best_ens_by_r2}: <strong>${fmt(r.ens_r2, 4)}</strong></td>
                  <td>${r.delta_r2_ens_minus_single >= 0 ? "+" : ""}${fmt(r.delta_r2_ens_minus_single, 4)}</td>
                  <td>${r.best_single_by_mae}: ${fmt(r.single_mae, 2)}</td>
                  <td>${r.best_ens_by_mae}: <strong>${fmt(r.ens_mae, 2)}</strong></td>
                  <td>${r.delta_mae_ens_minus_single >= 0 ? "+" : ""}${fmt(r.delta_mae_ens_minus_single, 2)}</td>
                </tr>`).join("")}
              </tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <h3>Inspect Learned Base-Model Weights by Metal &amp; Ensemble</h3>
          <div class="controls-row">
            <div class="field"><label for="ens-metal-sel">Metal</label><select id="ens-metal-sel">${METAL_ORDER.map((m) => `<option value="${m}">${m}</option>`).join("")}</select></div>
            <div class="field" style="flex:1;"><label for="ens-name-sel">Ensemble</label><select id="ens-name-sel">${data.aggregate_6metal.map((a) => `<option value="${a.ensemble_name}" ${a.ensemble_name === "Ens_Stack_RidgeCV_Core6_FE1b" ? "selected" : ""}>${a.ensemble_name}</option>`).join("")}</select></div>
          </div>
          <div id="ens-weights-chart" class="chart-box"></div>
        </div>
      </div>

      <div class="card">
        <h3>Stage 13 Ensemble Diagnostic Figures</h3>
        ${renderFigureGallery(data.figures)}
      </div>
    `;
    bindFigureClicks(el);

    function drawWeights() {
      const sym = document.getElementById("ens-metal-sel").value;
      const ename = document.getElementById("ens-name-sel").value;
      const rows = data.mean_weights.filter((w) => w.symbol === sym && w.ensemble_name === ename);
      Charts.renderBarChart(
        document.getElementById("ens-weights-chart"),
        rows.map((r) => ({ label: r.base_model, value: Number(r.mean_weight) })),
        { horizontal: true, xLabel: "Mean Learned Weight Across 5 Outer Folds" }
      );
    }
    document.getElementById("ens-metal-sel").addEventListener("change", drawWeights);
    document.getElementById("ens-name-sel").addEventListener("change", drawWeights);
    drawWeights();
  }

  // -------------------------------------------------------------------------
  // Module 6: Explainability (XAI)
  // -------------------------------------------------------------------------
  async function renderExplainability() {
    const el = document.getElementById("tab-explainability");
    el.innerHTML = "<div class='card'>Loading Stage 15 Explainability artifacts...</div>";
    const data = (cache.xai = await apiGet("/api/explainability"));

    el.innerHTML = `
      <div class="notice warn">
        <strong>Interpretability &amp; Non-Causality Notice:</strong> Permutation importance, SHAP attributions, and PDP curves quantify <em>statistical reliance</em> of the trained models within the 5 Tamil Nadu clusters—not causal geochemical mechanisms. Explanations are explicitly separated by data partition (<code>train_dev</code> vs. <code>test_holdout</code>).
      </div>

      <div class="card">
        <h3>Interactive Explainability Controls</h3>
        <div class="controls-row">
          <div class="field"><label for="xai-metal">Target Metal</label><select id="xai-metal">${METAL_ORDER.map((m) => `<option value="${m}">${m}</option>`).join("")}</select></div>
          <div class="field"><label for="xai-model">Model</label><select id="xai-model"><option value="Primary_Ensemble">Primary_Ensemble (50/50)</option><option value="ExtraTrees_Raw">ExtraTrees_Raw</option><option value="Huber_Log1p">Huber_Log1p</option></select></div>
          <div class="field"><label for="xai-part">Data Partition (for Permutation &amp; SHAP)</label><select id="xai-part"><option value="dev">Development Set (train_dev, n=313/305)</option><option value="test">Unseen Test Holdout (test_holdout, n=135/129)</option></select></div>
        </div>

        <div class="grid-2">
          <div>
            <h4 style="margin:0 0 6px;">Permutation Feature Importance (ΔR²)</h4>
            <div id="xai-perm-chart" class="chart-box"></div>
          </div>
          <div>
            <h4 style="margin:0 0 6px;">Exact Interventional Mean |SHAP| (mg/kg)</h4>
            <div id="xai-shap-chart" class="chart-box"></div>
          </div>
        </div>

        <div class="grid-2" style="margin-top:12px;">
          <div>
            <h4 style="margin:0 0 6px;">Regional Cluster Mean SHAP Shift (mg/kg)</h4>
            <div id="xai-region-chart" class="chart-box"></div>
          </div>
          <div>
            <h4 style="margin:0 0 6px;">1D Partial Dependence Curve (Development Set train_dev)</h4>
            <div class="controls-row" style="margin-bottom:6px;">
              <div class="field"><label for="xai-pdp-feat">Soil Feature</label>
                <select id="xai-pdp-feat">
                  <option value="soc_pct">soc_pct (%)</option>
                  <option value="clay_pct">clay_pct (%)</option>
                  <option value="silt_pct">silt_pct (%)</option>
                  <option value="sand_pct">sand_pct (%)</option>
                  <option value="soil_ph">soil_ph</option>
                  <option value="soil_ec_dSm">soil_ec_dSm (dS/m)</option>
                </select>
              </div>
            </div>
            <div id="xai-pdp-chart" class="chart-box"></div>
            <div class="legend-row">
              <span class="legend-item"><span class="legend-swatch" style="background:#1b7837"></span>Primary_Ensemble</span>
              <span class="legend-item"><span class="legend-swatch" style="background:#3182bd"></span>ExtraTrees_Raw</span>
              <span class="legend-item"><span class="legend-swatch" style="background:#d95f02"></span>Huber_Log1p</span>
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <h3>Individual Sample SHAP Waterfall Explorer (Primary Ensemble)</h3>
        <div class="controls-row">
          <div class="field"><label for="xai-ind-part">Sample Partition</label><select id="xai-ind-part"><option value="test_holdout">Unseen Test Holdout (test_holdout)</option><option value="train_dev">Development Set (train_dev)</option></select></div>
          <div class="field" style="flex:1;"><label for="xai-ind-sample">Sample ID</label><select id="xai-ind-sample"></select></div>
        </div>
        <div id="xai-ind-meta" class="subtitle" style="margin-bottom:8px;"></div>
        <div id="xai-ind-waterfall" class="chart-box"></div>
      </div>

      <div class="card">
        <h3>Intrinsic Model Importance: ExtraTrees MDI &amp; Huber_Log1p Standardized Coefficients (train_dev)</h3>
        <div id="xai-intrinsic-wrap" class="table-wrap"></div>
      </div>

      <div class="card">
        <h3>Stage 15 XAI Summary Figures (Including Full Beeswarm Plots)</h3>
        ${renderFigureGallery(data.figures)}
      </div>
    `;
    bindFigureClicks(el);

    function populateSamples() {
      const part = document.getElementById("xai-ind-part").value;
      const sym = document.getElementById("xai-metal").value;
      const pool = (part === "test_holdout" ? data.test_sample_shap : data.dev_sample_shap).filter((r) => r.symbol === sym);
      const sel = document.getElementById("xai-ind-sample");
      sel.innerHTML = pool
        .map((r) => `<option value="${r.sample_id}">${r.sample_id} (${r.region_cluster}) | Actual=${fmt(r.y_true, 2)} vs Pred=${fmt(r.y_pred_primary, 2)}</option>`)
        .join("");
    }

    function drawIndividualWaterfall() {
      const part = document.getElementById("xai-ind-part").value;
      const sym = document.getElementById("xai-metal").value;
      const sid = document.getElementById("xai-ind-sample").value;
      const pool = part === "test_holdout" ? data.test_sample_shap : data.dev_sample_shap;
      const row = pool.find((r) => r.symbol === sym && r.sample_id === sid);
      if (!row) return;
      const rawRec = cache.eda ? cache.eda.records.find((x) => x.sample_id === sid) : null;
      document.getElementById("xai-ind-meta").innerHTML = `<strong>Partition:</strong> <code>${part}</code> | <strong>Region:</strong> ${row.region_cluster} (${row.land_use}) | <strong>Actual:</strong> ${fmt(row.y_true, 2)} mg/kg | <strong>Primary Pred:</strong> ${fmt(row.y_pred_primary, 2)} mg/kg (ExtraTrees: ${fmt(row.y_pred_extratrees, 2)}, Huber: ${fmt(row.y_pred_huber_log1p, 2)}) | <strong>Residual:</strong> ${fmt(row.y_true - row.y_pred_primary, 2)} mg/kg`;
      const contribs = EFFECTIVE_FEATURES.map((f) => ({
        label: FEATURE_LABELS[f],
        value: f === "region_cluster" ? Charts.REGION_SHORT[row.region_cluster] : (rawRec ? fmt(rawRec[f], 2) : "—"),
        phi: Number(row[`shap_primary_${f}`]),
      }));
      Charts.renderWaterfall(document.getElementById("xai-ind-waterfall"), Number(row.base_value_primary), contribs, Number(row.y_pred_primary), Number(row.y_true), "mg/kg");
    }

    function updateXai() {
      const sym = document.getElementById("xai-metal").value;
      const model = document.getElementById("xai-model").value;
      const partChoice = document.getElementById("xai-part").value;
      const permPart = partChoice === "dev" ? "train_dev_5fold_oof" : "test_holdout";
      const shapPart = partChoice === "dev" ? "train_dev" : "test_holdout";

      const pRows = data.permutation.filter((r) => r.symbol === sym && r.model_name === model && r.data_partition === permPart)
        .sort((a, b) => a.r2_drop_mean - b.r2_drop_mean);
      Charts.renderBarChart(
        document.getElementById("xai-perm-chart"),
        pRows.map((r) => ({ label: FEATURE_LABELS[r.feature_or_block], value: Number(r.r2_drop_mean), err: Number(r.r2_drop_sd_across_folds) })),
        { horizontal: true, xLabel: `Permutation ΔR² (${permPart})` }
      );

      const sRows = data.shap_global.filter((r) => r.symbol === sym && r.model_name === model && r.data_partition === shapPart)
        .sort((a, b) => a.mean_abs_shap_mg_kg - b.mean_abs_shap_mg_kg);
      Charts.renderBarChart(
        document.getElementById("xai-shap-chart"),
        sRows.map((r) => ({ label: FEATURE_LABELS[r.feature], value: Number(r.mean_abs_shap_mg_kg), color: "#0f5c6e" })),
        { horizontal: true, xLabel: `Mean |SHAP| in mg/kg (${shapPart})` }
      );

      const rRows = data.shap_region_shifts.filter((r) => r.symbol === sym && r.model_name === model && r.data_partition === shapPart);
      Charts.renderBarChart(
        document.getElementById("xai-region-chart"),
        rRows.map((r) => ({ label: Charts.REGION_SHORT[r.region_cluster], value: Number(r.mean_region_shap_mg_kg), color: Charts.REGION_COLORS[r.region_cluster] })),
        { horizontal: false, yLabel: `Mean Region SHAP (mg/kg, ${shapPart})` }
      );

      const pdpFeat = document.getElementById("xai-pdp-feat").value;
      const pdpRows = data.pdp.filter((r) => r.symbol === sym && r.feature === pdpFeat);
      const styles = [
        ["Primary_Ensemble", "#1b7837", null],
        ["ExtraTrees_Raw", "#3182bd", "5 4"],
        ["Huber_Log1p", "#d95f02", "2 3"],
      ];
      Charts.renderLineChart(
        document.getElementById("xai-pdp-chart"),
        styles.map(([m, col, dash]) => ({
          name: m, color: col, dash,
          points: pdpRows.filter((r) => r.model_name === m).map((r) => ({ x: r.grid_value, y: r.pdp_centered_shift_mg_kg })),
        })),
        { xLabel: `${FEATURE_LABELS[pdpFeat]} (2nd–98th pct)`, yLabel: "Centered PDP Shift (mg/kg)" }
      );

      // Intrinsic table
      const mdiDom = data.mdi.filter((r) => r.symbol === sym && r.level === "domain_grouped");
      const hbRows = data.huber_coefficients.filter((r) => r.symbol === sym);
      document.getElementById("xai-intrinsic-wrap").innerHTML = `<table>
        <thead><tr><th>Feature (Encoded / Domain)</th><th>ExtraTrees MDI (%)</th><th>Huber log1p β (±5-Fold CV SD)</th><th>Exp(β) Multiplicative Factor</th><th>Huber Scale Unit</th></tr></thead>
        <tbody>
          ${hbRows.map((h) => {
            const mMatch = mdiDom.find((m) => m.feature === h.feature_clean);
            const mdiStr = mMatch ? `${fmt(mMatch.mdi_pct, 2)}%` : "Included in Region Cluster";
            return `<tr><td><code>${h.feature_clean}</code></td><td>${mdiStr}</td><td>${h.beta_log1p_full_dev >= 0 ? "+" : ""}${fmt(h.beta_log1p_full_dev, 4)} (±${fmt(h.beta_cv5_sd, 4)})</td><td>${fmt(h.mult_factor_exp_beta, 3)}×</td><td>${h.effect_unit}</td></tr>`;
          }).join("")}
        </tbody>
      </table>`;
    }

    document.getElementById("xai-metal").addEventListener("change", () => { updateXai(); populateSamples(); drawIndividualWaterfall(); });
    document.getElementById("xai-model").addEventListener("change", updateXai);
    document.getElementById("xai-part").addEventListener("change", updateXai);
    document.getElementById("xai-pdp-feat").addEventListener("change", updateXai);
    document.getElementById("xai-ind-part").addEventListener("change", () => { populateSamples(); drawIndividualWaterfall(); });
    document.getElementById("xai-ind-sample").addEventListener("change", drawIndividualWaterfall);

    if (!cache.eda) apiGet("/api/eda").then((e) => { cache.eda = e; drawIndividualWaterfall(); }).catch(() => {});
    updateXai();
    populateSamples();
    drawIndividualWaterfall();
  }

  // -------------------------------------------------------------------------
  // Module 7: Final Prediction
  // -------------------------------------------------------------------------
  async function renderPrediction() {
    const el = document.getElementById("tab-prediction");
    el.innerHTML = "<div class='card'>Loading frozen Stage 14 prediction models...</div>";
    const schema = (cache.predSchema = await apiGet("/api/predict/schema"));

    el.innerHTML = `
      <div class="notice danger">
        <strong>Scientific &amp; Regulatory Disclaimer:</strong> Outputs generated here are <strong>statistical model predictions</strong> from the frozen Stage 14 ensemble (<code>Primary_Ens_TreeLinearPair_FE1b</code>), <strong>NOT actual laboratory ICP-MS / AAS measurements</strong>. Predictions are calibrated only for the 5 Tamil Nadu study clusters, cannot foresee localized point-source effluent plumes, and Arsenic (As) remains non-predictable near baseline (Test R² = 0.0168).
      </div>

      <div class="card">
        <h3>Enter Soil Physicochemical Parameters &amp; Region Context</h3>
        <div class="controls-row">
          <div class="field" style="flex:1;">
            <label for="pred-preset">Load Regional Median Preset (from train_dev)</label>
            <select id="pred-preset">${schema.presets.map((p, i) => `<option value="${i}">${p.label}</option>`).join("")}</select>
          </div>
          <button id="pred-load-preset" class="btn btn-secondary" type="button">Apply Preset</button>
        </div>

        <div class="controls-row">
          <div class="field"><label for="p-region">Region Cluster</label><select id="p-region">${schema.regions.map((r) => `<option value="${r}">${r}</option>`).join("")}</select></div>
          <div class="field"><label for="p-landuse">Land Use (Schema Context)</label><select id="p-landuse">${schema.land_uses.map((l) => `<option value="${l}">${l}</option>`).join("")}</select></div>
          <div class="field"><label for="p-ph">Soil pH (3.5–10.5)</label><input id="p-ph" type="number" step="0.01" /></div>
          <div class="field"><label for="p-ec">Soil EC dS/m (0–10)</label><input id="p-ec" type="number" step="0.01" /></div>
          <div class="field"><label for="p-soc">SOC % (0–10)</label><input id="p-soc" type="number" step="0.01" /></div>
        </div>
        <div class="controls-row">
          <div class="field"><label for="p-clay">Clay % (0–100)</label><input id="p-clay" type="number" step="0.1" /></div>
          <div class="field"><label for="p-silt">Silt % (0–100)</label><input id="p-silt" type="number" step="0.1" /></div>
          <div class="field"><label for="p-sand">Sand % (0–100)</label><input id="p-sand" type="number" step="0.1" /></div>
          <div class="field" style="min-width:210px;">
            <label>Compositional Closure Check</label>
            <div id="p-tex-sum" class="pill pill-ok">Clay + Silt + Sand = 100.0%</div>
          </div>
          <div class="field" style="min-width:210px;">
            <label for="p-autonorm">Texture Handling</label>
            <select id="p-autonorm"><option value="false">Strict (Require Sum = 100% ± 0.5%)</option><option value="true">Auto-Normalize Texture to 100%</option></select>
          </div>
        </div>
        <div class="controls-row" style="margin-bottom:0;">
          <button id="pred-submit" class="btn btn-primary" type="button">Predict Concentrations &amp; Compute Live SHAP</button>
          <span id="pred-status" class="subtitle"></span>
        </div>
      </div>

      <div id="pred-output"></div>
    `;

    function applyPreset(idx) {
      const v = schema.presets[idx].values;
      document.getElementById("p-region").value = v.region_cluster;
      document.getElementById("p-landuse").value = v.land_use;
      document.getElementById("p-ph").value = v.soil_ph;
      document.getElementById("p-ec").value = v.soil_ec_dSm;
      document.getElementById("p-soc").value = v.soc_pct;
      document.getElementById("p-clay").value = v.clay_pct;
      document.getElementById("p-silt").value = v.silt_pct;
      document.getElementById("p-sand").value = v.sand_pct;
      updateTexBadge();
    }

    function updateTexBadge() {
      const sum = Number(document.getElementById("p-clay").value || 0) + Number(document.getElementById("p-silt").value || 0) + Number(document.getElementById("p-sand").value || 0);
      const badge = document.getElementById("p-tex-sum");
      badge.textContent = `Clay + Silt + Sand = ${sum.toFixed(2)}%`;
      badge.className = `pill ${Math.abs(sum - 100) <= 0.5 ? "pill-ok" : "pill-warn"}`;
    }

    ["p-clay", "p-silt", "p-sand"].forEach((id) => document.getElementById(id).addEventListener("input", updateTexBadge));
    document.getElementById("pred-load-preset").addEventListener("click", () => applyPreset(Number(document.getElementById("pred-preset").value)));

    document.getElementById("pred-submit").addEventListener("click", async () => {
      const btn = document.getElementById("pred-submit");
      const status = document.getElementById("pred-status");
      const outEl = document.getElementById("pred-output");
      btn.disabled = true;
      status.textContent = "Running frozen models & exact 128-coalition SHAP...";
      try {
        const resp = await apiPost("/api/predict", {
          region_cluster: document.getElementById("p-region").value,
          land_use: document.getElementById("p-landuse").value,
          soil_ph: document.getElementById("p-ph").value,
          soil_ec_dSm: document.getElementById("p-ec").value,
          soc_pct: document.getElementById("p-soc").value,
          clay_pct: document.getElementById("p-clay").value,
          silt_pct: document.getElementById("p-silt").value,
          sand_pct: document.getElementById("p-sand").value,
          auto_normalize_texture: document.getElementById("p-autonorm").value === "true",
        });
        status.textContent = "Prediction & live SHAP complete.";
        const warnHtml = resp.warnings.length
          ? `<div class="notice warn">${resp.warnings.map((w) => `<div>• ${w}</div>`).join("")}</div>`
          : "";

        outEl.innerHTML = `
          ${warnHtml}
          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
              <h3 style="margin:0;">Predicted Heavy Metal Concentrations (Model Estimate — Not Lab Assay)</h3>
              <span class="pill pill-danger">MODEL PREDICTION ONLY</span>
            </div>
            <p class="card-desc">${resp.disclaimer}</p>
            <div class="pred-grid">
              ${resp.predictions.map((p) => `
                <div class="pred-card ${p.predictability_flag !== "PREDICTIVE" ? "non-pred" : ""}">
                  <div class="pred-metal-hdr">
                    <strong>${p.symbol} (${p.name})</strong>
                    <span class="pill ${p.predictability_flag === "PREDICTIVE" ? "pill-ok" : "pill-warn"}">${p.predictability_flag === "PREDICTIVE" ? "Predictive" : "Near-Baseline"}</span>
                  </div>
                  <div class="pred-val">${fmt(p.predicted_primary_mg_kg, 2)} <span style="font-size:13px;font-weight:500;">mg/kg</span></div>
                  <div class="pred-sub">ExtraTrees: ${fmt(p.predicted_extratrees_mg_kg, 2)} | Huber_Log1p: ${fmt(p.predicted_huber_log1p_mg_kg, 2)}</div>
                  <div class="pred-sub">Stage 14 Test MAE: ±${fmt(p.test_reference_metrics.test_mae, 2)} mg/kg | Test R²: ${fmt(p.test_reference_metrics.test_r2, 3)}</div>
                </div>
              `).join("")}
            </div>
          </div>

          <div class="card">
            <h3>Live Exact Interventional SHAP Explanation for This Sample</h3>
            <div class="controls-row">
              <div class="field"><label for="pred-exp-metal">Inspect Metal Explanation</label><select id="pred-exp-metal">${resp.predictions.map((p) => `<option value="${p.symbol}">${p.symbol} (${p.name})</option>`).join("")}</select></div>
            </div>
            <div id="pred-waterfall" class="chart-box"></div>
          </div>
        `;

        function drawLiveWaterfall() {
          const sym = document.getElementById("pred-exp-metal").value;
          const p = resp.predictions.find((x) => x.symbol === sym);
          Charts.renderWaterfall(
            document.getElementById("pred-waterfall"),
            p.base_value_mg_kg,
            p.contributions.map((c) => ({ label: c.label, value: c.feature === "region_cluster" ? Charts.REGION_SHORT[c.value] : c.value, phi: c.phi_primary_mg_kg })),
            p.predicted_primary_mg_kg,
            null,
            "mg/kg"
          );
        }
        document.getElementById("pred-exp-metal").addEventListener("change", drawLiveWaterfall);
        drawLiveWaterfall();
      } catch (err) {
        status.textContent = "";
        outEl.innerHTML = `<div class="notice danger"><strong>Validation Error:</strong> ${err.message}</div>`;
      } finally {
        btn.disabled = false;
      }
    });

    applyPreset(0);
  }

  // -------------------------------------------------------------------------
  // Module 8: Final Model Evaluation
  // -------------------------------------------------------------------------
  async function renderFinalEval() {
    const el = document.getElementById("tab-final_eval");
    el.innerHTML = "<div class='card'>Loading Stage 14 Final Model Evaluation...</div>";
    const data = (cache.finalEval = await apiGet("/api/final_evaluation"));

    el.innerHTML = `
      <div class="notice ok">
        <strong>Stage 14 Unseen Holdout Audit:</strong> <code>${data.config.primary_selected_model}</code> was pre-registered from Stages 7–13 Dev CV and evaluated strictly once on <code>test_holdout.csv</code> (<code>retuned_on_test = ${data.config.retuned_on_test}</code>).
      </div>

      <div class="card">
        <h3>Primary Model: Development 5-Fold CV vs. Locked Unseen 30% Test Holdout</h3>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Metal (n_test)</th><th>Dev CV R² (±SD)</th><th>Unseen Test R²</th><th>ΔR² (Test−CV)</th><th>z-score</th><th>Dev CV RMSE</th><th>Test RMSE</th><th>Dev CV MAE</th><th>Test MAE</th><th>Test MedAE</th><th>Test Spearman ρ</th><th>MAE Reduction vs Dummy</th></tr></thead>
            <tbody>
              ${data.primary_cv_vs_test.map((r) => `<tr class="${r.symbol !== "As" ? "highlight-row" : ""}">
                <td><strong>${r.symbol}</strong> (${r.n_test})</td>
                <td>${fmt(r.cv_r2_mean, 4)} ± ${fmt(r.cv_r2_std, 4)}</td>
                <td><strong>${fmt(r.test_r2, 4)}</strong></td>
                <td>${r.delta_test_minus_cv_r2 >= 0 ? "+" : ""}${fmt(r.delta_test_minus_cv_r2, 4)}</td>
                <td>${fmt(r.z_score_test_vs_cv_r2, 3)}</td>
                <td>${fmt(r.cv_rmse_mean, 2)}</td>
                <td>${fmt(r.test_rmse, 2)}</td>
                <td>${fmt(r.cv_mae_mean, 2)}</td>
                <td>${fmt(r.test_mae, 2)}</td>
                <td>${fmt(r.test_medae, 2)}</td>
                <td>${fmt(r.test_spearman_rho, 4)}</td>
                <td>${fmt(r.test_mae_reduction_vs_dummy_pct, 2)}%</td>
              </tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>Interactive Unseen Test Diagnostic Plot</h3>
          <div class="controls-row">
            <div class="field"><label for="fe-metal">Metal</label><select id="fe-metal">${METAL_ORDER.map((m) => `<option value="${m}">${m}</option>`).join("")}</select></div>
            <div class="field"><label for="fe-plot-type">Plot Mode</label><select id="fe-plot-type"><option value="avp">Actual vs. Predicted (Test)</option><option value="resid">Residuals (Obs − Pred) vs. Predicted</option></select></div>
          </div>
          <div id="fe-scatter-chart" class="chart-box"></div>
          ${regionLegendHtml()}
        </div>

        <div class="card">
          <h3>6-Metal Mean Comparison Across Pre-Registered Benchmarks</h3>
          <div class="table-wrap" style="margin-bottom:12px;">
            <table>
              <thead><tr><th>Benchmark</th><th>Dev CV R²</th><th>Unseen Test R²</th><th>Dev CV RMSE</th><th>Test RMSE</th><th>Dev CV MAE</th><th>Test MAE</th><th>Test ρ</th></tr></thead>
              <tbody>
                ${data.benchmark_6metal_summary.map((r) => `<tr class="${r.is_primary_selected ? "highlight-row" : ""}">
                  <td><strong>${r.model_key}</strong></td>
                  <td>${fmt(r.cv_r2_mean, 4)}</td><td><strong>${fmt(r.test_r2, 4)}</strong></td>
                  <td>${fmt(r.cv_rmse_mean, 2)}</td><td>${fmt(r.test_rmse, 2)}</td>
                  <td>${fmt(r.cv_mae_mean, 2)}</td><td>${fmt(r.test_mae, 2)}</td>
                  <td>${fmt(r.test_spearman_rho, 4)}</td>
                </tr>`).join("")}
              </tbody>
            </table>
          </div>
          <div id="fe-tail-box" class="subtitle"></div>
        </div>
      </div>

      <div class="card">
        <h3>Stage 14 Final Evaluation Figures</h3>
        ${renderFigureGallery(data.figures)}
      </div>
    `;
    bindFigureClicks(el);

    function drawTestPlot() {
      const sym = document.getElementById("fe-metal").value;
      const mode = document.getElementById("fe-plot-type").value;
      const rows = data.test_predictions_primary.filter((r) => r.symbol === sym);
      const ea = data.error_analysis[sym];
      document.getElementById("fe-tail-box").innerHTML = `<strong>${sym} Test Error Structure:</strong> Mean Bias = ${ea.mean_bias_obs_minus_pred >= 0 ? "+" : ""}${ea.mean_bias_obs_minus_pred} mg/kg | Top-10% Hotspot MAE (≥ ${ea.p90_threshold_mg_kg}) = <strong>${ea.top10pct_mae} mg/kg</strong> vs. Lower-90% MAE = <strong>${ea.lower90pct_mae} mg/kg</strong>.`;
      if (mode === "avp") {
        Charts.renderScatterPlot(
          document.getElementById("fe-scatter-chart"),
          rows.map((r) => ({
            x: r.y_true, y: r.y_pred, region: r.region_cluster,
            tooltip: `<strong>${r.sample_id}</strong> (${r.region_cluster})<br/>Actual: ${fmt(r.y_true, 2)}<br/>Test Pred: ${fmt(r.y_pred, 2)}`,
          })),
          { xLabel: `Observed Test ${sym} (mg/kg)`, yLabel: `Predicted Test ${sym} (mg/kg)`, equalAxes: true, diagonal1to1: true }
        );
      } else {
        Charts.renderScatterPlot(
          document.getElementById("fe-scatter-chart"),
          rows.map((r) => ({
            x: r.y_pred, y: r.y_true - r.y_pred, region: r.region_cluster,
            tooltip: `<strong>${r.sample_id}</strong> (${r.region_cluster})<br/>Pred: ${fmt(r.y_pred, 2)}<br/>Residual: ${fmt(r.y_true - r.y_pred, 2)}`,
          })),
          { xLabel: `Predicted Test ${sym} (mg/kg)`, yLabel: `Residual Obs − Pred (mg/kg)`, zeroLineY: true }
        );
      }
    }
    document.getElementById("fe-metal").addEventListener("change", drawTestPlot);
    document.getElementById("fe-plot-type").addEventListener("change", drawTestPlot);
    drawTestPlot();
  }

  // -------------------------------------------------------------------------
  // Navigation & Integrity Status
  // -------------------------------------------------------------------------
  function updateIntegrityFooter(integrity) {
    const dot = document.querySelector("#integrity-box .status-dot");
    const txt = document.getElementById("integrity-text");
    if (integrity && integrity.all_verified) {
      dot.className = "status-dot ok";
      txt.textContent = "SHA-256 Verified (No Test Leakage)";
    } else {
      dot.className = "status-dot err";
      txt.textContent = "Integrity Warning";
    }
  }

  const RENDERERS = {
    overview: renderOverview,
    eda: renderEda,
    lab: renderLab,
    comparison: renderComparison,
    ensembles: renderEnsembles,
    explainability: renderExplainability,
    prediction: renderPrediction,
    final_eval: renderFinalEval,
  };

  async function switchTab(tabId) {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
    const [title, sub] = TAB_META[tabId];
    document.getElementById("page-title").textContent = title;
    document.getElementById("page-subtitle").textContent = sub;

    if (!loadedTabs.has(tabId)) {
      try {
        await RENDERERS[tabId]();
        loadedTabs.add(tabId);
      } catch (err) {
        document.getElementById(`tab-${tabId}`).innerHTML = `<div class="notice danger"><strong>Failed to load module:</strong> ${err.message}</div>`;
      }
    }
  }

  document.getElementById("nav-list").addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-btn");
    if (btn && btn.dataset.tab) switchTab(btn.dataset.tab);
  });

  document.getElementById("modal-close").addEventListener("click", () => document.getElementById("figure-modal").close());
  document.getElementById("figure-modal").addEventListener("click", (e) => {
    if (e.target.id === "figure-modal") e.currentTarget.close();
  });

  switchTab("overview");
})();
