/* Reusable zero-dependency SVG chart library for Stage 16 Research Dashboard */

const REGION_COLORS = {
  Cauvery_Delta: "#2b8cbe",
  Chennai_Ennore: "#e34a33",
  Coimbatore_Tiruppur: "#31a354",
  Ranipet_Vellore: "#8856a7",
  Salem_Dharmapuri: "#fe9929",
};

const REGION_SHORT = {
  Cauvery_Delta: "Cauvery",
  Chennai_Ennore: "Chennai",
  Coimbatore_Tiruppur: "Coimbatore",
  Ranipet_Vellore: "Ranipet",
  Salem_Dharmapuri: "Salem",
};

const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = text;
    return node;
  }

  function showTip(evt, html) {
    const tip = document.getElementById("tooltip");
    if (!tip) return;
    tip.innerHTML = html;
    tip.classList.remove("hidden");
    const pad = 12;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + 260 > window.innerWidth) x = evt.clientX - 240;
    if (y + 110 > window.innerHeight) y = evt.clientY - 95;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function hideTip() {
    const tip = document.getElementById("tooltip");
    if (tip) tip.classList.add("hidden");
  }

  function niceTicks(minV, maxV, count = 5) {
    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) return [0, 1];
    if (Math.abs(maxV - minV) < 1e-12) return [minV - 1, minV, minV + 1];
    const span = maxV - minV;
    const rawStep = span / Math.max(count - 1, 1);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    let step = mag;
    if (norm > 5) step = 10 * mag;
    else if (norm > 2) step = 5 * mag;
    else if (norm > 1) step = 2 * mag;
    const start = Math.floor(minV / step) * step;
    const ticks = [];
    for (let v = start; v <= maxV + step * 0.5; v += step) {
      ticks.push(Number(v.toFixed(6)));
      if (ticks.length > 15) break;
    }
    return ticks;
  }

  function fmtNum(v) {
    if (!Number.isFinite(v)) return "—";
    if (Math.abs(v) >= 100) return v.toFixed(1);
    if (Math.abs(v) >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }

  function renderHistogram(container, values, opts = {}) {
    container.innerHTML = "";
    if (!values || values.length === 0) {
      container.innerHTML = "<p class='subtitle'>No values available.</p>";
      return;
    }
    const W = opts.width || 620;
    const H = opts.height || 270;
    const m = { top: 20, right: 20, bottom: 44, left: 48 };
    const pw = W - m.left - m.right;
    const ph = H - m.top - m.bottom;

    const minV = Math.min(...values);
    const maxV = Math.max(...values);
    const bins = opts.bins || 20;
    const span = Math.max(maxV - minV, 1e-6);
    const counts = new Array(bins).fill(0);
    for (const v of values) {
      const idx = Math.min(bins - 1, Math.floor(((v - minV) / span) * bins));
      counts[idx] += 1;
    }
    const maxC = Math.max(...counts, 1);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` });

    // Y grid
    for (const t of niceTicks(0, maxC, 5)) {
      const y = m.top + ph - (t / maxC) * ph;
      svg.appendChild(el("line", { x1: m.left, y1: y, x2: m.left + pw, y2: y, stroke: "#e5eaf0" }));
      svg.appendChild(el("text", { x: m.left - 6, y: y + 4, "text-anchor": "end", "font-size": 10, fill: "#5a6877" }, String(Math.round(t))));
    }

    const bw = pw / bins;
    counts.forEach((c, i) => {
      const bh = (c / maxC) * ph;
      const x = m.left + i * bw + 1;
      const y = m.top + ph - bh;
      const lo = minV + (i / bins) * span;
      const hi = minV + ((i + 1) / bins) * span;
      const rect = el("rect", {
        x, y, width: Math.max(bw - 2, 1), height: bh,
        fill: opts.color || "#0f5c6e", rx: 2, opacity: 0.88,
      });
      rect.addEventListener("mousemove", (e) => showTip(e, `<strong>[${fmtNum(lo)}, ${fmtNum(hi)}]</strong><br/>Count: ${c}`));
      rect.addEventListener("mouseleave", hideTip);
      svg.appendChild(rect);
    });

    for (const t of niceTicks(minV, maxV, 6)) {
      if (t < minV - span * 0.05 || t > maxV + span * 0.05) continue;
      const x = m.left + ((t - minV) / span) * pw;
      svg.appendChild(el("text", { x, y: m.top + ph + 16, "text-anchor": "middle", "font-size": 10, fill: "#5a6877" }, fmtNum(t)));
    }
    svg.appendChild(el("line", { x1: m.left, y1: m.top + ph, x2: m.left + pw, y2: m.top + ph, stroke: "#64748b" }));
    svg.appendChild(el("text", { x: m.left + pw / 2, y: H - 6, "text-anchor": "middle", "font-size": 11, fill: "#334155" }, opts.xLabel || "Value"));
    svg.appendChild(el("text", { x: 14, y: m.top + ph / 2, transform: `rotate(-90 14 ${m.top + ph / 2})`, "text-anchor": "middle", "font-size": 11, fill: "#334155" }, "Count"));
    container.appendChild(svg);
  }

  function renderBarChart(container, items, opts = {}) {
    container.innerHTML = "";
    if (!items || items.length === 0) {
      container.innerHTML = "<p class='subtitle'>No data available.</p>";
      return;
    }
    const horizontal = Boolean(opts.horizontal);
    const W = opts.width || 640;
    const H = opts.height || (horizontal ? Math.max(230, items.length * 30 + 60) : 290);
    const m = horizontal ? { top: 18, right: 26, bottom: 40, left: 150 } : { top: 20, right: 20, bottom: 72, left: 56 };
    const pw = W - m.left - m.right;
    const ph = H - m.top - m.bottom;

    const lows = items.map((d) => Math.min(0, d.value - (d.err || 0)));
    const highs = items.map((d) => Math.max(0, d.value + (d.err || 0)));
    let minV = Math.min(0, ...lows);
    let maxV = Math.max(0, ...highs);
    if (Math.abs(maxV - minV) < 1e-9) { minV -= 1; maxV += 1; }
    const pad = (maxV - minV) * 0.08;
    if (minV < 0) minV -= pad;
    if (maxV > 0) maxV += pad;
    const span = maxV - minV;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` });
    if (horizontal) {
      const zeroX = m.left + ((0 - minV) / span) * pw;
      for (const t of niceTicks(minV, maxV, 5)) {
        const x = m.left + ((t - minV) / span) * pw;
        if (x < m.left - 2 || x > m.left + pw + 2) continue;
        svg.appendChild(el("line", { x1: x, y1: m.top, x2: x, y2: m.top + ph, stroke: "#e5eaf0" }));
        svg.appendChild(el("text", { x, y: m.top + ph + 15, "text-anchor": "middle", "font-size": 10, fill: "#5a6877" }, fmtNum(t)));
      }
      svg.appendChild(el("line", { x1: zeroX, y1: m.top, x2: zeroX, y2: m.top + ph, stroke: "#334155", "stroke-width": 1.1 }));

      const rowH = ph / items.length;
      items.forEach((d, i) => {
        const y = m.top + i * rowH + rowH * 0.16;
        const bh = Math.max(rowH * 0.68, 6);
        const vx = m.left + ((d.value - minV) / span) * pw;
        const x0 = Math.min(zeroX, vx);
        const bw = Math.max(Math.abs(vx - zeroX), 1);
        const col = d.color || (d.value >= 0 ? (opts.posColor || "#0f5c6e") : (opts.negColor || "#c85219"));
        const rect = el("rect", { x: x0, y, width: bw, height: bh, fill: col, rx: 2, opacity: 0.9 });
        rect.addEventListener("mousemove", (e) => showTip(e, `<strong>${d.label}</strong><br/>Value: ${fmtNum(d.value)}${d.err ? ` ± ${fmtNum(d.err)}` : ""}`));
        rect.addEventListener("mouseleave", hideTip);
        svg.appendChild(rect);
        if (d.err && d.err > 0) {
          const ex1 = m.left + ((d.value - d.err - minV) / span) * pw;
          const ex2 = m.left + ((d.value + d.err - minV) / span) * pw;
          const ym = y + bh / 2;
          svg.appendChild(el("line", { x1: ex1, y1: ym, x2: ex2, y2: ym, stroke: "#17212b", "stroke-width": 1.2 }));
        }
        svg.appendChild(el("text", { x: m.left - 8, y: y + bh / 2 + 4, "text-anchor": "end", "font-size": 10.5, fill: "#17212b" }, d.label));
      });
      svg.appendChild(el("text", { x: m.left + pw / 2, y: H - 6, "text-anchor": "middle", "font-size": 11, fill: "#334155" }, opts.xLabel || ""));
    } else {
      const zeroY = m.top + ph - ((0 - minV) / span) * ph;
      for (const t of niceTicks(minV, maxV, 5)) {
        const y = m.top + ph - ((t - minV) / span) * ph;
        if (y < m.top - 2 || y > m.top + ph + 2) continue;
        svg.appendChild(el("line", { x1: m.left, y1: y, x2: m.left + pw, y2: y, stroke: "#e5eaf0" }));
        svg.appendChild(el("text", { x: m.left - 6, y: y + 4, "text-anchor": "end", "font-size": 10, fill: "#5a6877" }, fmtNum(t)));
      }
      svg.appendChild(el("line", { x1: m.left, y1: zeroY, x2: m.left + pw, y2: zeroY, stroke: "#334155", "stroke-width": 1.1 }));

      const colW = pw / items.length;
      items.forEach((d, i) => {
        const x = m.left + i * colW + colW * 0.18;
        const bw = Math.max(colW * 0.64, 6);
        const vy = m.top + ph - ((d.value - minV) / span) * ph;
        const y0 = Math.min(zeroY, vy);
        const bh = Math.max(Math.abs(vy - zeroY), 1);
        const col = d.color || (d.value >= 0 ? (opts.posColor || "#0f5c6e") : (opts.negColor || "#c85219"));
        const rect = el("rect", { x, y: y0, width: bw, height: bh, fill: col, rx: 2, opacity: 0.9 });
        rect.addEventListener("mousemove", (e) => showTip(e, `<strong>${d.label}</strong><br/>Value: ${fmtNum(d.value)}${d.err ? ` ± ${fmtNum(d.err)}` : ""}`));
        rect.addEventListener("mouseleave", hideTip);
        svg.appendChild(rect);
        if (d.err && d.err > 0) {
          const ey1 = m.top + ph - ((d.value - d.err - minV) / span) * ph;
          const ey2 = m.top + ph - ((d.value + d.err - minV) / span) * ph;
          const xm = x + bw / 2;
          svg.appendChild(el("line", { x1: xm, y1: ey1, x2: xm, y2: ey2, stroke: "#17212b", "stroke-width": 1.2 }));
        }
        const tx = x + bw / 2;
        const ty = m.top + ph + 14;
        svg.appendChild(el("text", { x: tx, y: ty, transform: `rotate(-25 ${tx} ${ty})`, "text-anchor": "end", "font-size": 10, fill: "#17212b" }, d.shortLabel || d.label));
      });
      svg.appendChild(el("text", { x: 14, y: m.top + ph / 2, transform: `rotate(-90 14 ${m.top + ph / 2})`, "text-anchor": "middle", "font-size": 11, fill: "#334155" }, opts.yLabel || ""));
    }
    container.appendChild(svg);
  }

  function renderScatterPlot(container, points, opts = {}) {
    container.innerHTML = "";
    if (!points || points.length === 0) {
      container.innerHTML = "<p class='subtitle'>No points available.</p>";
      return;
    }
    const W = opts.width || 620;
    const H = opts.height || 340;
    const m = { top: 20, right: 20, bottom: 44, left: 56 };
    const pw = W - m.left - m.right;
    const ph = H - m.top - m.bottom;

    let minX = Math.min(...points.map((p) => p.x));
    let maxX = Math.max(...points.map((p) => p.x));
    let minY = Math.min(...points.map((p) => p.y));
    let maxY = Math.max(...points.map((p) => p.y));
    if (opts.equalAxes) {
      const lo = Math.min(minX, minY);
      const hi = Math.max(maxX, maxY);
      minX = minY = lo;
      maxX = maxY = hi;
    }
    const padX = Math.max((maxX - minX) * 0.06, 1e-4);
    const padY = Math.max((maxY - minY) * 0.06, 1e-4);
    minX -= padX; maxX += padX;
    minY -= padY; maxY += padY;
    const sx = (v) => m.left + ((v - minX) / (maxX - minX)) * pw;
    const sy = (v) => m.top + ph - ((v - minY) / (maxY - minY)) * ph;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` });
    for (const t of niceTicks(minY, maxY, 5)) {
      if (t < minY || t > maxY) continue;
      const y = sy(t);
      svg.appendChild(el("line", { x1: m.left, y1: y, x2: m.left + pw, y2: y, stroke: "#e5eaf0" }));
      svg.appendChild(el("text", { x: m.left - 6, y: y + 4, "text-anchor": "end", "font-size": 10, fill: "#5a6877" }, fmtNum(t)));
    }
    for (const t of niceTicks(minX, maxX, 5)) {
      if (t < minX || t > maxX) continue;
      const x = sx(t);
      svg.appendChild(el("line", { x1: x, y1: m.top, x2: x, y2: m.top + ph, stroke: "#e5eaf0" }));
      svg.appendChild(el("text", { x, y: m.top + ph + 15, "text-anchor": "middle", "font-size": 10, fill: "#5a6877" }, fmtNum(t)));
    }

    if (opts.diagonal1to1) {
      const lo = Math.max(minX, minY);
      const hi = Math.min(maxX, maxY);
      if (hi > lo) {
        svg.appendChild(el("line", { x1: sx(lo), y1: sy(lo), x2: sx(hi), y2: sy(hi), stroke: "#17212b", "stroke-dasharray": "5 4", "stroke-width": 1.3 }));
      }
    }
    if (opts.zeroLineY && minY < 0 && maxY > 0) {
      svg.appendChild(el("line", { x1: m.left, y1: sy(0), x2: m.left + pw, y2: sy(0), stroke: "#17212b", "stroke-dasharray": "5 4", "stroke-width": 1.2 }));
    }

    for (const p of points) {
      const col = p.color || REGION_COLORS[p.region] || "#0f5c6e";
      const c = el("circle", {
        cx: sx(p.x), cy: sy(p.y), r: p.r || 4.2,
        fill: col, opacity: 0.82, stroke: "#10212b", "stroke-width": 0.4,
      });
      c.addEventListener("mousemove", (e) => showTip(e, p.tooltip || `x=${fmtNum(p.x)}, y=${fmtNum(p.y)}`));
      c.addEventListener("mouseleave", hideTip);
      svg.appendChild(c);
    }

    svg.appendChild(el("rect", { x: m.left, y: m.top, width: pw, height: ph, fill: "none", stroke: "#94a3b8" }));
    svg.appendChild(el("text", { x: m.left + pw / 2, y: H - 8, "text-anchor": "middle", "font-size": 11, fill: "#334155" }, opts.xLabel || "X"));
    svg.appendChild(el("text", { x: 14, y: m.top + ph / 2, transform: `rotate(-90 14 ${m.top + ph / 2})`, "text-anchor": "middle", "font-size": 11, fill: "#334155" }, opts.yLabel || "Y"));
    container.appendChild(svg);
  }

  function renderHeatmap(container, labels, matrix, opts = {}) {
    container.innerHTML = "";
    const n = labels.length;
    const cell = opts.cellSize || 34;
    const leftPad = opts.leftPad || 125;
    const topPad = opts.topPad || 105;
    const W = leftPad + n * cell + 20;
    const H = topPad + n * cell + 20;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` });

    function colorFor(v) {
      const clamped = Math.max(-1, Math.min(1, v));
      if (clamped >= 0) {
        const g = Math.round(255 - clamped * 165);
        const b = Math.round(255 - clamped * 185);
        return `rgb(230,${g},${b})`;
      }
      const t = -clamped;
      const r = Math.round(255 - t * 195);
      const g = Math.round(255 - t * 125);
      return `rgb(${r},${g},235)`;
    }

    for (let i = 0; i < n; i++) {
      svg.appendChild(el("text", { x: leftPad - 6, y: topPad + i * cell + cell / 2 + 4, "text-anchor": "end", "font-size": 10, fill: "#17212b" }, labels[i]));
      const cx = leftPad + i * cell + cell / 2;
      svg.appendChild(el("text", { x: cx, y: topPad - 6, transform: `rotate(-45 ${cx} ${topPad - 6})`, "text-anchor": "start", "font-size": 10, fill: "#17212b" }, labels[i]));
      for (let j = 0; j < n; j++) {
        const v = matrix[i][j];
        const rect = el("rect", {
          x: leftPad + j * cell, y: topPad + i * cell, width: cell - 1, height: cell - 1,
          fill: Number.isFinite(v) ? colorFor(v) : "#f1f5f9",
        });
        rect.addEventListener("mousemove", (e) => showTip(e, `<strong>${labels[i]}</strong> vs <strong>${labels[j]}</strong><br/>Corr: ${fmtNum(v)}`));
        rect.addEventListener("mouseleave", hideTip);
        svg.appendChild(rect);
        if (cell >= 30 && Number.isFinite(v)) {
          svg.appendChild(el("text", {
            x: leftPad + j * cell + cell / 2, y: topPad + i * cell + cell / 2 + 3.5,
            "text-anchor": "middle", "font-size": 8.5, fill: Math.abs(v) > 0.55 ? "#ffffff" : "#17212b",
            "pointer-events": "none",
          }, v.toFixed(2)));
        }
      }
    }
    container.appendChild(svg);
  }

  function renderLineChart(container, seriesList, opts = {}) {
    container.innerHTML = "";
    const allPts = seriesList.flatMap((s) => s.points);
    if (allPts.length === 0) {
      container.innerHTML = "<p class='subtitle'>No curve points available.</p>";
      return;
    }
    const W = opts.width || 620;
    const H = opts.height || 290;
    const m = { top: 20, right: 20, bottom: 44, left: 56 };
    const pw = W - m.left - m.right;
    const ph = H - m.top - m.bottom;

    const minX = Math.min(...allPts.map((p) => p.x));
    const maxX = Math.max(...allPts.map((p) => p.x));
    let minY = Math.min(...allPts.map((p) => p.y));
    let maxY = Math.max(...allPts.map((p) => p.y));
    const padY = Math.max((maxY - minY) * 0.1, 1e-4);
    minY -= padY; maxY += padY;
    const sx = (v) => m.left + ((v - minX) / Math.max(maxX - minX, 1e-9)) * pw;
    const sy = (v) => m.top + ph - ((v - minY) / Math.max(maxY - minY, 1e-9)) * ph;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` });
    for (const t of niceTicks(minY, maxY, 5)) {
      if (t < minY || t > maxY) continue;
      svg.appendChild(el("line", { x1: m.left, y1: sy(t), x2: m.left + pw, y2: sy(t), stroke: "#e5eaf0" }));
      svg.appendChild(el("text", { x: m.left - 6, y: sy(t) + 4, "text-anchor": "end", "font-size": 10, fill: "#5a6877" }, fmtNum(t)));
    }
    for (const t of niceTicks(minX, maxX, 5)) {
      svg.appendChild(el("text", { x: sx(t), y: m.top + ph + 15, "text-anchor": "middle", "font-size": 10, fill: "#5a6877" }, fmtNum(t)));
    }
    if (minY < 0 && maxY > 0) {
      svg.appendChild(el("line", { x1: m.left, y1: sy(0), x2: m.left + pw, y2: sy(0), stroke: "#64748b", "stroke-dasharray": "4 3" }));
    }

    for (const s of seriesList) {
      const d = s.points.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(2)},${sy(p.y).toFixed(2)}`).join(" ");
      svg.appendChild(el("path", {
        d, fill: "none", stroke: s.color, "stroke-width": 2.3,
        "stroke-dasharray": s.dash || null,
      }));
    }
    svg.appendChild(el("rect", { x: m.left, y: m.top, width: pw, height: ph, fill: "none", stroke: "#94a3b8" }));
    svg.appendChild(el("text", { x: m.left + pw / 2, y: H - 8, "text-anchor": "middle", "font-size": 11, fill: "#334155" }, opts.xLabel || ""));
    svg.appendChild(el("text", { x: 14, y: m.top + ph / 2, transform: `rotate(-90 14 ${m.top + ph / 2})`, "text-anchor": "middle", "font-size": 11, fill: "#334155" }, opts.yLabel || ""));
    container.appendChild(svg);
  }

  function renderWaterfall(container, baseVal, contribs, predVal, actualVal = null, unitLabel = "mg/kg") {
    container.innerHTML = "";
    const sorted = [...contribs].sort((a, b) => Math.abs(a.phi) - Math.abs(b.phi));
    const W = 640;
    const H = 290;
    const m = { top: 24, right: 34, bottom: 40, left: 175 };
    const pw = W - m.left - m.right;
    const ph = H - m.top - m.bottom;

    let running = baseVal;
    const bars = sorted.map((c) => {
      const start = running;
      running += c.phi;
      return { ...c, start, end: running };
    });

    const xs = [baseVal, predVal];
    if (actualVal !== null && Number.isFinite(actualVal)) xs.push(actualVal);
    bars.forEach((b) => { xs.push(b.start, b.end); });
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const span = Math.max(maxX - minX, 0.5);
    const lo = minX - span * 0.16;
    const hi = maxX + span * 0.16;
    const sx = (v) => m.left + ((v - lo) / (hi - lo)) * pw;

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` });
    for (const t of niceTicks(lo, hi, 5)) {
      if (t < lo || t > hi) continue;
      svg.appendChild(el("line", { x1: sx(t), y1: m.top, x2: sx(t), y2: m.top + ph, stroke: "#e5eaf0" }));
      svg.appendChild(el("text", { x: sx(t), y: m.top + ph + 15, "text-anchor": "middle", "font-size": 10, fill: "#5a6877" }, fmtNum(t)));
    }

    // Reference lines: Base, Pred, Actual
    svg.appendChild(el("line", { x1: sx(baseVal), y1: m.top, x2: sx(baseVal), y2: m.top + ph, stroke: "#64748b", "stroke-dasharray": "3 3", "stroke-width": 1.2 }));
    svg.appendChild(el("line", { x1: sx(predVal), y1: m.top, x2: sx(predVal), y2: m.top + ph, stroke: "#1b7837", "stroke-width": 1.7 }));
    if (actualVal !== null && Number.isFinite(actualVal)) {
      svg.appendChild(el("line", { x1: sx(actualVal), y1: m.top, x2: sx(actualVal), y2: m.top + ph, stroke: "#17212b", "stroke-dasharray": "5 3", "stroke-width": 1.5 }));
    }

    const rowH = ph / bars.length;
    bars.forEach((b, i) => {
      const y = m.top + (bars.length - 1 - i) * rowH + rowH * 0.16;
      const bh = Math.max(rowH * 0.68, 8);
      const x1 = sx(Math.min(b.start, b.end));
      const x2 = sx(Math.max(b.start, b.end));
      const rect = el("rect", {
        x: x1, y, width: Math.max(x2 - x1, 2), height: bh,
        fill: b.phi >= 0 ? "#d73027" : "#4575b4", rx: 2, opacity: 0.9,
      });
      rect.addEventListener("mousemove", (e) => showTip(e, `<strong>${b.label} = ${b.value}</strong><br/>SHAP: ${b.phi >= 0 ? "+" : ""}${fmtNum(b.phi)} ${unitLabel}`));
      rect.addEventListener("mouseleave", hideTip);
      svg.appendChild(rect);
      svg.appendChild(el("text", { x: m.left - 8, y: y + bh / 2 + 3.5, "text-anchor": "end", "font-size": 10.5, fill: "#17212b" }, `${b.label} (${b.value})`));
      const lblX = b.phi >= 0 ? x2 + 4 : x1 - 4;
      svg.appendChild(el("text", { x: lblX, y: y + bh / 2 + 3.5, "text-anchor": b.phi >= 0 ? "start" : "end", "font-size": 9.5, fill: "#334155" }, `${b.phi >= 0 ? "+" : ""}${fmtNum(b.phi)}`));
    });

    svg.appendChild(el("text", { x: m.left + pw / 2, y: H - 6, "text-anchor": "middle", "font-size": 11, fill: "#334155" }, `Concentration (${unitLabel}) — Base=${fmtNum(baseVal)} | Pred=${fmtNum(predVal)}${actualVal !== null ? ` | Actual=${fmtNum(actualVal)}` : ""}`));
    container.appendChild(svg);
  }

  return {
    REGION_COLORS,
    REGION_SHORT,
    fmtNum,
    renderHistogram,
    renderBarChart,
    renderScatterPlot,
    renderHeatmap,
    renderLineChart,
    renderWaterfall,
  };
})();
