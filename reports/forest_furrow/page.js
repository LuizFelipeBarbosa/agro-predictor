/* Forest & Furrow — Zero-dependency interactive cartography & direct-labeled SVG charts. */

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const SVG_NS = "http://www.w3.org/2000/svg";

const fmt = {
  int: (v) => (v == null ? "—" : Math.round(v).toLocaleString("en-US")),
  signedInt: (v) => (v == null ? "—" : `${v >= 0 ? "+" : "−"}${Math.round(Math.abs(v)).toLocaleString("en-US")}`),
  k: (v) => {
    if (v == null) return "—";
    if (Math.abs(v) < 1000 && v !== 0) return String(Math.round(v));
    const sign = v < 0 ? "−" : "";
    const abs = Math.abs(v) / 1000;
    return `${sign}${abs >= 100 || Number.isInteger(abs) ? Math.round(abs) : abs.toFixed(1)}k`;
  },
  signedK: (v) => {
    if (v == null) return "—";
    const sign = v > 0 ? "+" : v < 0 ? "−" : "";
    const abs = Math.abs(v) / 1000;
    return `${sign}${abs >= 100 ? Math.round(abs) : abs.toFixed(abs >= 10 ? 0 : 1)}k`;
  },
  m: (v) => (v == null ? "—" : `${(v / 1e6).toFixed(2)}M`),
  dec: (v, d = 2) => (v == null ? "—" : Number(v).toFixed(d)),
  ratio: (v) => (v == null ? "—" : `${Number(v).toFixed(2)}×`),
};

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

function svgEl(tag, attrs = {}, text) {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== undefined) n.textContent = text;
  return n;
}

/* ------------------------------------------------------------------ label relaxation */
function relaxLabels(items, minGap, yMin, yMax) {
  const sorted = items.map((it) => ({ ...it, yAdj: it.y })).sort((a, b) => a.yAdj - b.yAdj);
  for (let pass = 0; pass < 16; pass++) {
    for (let i = 1; i < sorted.length; i++) {
      const diff = sorted[i].yAdj - sorted[i - 1].yAdj;
      if (diff < minGap) {
        const push = (minGap - diff) / 2;
        sorted[i - 1].yAdj -= push;
        sorted[i].yAdj += push;
      }
    }
    for (const it of sorted) {
      it.yAdj = Math.max(yMin, Math.min(yMax, it.yAdj));
    }
  }
  // Final top-down sweep to guarantee strict separation
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i].yAdj - sorted[i - 1].yAdj < minGap) {
      sorted[i].yAdj = sorted[i - 1].yAdj + minGap;
    }
  }
  return sorted;
}

/* ------------------------------------------------------------------ tooltip */
const Tip = {
  box: null,
  init() { this.box = $("#tooltip"); },
  show(ev, title, rows) {
    if (!this.box) return;
    this.box.replaceChildren();
    this.box.append(el("div", "th", title));
    for (const r of rows) {
      const row = el("div", "tr");
      const left = el("span");
      if (r.color) {
        const dot = el("i", "tdot");
        dot.style.background = r.color;
        left.append(dot);
      }
      left.append(document.createTextNode(r.label));
      row.append(left, el("strong", null, r.value));
      this.box.append(row);
    }
    this.box.hidden = false;
    const pad = 14;
    const w = this.box.offsetWidth || 220;
    const h = this.box.offsetHeight || 90;
    let x = ev.clientX + pad;
    let y = ev.clientY + pad;
    if (x + w > window.innerWidth - 10) x = ev.clientX - w - pad;
    if (y + h > window.innerHeight - 10) y = ev.clientY - h - pad;
    this.box.style.left = `${Math.max(8, x)}px`;
    this.box.style.top = `${Math.max(8, y)}px`;
  },
  hide() { if (this.box) this.box.hidden = true; },
};

/* ------------------------------------------------------------------ projected map overlays */
function hydrateMapOverlays(maps) {
  if (!maps) return;
  $$("[data-map-overlay]").forEach((host) => {
    const key = host.dataset.mapOverlay;
    const spec = maps[key];
    const svg = host.querySelector("svg.map-overlay");
    if (!spec || !svg) return;
    svg.setAttribute("viewBox", `0 0 ${spec.w} ${spec.h}`);
    svg.replaceChildren();
    svg.append(svgEl("path", { class: "state-borders", d: spec.d }));
    for (const lbl of spec.labels || []) {
      svg.append(svgEl("text", {
        class: "map-place",
        x: lbl.x,
        y: lbl.y,
        "text-anchor": "middle",
      }, lbl.name));
    }
  });
}

/* ------------------------------------------------------------------ curtain compare */
function initCompare(root) {
  const clip = root.querySelector(".cmp-clip");
  const line = root.querySelector(".cmp-line");
  const handle = root.querySelector(".cmp-handle");
  if (!clip || !line || !handle) return;
  let pct = 50;
  const set = (p) => {
    pct = Math.max(2, Math.min(98, p));
    clip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    line.style.left = `${pct}%`;
    handle.style.left = `${pct}%`;
    handle.setAttribute("aria-valuenow", String(Math.round(pct)));
  };
  let dragging = false;
  const move = (clientX) => {
    const r = root.getBoundingClientRect();
    if (r.width > 0) set(((clientX - r.left) / r.width) * 100);
  };
  root.addEventListener("pointerdown", (e) => {
    dragging = true;
    root.setPointerCapture(e.pointerId);
    move(e.clientX);
  });
  root.addEventListener("pointermove", (e) => { if (dragging) move(e.clientX); });
  root.addEventListener("pointerup", () => { dragging = false; });
  handle.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") { e.preventDefault(); set(pct - 4); }
    if (e.key === "ArrowRight") { e.preventDefault(); set(pct + 4); }
  });
  set(50);
}

/* ------------------------------------------------------------------ booktabs table builder */
function renderTable(host, headers, rows, htmlCols = new Set()) {
  const table = el("table");
  const thead = el("thead");
  const trH = el("tr");
  headers.forEach((h) => trH.append(el("th", null, h)));
  thead.append(trH);
  const tbody = el("tbody");
  for (const r of rows) {
    const tr = el("tr");
    r.forEach((cell, i) => {
      const td = el("td");
      if (htmlCols.has(i) && cell && typeof cell === "object") td.append(cell);
      else td.textContent = String(cell);
      tr.append(td);
    });
    tbody.append(tr);
  }
  table.append(thead, tbody);
  host.replaceChildren(table);
}

/* ------------------------------------------------------------------ direct-labeled line chart */
function drawLineChart(host, {
  series,
  xLabels,
  yMin = 0,
  yMax,
  yTicks = null,
  yFmt = fmt.k,
  yRef = null,
  xTickStep = 4,
  width = 560,
  height = 285,
  rightPad = 128,
  unit = "km²",
  annotations = [],
  valueFmt = null,
}) {
  host.replaceChildren();
  const W = width;
  const H = height;
  const m = { t: 18, r: rightPad, b: 28, l: 50 };
  const pw = W - m.l - m.r;
  const ph = H - m.t - m.b;
  const n = xLabels.length;
  const xOf = (i) => m.l + (n <= 1 ? 0 : (i / (n - 1)) * pw);
  const yOf = (v) => m.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });

  // Horizontal gridlines & Y ticks
  const ticks = yTicks || [0, 1, 2, 3, 4].map((t) => yMin + ((yMax - yMin) * t) / 4);
  for (const v of ticks) {
    const y = yOf(v);
    const isZero = Math.abs(v) < 1e-6;
    svg.append(svgEl("line", {
      class: isZero ? "zero-line" : "grid-line",
      x1: m.l,
      x2: W - m.r,
      y1: y,
      y2: y,
    }));
    svg.append(svgEl("text", {
      class: "axis-text",
      x: m.l - 8,
      y: y + 3.5,
      "text-anchor": "end",
    }, yFmt(v)));
  }

  if (yRef != null) {
    const yr = yOf(yRef);
    svg.append(svgEl("line", { class: "ref-line", x1: m.l, x2: W - m.r, y1: yr, y2: yr }));
  }

  // X ticks (avoid endpoint collision with the last regular tick)
  let lastTickIdx = 0;
  for (let i = 0; i < n; i += xTickStep) {
    lastTickIdx = i;
    svg.append(svgEl("text", {
      class: "axis-text",
      x: xOf(i),
      y: H - 6,
      "text-anchor": i === 0 ? "start" : "middle",
    }, xLabels[i]));
  }
  if ((n - 1) - lastTickIdx >= xTickStep * 0.45) {
    svg.append(svgEl("text", {
      class: "axis-text",
      x: xOf(n - 1),
      y: H - 6,
      "text-anchor": "end",
    }, xLabels[n - 1]));
  }

  // Draw paths & gather direct end-label anchors
  const labelAnchors = [];
  for (const s of series) {
    let d = "";
    let pen = false;
    let lastIdx = -1;
    s.values.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`;
      pen = true;
      lastIdx = i;
    });
    const attrs = {
      d,
      fill: "none",
      stroke: s.color,
      "stroke-width": s.width || (s.dashed ? 1.55 : 2.15),
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
    };
    if (s.dashed) attrs["stroke-dasharray"] = "4.5 3.5";
    svg.append(svgEl("path", attrs));

    if (lastIdx >= 0) {
      const lx = xOf(lastIdx);
      const ly = yOf(s.values[lastIdx]);
      svg.append(svgEl("circle", {
        cx: lx,
        cy: ly,
        r: s.dashed ? 2.4 : 3,
        fill: s.color,
      }));
      if (s.endLabel !== false) {
        labelAnchors.push({
          x: lx,
          y: ly,
          color: s.color,
          dashed: !!s.dashed,
          text: s.endLabel || s.label,
        });
      }
    }
  }

  // Relaxed direct right-edge labels (zero separate legend box!)
  const placed = relaxLabels(labelAnchors, 14, m.t + 4, m.t + ph - 2);
  const labelX = W - m.r + 8;
  for (const lb of placed) {
    if (Math.abs(lb.yAdj - lb.y) > 4 || lb.x < W - m.r - 4) {
      svg.append(svgEl("line", {
        x1: lb.x + 4,
        y1: lb.y,
        x2: labelX - 3,
        y2: lb.yAdj,
        stroke: lb.color,
        "stroke-width": 0.7,
        "stroke-opacity": 0.45,
      }));
    }
    svg.append(svgEl("text", {
      class: "direct-label",
      x: labelX,
      y: lb.yAdj + 3.5,
      fill: lb.color,
      "font-style": lb.dashed ? "italic" : "normal",
    }, lb.text));
  }

  // Inline plot annotations
  for (const a of annotations) {
    const ax = xOf(a.idx);
    const ay = yOf(a.y);
    const ty = ay + (a.dy ?? -20);
    const tx = ax + (a.dx ?? 0);
    svg.append(svgEl("line", { class: "anno-line", x1: ax, y1: ay + (a.dy < 0 ? -4 : 4), x2: ax, y2: ty + (a.dy < 0 ? 4 : -10) }));
    svg.append(svgEl("text", {
      class: "anno-text",
      x: tx,
      y: ty,
      "text-anchor": a.align || "middle",
    }, a.text));
  }

  // Hover crosshair + tooltip
  const guide = svgEl("line", {
    x1: 0,
    x2: 0,
    y1: m.t,
    y2: m.t + ph,
    stroke: cssVar("--ink-3"),
    "stroke-width": 1,
    "stroke-dasharray": "2 2",
    opacity: 0,
  });
  svg.append(guide);
  const overlay = svgEl("rect", {
    x: m.l,
    y: m.t,
    width: pw,
    height: ph,
    fill: "transparent",
    style: "cursor:crosshair",
  });
  overlay.addEventListener("pointermove", (ev) => {
    const r = svg.getBoundingClientRect();
    const relX = ((ev.clientX - r.left) / r.width) * W;
    const idx = Math.max(0, Math.min(n - 1, Math.round(((relX - m.l) / pw) * (n - 1))));
    const gx = xOf(idx);
    guide.setAttribute("x1", gx);
    guide.setAttribute("x2", gx);
    guide.setAttribute("opacity", "1");
    const rows = series
      .filter((s) => s.values[idx] != null)
      .map((s) => ({
        label: s.label,
        color: s.color,
        value: valueFmt
          ? valueFmt(s.values[idx])
          : unit === "index"
            ? fmt.dec(s.values[idx], 1)
            : `${fmt.int(s.values[idx])} ${unit}`,
      }));
    Tip.show(ev, xLabels[idx], rows);
  });
  overlay.addEventListener("pointerleave", () => { guide.setAttribute("opacity", "0"); Tip.hide(); });
  svg.append(overlay);
  host.append(svg);
}

/* ------------------------------------------------------------------ annual loss vs PRODES */
function drawAnnualLossChart(host, annual, mode, showProdes) {
  host.replaceChildren();
  const cBar = mode === "attribution" ? cssVar("--c-attr") : cssVar("--c-loss");
  const cProdes = cssVar("--c-prodes");
  const barLabel = mode === "attribution" ? "Onset-attributed" : "Confirmed loss";

  const W = 560, H = 285;
  const m = { t: 22, r: 86, b: 28, l: 48 };
  const pw = W - m.l - m.r;
  const ph = H - m.t - m.b;
  const n = annual.length;
  const vals = annual.map((r) => (mode === "attribution" ? r.attribution_km2 : r.delta_km2));
  const prodesVals = annual.map((r) => r.prodes_km2);
  const rawMax = Math.max(
    ...vals.filter((v) => v != null),
    ...(showProdes ? prodesVals.filter((v) => v != null) : [0]),
  );
  const yMax = Math.ceil(rawMax / 10000) * 10000 || 60000;
  const step = pw / n;
  const bw = Math.max(4, step * 0.66);
  const yOf = (v) => m.t + ph - (v / yMax) * ph;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  const tickCount = yMax >= 60000 ? 3 : 4;
  for (let t = 0; t <= tickCount; t++) {
    const v = (yMax * t) / tickCount;
    const y = yOf(v);
    svg.append(svgEl("line", {
      class: t === 0 ? "zero-line" : "grid-line",
      x1: m.l,
      x2: W - m.r,
      y1: y,
      y2: y,
    }));
    svg.append(svgEl("text", { class: "axis-text", x: m.l - 8, y: y + 3.5, "text-anchor": "end" }, fmt.k(v)));
  }

  annual.forEach((row, i) => {
    const cx = m.l + i * step + step / 2;
    const x = cx - bw / 2;
    const v = vals[i];
    if (v != null) {
      const y = yOf(v);
      svg.append(svgEl("rect", {
        x,
        y,
        width: bw,
        height: Math.max(1, m.t + ph - y),
        fill: cBar,
        opacity: row.partial ? "0.45" : "0.86",
      }));
    }
    if (i % 5 === 0 || i === n - 1) {
      svg.append(svgEl("text", {
        class: "axis-text",
        x: cx,
        y: H - 6,
        "text-anchor": "middle",
      }, String(row.year)));
    }
    // Full-height transparent hit target so small bars are easy to hover
    const hit = svgEl("rect", {
      x: m.l + i * step,
      y: m.t,
      width: step,
      height: ph,
      fill: "transparent",
      style: "cursor:pointer",
    });
    hit.addEventListener("pointermove", (ev) => {
      const items = [];
      if (v != null) items.push({ label: barLabel, color: cBar, value: `${fmt.int(v)} km²` });
      if (row.prodes_km2 != null) items.push({ label: "INPE PRODES", color: cProdes, value: `${fmt.int(row.prodes_km2)} km²` });
      items.push({ label: "Cumulative (Dec)", color: null, value: `${fmt.int(row.cum_km2)} km²` });
      Tip.show(ev, row.label, items);
    });
    hit.addEventListener("pointerleave", () => Tip.hide());
    svg.append(hit);
  });

  // PRODES dashed overlay + direct labels
  const direct = [];
  const lastBarIdx = vals.map((v, i) => (v != null ? i : -1)).filter((i) => i >= 0).pop();
  if (lastBarIdx != null) {
    direct.push({
      x: m.l + lastBarIdx * step + step / 2,
      y: yOf(vals[lastBarIdx]),
      color: cBar,
      dashed: false,
      text: barLabel,
    });
  }

  if (showProdes) {
    let d = "";
    let pen = false;
    let lastP = -1;
    prodesVals.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      const cx = m.l + i * step + step / 2;
      d += `${pen ? "L" : "M"}${cx.toFixed(1)},${yOf(v).toFixed(1)}`;
      pen = true;
      lastP = i;
    });
    svg.append(svgEl("path", {
      d,
      fill: "none",
      stroke: cProdes,
      "stroke-width": 1.85,
      "stroke-dasharray": "4.5 3.5",
      "pointer-events": "none",
    }));
    if (lastP >= 0) {
      const px = m.l + lastP * step + step / 2;
      const py = yOf(prodesVals[lastP]);
      svg.append(svgEl("circle", { cx: px, cy: py, r: 2.5, fill: cProdes, "pointer-events": "none" }));
      direct.push({ x: px, y: py, color: cProdes, dashed: true, text: "PRODES" });
    }
    // Annotate 2004 PRODES peak
    const i2004 = annual.findIndex((r) => r.year === 2004);
    if (i2004 >= 0 && prodesVals[i2004] != null) {
      const px = m.l + i2004 * step + step / 2;
      const py = yOf(prodesVals[i2004]);
      svg.append(svgEl("text", {
        class: "anno-text",
        x: px + 8,
        y: py - 4,
        "text-anchor": "start",
      }, "2004 PRODES peak (56.5k)"));
    }
  }

  // Annotate top drought spike on EVI bars
  const peakYr = mode === "attribution" ? 2024 : 2016;
  const iPeak = annual.findIndex((r) => r.year === peakYr);
  if (iPeak >= 0 && vals[iPeak] != null) {
    const bx = m.l + iPeak * step + step / 2;
    const by = yOf(vals[iPeak]);
    svg.append(svgEl("line", { class: "anno-line", x1: bx, y1: by - 3, x2: bx, y2: by - 14 }));
    svg.append(svgEl("text", {
      class: "anno-text",
      x: bx,
      y: by - 17,
      "text-anchor": peakYr >= 2023 ? "end" : "middle",
    }, `${peakYr} drought (${fmt.k(vals[iPeak])})`));
  }

  const placed = relaxLabels(direct, 14, m.t + 6, m.t + ph - 4);
  const lx = W - m.r + 8;
  for (const lb of placed) {
    svg.append(svgEl("text", {
      class: "direct-label",
      x: lx,
      y: lb.yAdj + 3.5,
      fill: lb.color,
      "font-style": lb.dashed ? "italic" : "normal",
    }, lb.text));
  }

  host.append(svg);
}

/* ------------------------------------------------------------------ quarterly seasonal matrix */
function drawHeatmap(host, quarters) {
  host.replaceChildren();
  const years = [...new Set(quarters.map((q) => q.year))].sort((a, b) => a - b);
  const byKey = new Map(quarters.map((q) => [`${q.year}-${q.q}`, q]));
  const maxVal = Math.max(...quarters.map((q) => q.delta_km2), 1);
  const qLabels = ["Q1 · Jan", "Q2 · Apr", "Q3 · Jul", "Q4 · Oct"];

  // Build inline scale legend
  const leg = $("#heat-legend");
  if (leg) {
    leg.replaceChildren();
    leg.append(document.createTextNode("0"));
    const sw = el("span", "heat-swatches");
    [0.08, 0.25, 0.48, 0.72, 1.0].forEach((t) => {
      const box = el("i");
      box.style.background = heatColor(t);
      sw.append(box);
    });
    leg.append(sw, document.createTextNode(`${fmt.k(maxVal)} km²`));
  }

  const W = 1020, H = 148;
  const m = { t: 8, r: 10, b: 26, l: 64 };
  const cw = (W - m.l - m.r) / years.length;
  const ch = (H - m.t - m.b) / 4;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  qLabels.forEach((lbl, r) => {
    svg.append(svgEl("text", {
      class: "axis-text",
      x: m.l - 10,
      y: m.t + r * ch + ch * 0.62,
      "text-anchor": "end",
    }, lbl));
  });

  years.forEach((yr, c) => {
    for (let q = 0; q < 4; q++) {
      const rec = byKey.get(`${yr}-${q}`);
      const val = rec ? rec.delta_km2 : null;
      const t = val == null ? null : Math.pow(val / maxVal, 0.72);
      const rect = svgEl("rect", {
        x: m.l + c * cw + 1,
        y: m.t + q * ch + 1,
        width: Math.max(2, cw - 2),
        height: Math.max(2, ch - 2),
        fill: t == null ? "#efece4" : heatColor(t),
        stroke: "transparent",
        "stroke-width": 1.2,
        style: rec ? "cursor:pointer" : "",
      });
      if (rec) {
        rect.addEventListener("pointermove", (ev) => {
          rect.setAttribute("stroke", "#181a17");
          Tip.show(ev, `${yr} · ${qLabels[q]}`, [
            { label: "Quarter ending", color: null, value: rec.month },
            { label: "Newly flagged", color: cssVar("--c-loss"), value: `${fmt.int(rec.delta_km2)} km²` },
          ]);
        });
        rect.addEventListener("pointerleave", () => {
          rect.setAttribute("stroke", "transparent");
          Tip.hide();
        });
      }
      svg.append(rect);
    }
    if (yr % 5 === 0 || yr === years[0] || yr === years[years.length - 1]) {
      svg.append(svgEl("text", {
        class: "axis-text",
        x: m.l + c * cw + cw / 2,
        y: H - 6,
        "text-anchor": "middle",
      }, String(yr)));
    }
  });
  host.append(svg);
}

function heatColor(t) {
  // Paper tint (#efece4) -> warm terracotta-rust (#b63d36)
  const clamp = Math.max(0, Math.min(1, t));
  const r = Math.round(239 + (182 - 239) * clamp);
  const g = Math.round(236 + (61 - 236) * clamp);
  const b = Math.round(228 + (54 - 228) * clamp);
  return `rgb(${r}, ${g}, ${b})`;
}

/* ------------------------------------------------------------------ 5-panel individual-scale small multiples */
function renderMultiples(crops) {
  const host = $("#multiples-grid");
  host.replaceChildren();
  const defs = [
    {
      key: "rice",
      refKey: "conab_rice",
      refLabel: "CONAB Rice",
      title: "Rice",
      color: cssVar("--c-rice"),
      note: "Dashed: CONAB all rice (r = −0.83; MapBiomas r = 0.88)",
    },
    {
      key: "coffee",
      refKey: "conab_coffee",
      refLabel: "CONAB Coffee",
      title: "Coffee",
      color: cssVar("--c-coffee"),
      note: "Volatile pre-2010 labels (3.92× CONAB; excluded from core)",
    },
    {
      key: "cotton",
      refKey: "conab_cotton",
      refLabel: "CONAB Cotton",
      title: "Cotton (standalone)",
      color: cssVar("--c-cotton"),
      note: "Sparse standalone class (0.40× CONAB; soy-cotton is under Soy)",
    },
    {
      key: "pasture",
      refKey: "mb_pasture",
      refLabel: "MapBiomas Pasture",
      title: "Pasture",
      color: cssVar("--c-pasture"),
      note: "Dashed: MapBiomas pasture (1.13× mean; peaked 2021–24)",
    },
    {
      key: "forest",
      refKey: "mb_forest",
      refLabel: "MapBiomas Forest",
      title: "Forest",
      color: cssVar("--c-forest"),
      note: `Dashed: MapBiomas forest (r = 0.94; ${fmt.signedInt(crops[crops.length - 1].forest - crops[0].forest)} km² exact)`,
    },
  ];

  for (const d of defs) {
    const vals = crops.map((r) => r[d.key]);
    const refs = crops.map((r) => r[d.refKey]);
    const allNum = [...vals, ...refs].filter((v) => v != null);
    const rawMin = Math.min(...allNum);
    const rawMax = Math.max(...allNum);
    const yMin = d.key === "forest" || d.key === "pasture" ? Math.floor((rawMin * 0.92) / 100000) * 100000 : 0;
    const yMax = Math.max(rawMax * 1.12, yMin + 1000);

    const item = el("div", "mult-item");
    const first = vals[0];
    const last = vals[vals.length - 1];
    item.append(
      el("div", "mult-title", d.title),
      el("div", "mult-stat", `${fmt.k(first)} → ${fmt.k(last)} km²`),
    );

    const W = 210, H = 96;
    const m = { t: 8, r: 8, b: 18, l: 38 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    const n = crops.length;
    const xOf = (i) => m.l + (i / (n - 1)) * pw;
    const yOf = (v) => m.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
    [yMin, yMax].forEach((tv, idx) => {
      const y = yOf(tv);
      svg.append(svgEl("line", { class: idx === 0 ? "zero-line" : "grid-line", x1: m.l, x2: W - m.r, y1: y, y2: y }));
      svg.append(svgEl("text", { class: "axis-text", x: m.l - 5, y: y + 3.5, "text-anchor": "end", "font-size": "9.5" }, fmt.k(tv)));
    });
    svg.append(svgEl("text", { class: "axis-text", x: m.l, y: H - 3, "text-anchor": "start", "font-size": "9.5" }, "01/02"));
    svg.append(svgEl("text", { class: "axis-text", x: W - m.r, y: H - 3, "text-anchor": "end", "font-size": "9.5" }, "25/26"));

    // Dashed benchmark line
    let rd = "";
    let rpen = false;
    refs.forEach((v, i) => {
      if (v == null) { rpen = false; return; }
      rd += `${rpen ? "L" : "M"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`;
      rpen = true;
    });
    if (rd) {
      svg.append(svgEl("path", {
        d: rd,
        fill: "none",
        stroke: cssVar("--c-prodes"),
        "stroke-width": 1.35,
        "stroke-dasharray": "3.5 3",
      }));
    }

    // Solid model line
    const md = vals.map((v, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join("");
    svg.append(svgEl("path", {
      d: md,
      fill: "none",
      stroke: d.color,
      "stroke-width": 1.9,
      "stroke-linejoin": "round",
    }));

    // Interactive hover overlay
    const guide = svgEl("line", { x1: 0, x2: 0, y1: m.t, y2: m.t + ph, stroke: cssVar("--ink-3"), "stroke-width": 0.9, opacity: 0 });
    svg.append(guide);
    const hit = svgEl("rect", { x: m.l, y: m.t, width: pw, height: ph, fill: "transparent", style: "cursor:crosshair" });
    hit.addEventListener("pointermove", (ev) => {
      const r = svg.getBoundingClientRect();
      const relX = ((ev.clientX - r.left) / r.width) * W;
      const idx = Math.max(0, Math.min(n - 1, Math.round(((relX - m.l) / pw) * (n - 1))));
      const gx = xOf(idx);
      guide.setAttribute("x1", gx);
      guide.setAttribute("x2", gx);
      guide.setAttribute("opacity", "1");
      const rows = [{ label: `${d.title} (model)`, color: d.color, value: `${fmt.int(vals[idx])} km²` }];
      if (refs[idx] != null) rows.push({ label: d.refLabel, color: cssVar("--c-prodes"), value: `${fmt.int(refs[idx])} km²` });
      Tip.show(ev, crops[idx].crop_year, rows);
    });
    hit.addEventListener("pointerleave", () => { guide.setAttribute("opacity", "0"); Tip.hide(); });
    svg.append(hit);

    item.append(svg, el("div", "mult-note", d.note));
    host.append(item);
  }
}

/* ------------------------------------------------------------------ 2D Benchmark Calibration Scatter */
function drawCalibrationChart(host, scorecard) {
  host.replaceChildren();
  const W = 560, H = 320;
  const m = { t: 18, r: 126, b: 38, l: 52 };
  const pw = W - m.l - m.r;
  const ph = H - m.t - m.b;

  const xMin = -1.08, xMax = 1.06;
  const yLogMin = Math.log10(0.24), yLogMax = Math.log10(4.8);
  const xOf = (r) => m.l + ((r - xMin) / (xMax - xMin)) * pw;
  const yOf = (ratio) => m.t + ph - ((Math.log10(ratio) - yLogMin) / (yLogMax - yLogMin)) * ph;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });

  // Target zone (r >= 0.88, ratio 0.82..1.22)
  const tx0 = xOf(0.88), tx1 = xOf(1.03);
  const ty0 = yOf(1.22), ty1 = yOf(0.82);
  svg.append(svgEl("rect", {
    x: tx0,
    y: ty0,
    width: tx1 - tx0,
    height: ty1 - ty0,
    fill: cssVar("--c-forest"),
    "fill-opacity": 0.09,
    stroke: cssVar("--c-forest"),
    "stroke-opacity": 0.35,
    "stroke-width": 0.8,
  }));
  svg.append(svgEl("text", {
    class: "anno-text",
    x: tx1,
    y: ty1 + 13,
    "text-anchor": "end",
    fill: cssVar("--c-forest"),
  }, "Target (r ≥ 0.9, ~1×)"));

  // Horizontal log gridlines (ratios)
  const yTicks = [0.25, 0.5, 1.0, 2.0, 4.0];
  for (const r of yTicks) {
    const y = yOf(r);
    const isOne = Math.abs(r - 1.0) < 1e-6;
    svg.append(svgEl("line", {
      class: isOne ? "zero-line" : "grid-line",
      x1: m.l,
      x2: W - m.r,
      y1: y,
      y2: y,
    }));
    svg.append(svgEl("text", { class: "axis-text", x: m.l - 8, y: y + 3.5, "text-anchor": "end" }, `${r.toFixed(r < 1 ? 2 : 1)}×`));
  }

  // Vertical correlation gridlines
  for (const xv of [-1.0, -0.5, 0, 0.5, 1.0]) {
    const x = xOf(xv);
    svg.append(svgEl("line", {
      class: xv === 0 ? "ref-line" : "grid-line",
      x1: x,
      x2: x,
      y1: m.t,
      y2: m.t + ph,
    }));
    svg.append(svgEl("text", { class: "axis-text", x, y: m.t + ph + 16, "text-anchor": "middle" }, xv === 0 ? "0" : xv.toFixed(1)));
  }
  svg.append(svgEl("text", { class: "axis-text", x: m.l + pw / 2, y: H - 4, "text-anchor": "middle" }, "Trend correlation across years (Pearson r)"));

  const verdictColor = {
    strong: cssVar("--c-forest"),
    partial: cssVar("--c-pasture"),
    weak: cssVar("--c-loss"),
  };

  // High-r cluster points get relaxed right-margin callouts with leader hairlines;
  // well-separated interior points get clean inline labels with zero collision.
  const rightCallouts = new Set([
    "Sugarcane|MapBiomas sugarcane",
    "Rice|MapBiomas rice",
    "Soy|CONAB planted",
    "Soy|MapBiomas soybean",
    "Cropland (all 5)|MapBiomas agriculture",
    "Forest|MapBiomas forest",
  ]);
  const shortNames = {
    "Soy|CONAB planted": "Soy (CONAB)",
    "Soy|MapBiomas soybean": "Soy (MapBiomas)",
    "Forest|MapBiomas forest": "Forest (MB)",
    "Cropland (all 5)|MapBiomas agriculture": "Cropland (MB)",
    "Sugarcane|MapBiomas sugarcane": "Sugarcane (MB)",
    "Sugarcane|CONAB harvested": "Sugarcane (CONAB)",
    "Rice|MapBiomas rice": "Rice (MB)",
    "Rice|CONAB all rice": "Rice (CONAB)",
    "Pasture|MapBiomas pasture": "Pasture (MB)",
    "Coffee|CONAB in production": "Coffee (CONAB)",
    "Cotton|CONAB planted": "Cotton (CONAB)",
  };
  const inlinePos = {
    "Sugarcane|CONAB harvested": { dx: -8, dy: 3.5, anchor: "end" },
    "Rice|CONAB all rice": { dx: 8, dy: 3.5, anchor: "start" },
    "Pasture|MapBiomas pasture": { dx: -8, dy: 3.5, anchor: "end" },
    "Coffee|CONAB in production": { dx: 8, dy: 3.5, anchor: "start" },
    "Cotton|CONAB planted": { dx: 8, dy: 3.5, anchor: "start" },
  };

  const marginAnchors = [];
  for (const row of scorecard) {
    if (row.r == null || row.mean_ratio == null) continue;
    const key = `${row.series}|${row.reference}`;
    const cx = xOf(row.r);
    const cy = yOf(row.mean_ratio);
    const col = verdictColor[row.verdict] || cssVar("--ink");
    const short = shortNames[key] || row.series;

    if (rightCallouts.has(key)) {
      marginAnchors.push({ x: cx, y: cy, color: col, text: short });
    } else {
      const pos = inlinePos[key] || { dx: 8, dy: 3.5, anchor: "start" };
      svg.append(svgEl("text", {
        class: "anno-text",
        x: cx + pos.dx,
        y: cy + pos.dy,
        "text-anchor": pos.anchor,
        fill: col,
      }, short));
    }
  }

  // Render collision-relaxed right-margin labels with delicate leader lines
  const placed = relaxLabels(marginAnchors, 16, m.t + 10, m.t + ph - 34);
  const lx = W - m.r + 10;
  for (const lb of placed) {
    svg.append(svgEl("line", {
      x1: lb.x + 5,
      y1: lb.y,
      x2: lx - 3,
      y2: lb.yAdj,
      stroke: lb.color,
      "stroke-width": 0.75,
      "stroke-opacity": 0.5,
    }));
    svg.append(svgEl("text", {
      class: "anno-text",
      x: lx,
      y: lb.yAdj + 3.5,
      fill: lb.color,
    }, lb.text));
  }

  // Draw dots on top of leader lines
  for (const row of scorecard) {
    if (row.r == null || row.mean_ratio == null) continue;
    const cx = xOf(row.r);
    const cy = yOf(row.mean_ratio);
    const col = verdictColor[row.verdict] || cssVar("--ink");
    const dot = svgEl("circle", {
      cx,
      cy,
      r: 4.4,
      fill: col,
      stroke: cssVar("--paper"),
      "stroke-width": 1.3,
      style: "cursor:pointer",
    });
    dot.addEventListener("pointermove", (ev) => {
      Tip.show(ev, `${row.series} vs. ${row.reference}`, [
        { label: "Years", color: null, value: `${row.years[0]}–${row.years[1]} (n=${row.n})` },
        { label: "Pearson r", color: col, value: fmt.dec(row.r, 3) },
        { label: "Mean ratio", color: null, value: fmt.ratio(row.mean_ratio) },
        { label: "Median ratio", color: null, value: fmt.ratio(row.median_ratio) },
      ]);
    });
    dot.addEventListener("pointerleave", () => Tip.hide());
    svg.append(dot);
  }

  host.append(svg);
}

/* ------------------------------------------------------------------ Mato Grosso Soy Trajectory */
function drawMtSoyChart(host, mtRows) {
  host.replaceChildren();
  const W = 560, H = 320;
  const m = { t: 18, r: 108, b: 38, l: 50 };
  const pw = W - m.l - m.r;
  const ph = H - m.t - m.b;

  const minY = 2001.2, maxY = 2026.5;
  const yMax = 160000;
  const xOf = (yr) => m.l + ((yr - minY) / (maxY - minY)) * pw;
  const yOf = (v) => m.t + ph - (v / yMax) * ph;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  for (let v = 0; v <= yMax; v += 40000) {
    const y = yOf(v);
    svg.append(svgEl("line", { class: v === 0 ? "zero-line" : "grid-line", x1: m.l, x2: W - m.r, y1: y, y2: y }));
    svg.append(svgEl("text", { class: "axis-text", x: m.l - 8, y: y + 3.5, "text-anchor": "end" }, fmt.k(v)));
  }
  for (const yr of [2002, 2008, 2012, 2015, 2020, 2026]) {
    svg.append(svgEl("text", { class: "axis-text", x: xOf(yr), y: m.t + ph + 16, "text-anchor": "middle" }, String(yr)));
  }

  const series = [
    { key: "model_km2", label: "MT Model Soy", color: cssVar("--c-soy"), dashed: false },
    { key: "conab_km2", label: "CONAB MT", color: cssVar("--c-prodes"), dashed: true },
    { key: "mapbiomas_km2", label: "MapBiomas MT", color: cssVar("--c-forest"), dashed: true },
  ];

  const anchors = [];
  for (const s of series) {
    const pts = mtRows.filter((r) => r[s.key] != null);
    const d = pts.map((r, i) => `${i === 0 ? "M" : "L"}${xOf(r.year).toFixed(1)},${yOf(r[s.key]).toFixed(1)}`).join("");
    const attrs = { d, fill: "none", stroke: s.color, "stroke-width": s.dashed ? 1.65 : 2.2 };
    if (s.dashed) attrs["stroke-dasharray"] = "4.5 3.5";
    svg.append(svgEl("path", attrs));

    for (const r of pts) {
      svg.append(svgEl("circle", { cx: xOf(r.year), cy: yOf(r[s.key]), r: s.dashed ? 2.5 : 3.4, fill: s.color }));
    }
    const last = pts[pts.length - 1];
    if (last) {
      anchors.push({ x: xOf(last.year), y: yOf(last[s.key]), color: s.color, dashed: s.dashed, text: s.label });
    }
  }

  const placed = relaxLabels(anchors, 14, m.t + 6, m.t + ph - 4);
  const lx = W - m.r + 8;
  for (const lb of placed) {
    if (lb.x < W - m.r - 4 || Math.abs(lb.yAdj - lb.y) > 4) {
      svg.append(svgEl("line", { x1: lb.x + 4, y1: lb.y, x2: lx - 3, y2: lb.yAdj, stroke: lb.color, "stroke-width": 0.7, "stroke-opacity": 0.45 }));
    }
    svg.append(svgEl("text", { class: "direct-label", x: lx, y: lb.yAdj + 3.5, fill: lb.color, "font-style": lb.dashed ? "italic" : "normal" }, lb.text));
  }

  // Hover bands per verified year
  for (const r of mtRows) {
    const cx = xOf(r.year);
    const hit = svgEl("rect", { x: cx - 14, y: m.t, width: 28, height: ph, fill: "transparent", style: "cursor:pointer" });
    hit.addEventListener("pointermove", (ev) => {
      const items = [{ label: "MT Model Soy", color: cssVar("--c-soy"), value: `${fmt.int(r.model_km2)} km²` }];
      if (r.conab_km2 != null) items.push({ label: `CONAB (${fmt.ratio(r.ratio_conab)})`, color: cssVar("--c-prodes"), value: `${fmt.int(r.conab_km2)} km²` });
      if (r.mapbiomas_km2 != null) items.push({ label: `MapBiomas (${fmt.ratio(r.ratio_mapbiomas)})`, color: cssVar("--c-forest"), value: `${fmt.int(r.mapbiomas_km2)} km²` });
      Tip.show(ev, `Mato Grosso · ${r.crop_year}`, items);
    });
    hit.addEventListener("pointerleave", () => Tip.hide());
    svg.append(hit);
  }

  host.append(svg);
}

/* ------------------------------------------------------------------ Unified Crop Atlas */
function initAtlas(crops, v4CropBar) {
  const img = $("#tl-img");
  const yrBadge = $("#tl-year");
  const modeLbl = $("#atlas-mode-label");
  const range = $("#tl-range");
  const playBtn = $("#tl-play");
  const tlCtrls = $("#tl-controls");
  const barsHost = $("#atlas-bars");
  const legend = $("#map-legend");
  const scrubView = $("#atlas-scrub-view");
  const compareView = $("#cmp-crop");
  const filmstrip = $("#crop-filmstrip");

  const legendItems = [
    ["Forest", "#24523a"],
    ["Cerrado", "#cfd6c1"],
    ["Pasture", "#e6d8a8"],
    ["Soy systems", "#c45d26"],
    ["Sugarcane", "#8b3a62"],
    ["Rice", "#485f8f"],
    ["Water", "#6b8d9e"],
    ["Wetland", "#8eaab2"],
  ];
  legend.replaceChildren();
  for (const [lbl, col] of legendItems) {
    const sp = el("span");
    const sw = el("i"); sw.style.background = col;
    sp.append(sw, document.createTextNode(lbl));
    legend.append(sp);
  }

  const barSpecs = [
    { key: "forest", label: "Forest", color: "#24523a", max: 4300000 },
    { key: "pasture", label: "Pasture", color: "#a8882e", max: 4300000 },
    { key: "cerrado", label: "Cerrado", color: "#8fa17c", max: 4300000 },
    { key: "soy", label: "Soy systems", color: "#c45d26", max: 4300000 },
    { key: "sugarcane", label: "Sugarcane", color: "#8b3a62", max: 4300000 },
    { key: "rice", label: "Rice", color: "#485f8f", max: 4300000 },
  ];

  let idx = crops.length - 1;
  let timer = 0;
  let atlasMode = "scrub";

  const stopPlay = () => {
    if (timer) {
      clearInterval(timer);
      timer = 0;
      playBtn.textContent = "Play";
    }
  };

  // Build 4-era clickable filmstrip (2001/02, 2009/10, 2017/18, 2025/26)
  const filmYears = [2002, 2010, 2018, 2026];
  const filmBtns = new Map();
  filmstrip.replaceChildren();
  for (const fy of filmYears) {
    const fIdx = crops.findIndex((r) => r.year === fy);
    if (fIdx < 0) continue;
    const row = crops[fIdx];
    const btn = el("button", "film-btn");
    btn.type = "button";
    const fImg = el("img");
    fImg.src = `assets/crop_${row.year}.webp`;
    fImg.alt = `Brazil land-use snapshot ${row.crop_year}`;
    btn.append(
      fImg,
      el("span", "film-yr", row.crop_year),
      el("span", "film-stat", `Soy ${fmt.k(row.soy)} · Forest ${fmt.m(row.forest)} km²`),
    );
    btn.addEventListener("click", () => {
      if (atlasMode !== "scrub") setAtlasMode("scrub");
      stopPlay();
      update(fIdx);
    });
    filmstrip.append(btn);
    filmBtns.set(fIdx, btn);
  }

  function renderBars(row, compareFirst = null) {
    barsHost.replaceChildren();
    for (const b of barSpecs) {
      const val = row[b.key];
      const item = el("div", "abar-row");
      const head = el("div", "abar-head");
      const name = el("span", "abar-name");
      const sw = el("i"); sw.style.background = b.color;
      name.append(sw, document.createTextNode(b.label));
      let valText = `${fmt.int(val)} km²`;
      if (compareFirst) {
        const diff = val - compareFirst[b.key];
        valText = `${fmt.signedK(diff)} km² (${fmt.k(val)})`;
      }
      head.append(name, el("span", "abar-val", valText));
      const track = el("div", "abar-track");
      const fill = el("div", "abar-fill");
      fill.style.background = b.color;
      fill.style.width = `${Math.max(1, (val / b.max) * 100).toFixed(1)}%`;
      track.append(fill);
      item.append(head, track);
      barsHost.append(item);
    }
  }

  function update(i) {
    idx = i;
    const r = crops[i];
    range.value = String(i);
    yrBadge.textContent = r.crop_year;
    img.src = `assets/crop_${r.year}.webp`;
    img.alt = `National classified land-use map for crop year ${r.crop_year}`;
    renderBars(r, null);
    filmBtns.forEach((btn, fIdx) => {
      btn.setAttribute("aria-current", String(atlasMode === "scrub" && fIdx === i));
    });
  }

  const cmpBaseImg = compareView.querySelector(".cmp-base");
  const cmpClipImg = compareView.querySelector(".cmp-clip img");
  const cmpLeftLbl = compareView.querySelector(".cmp-label.left");
  const cmpRightLbl = compareView.querySelector(".cmp-label.right");

  function setAtlasMode(mode) {
    atlasMode = mode;
    stopPlay();
    $$("[data-atlas-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.atlasMode === mode)));
    const isCompare = mode === "compare" || mode === "compare-v4";
    scrubView.hidden = isCompare;
    compareView.hidden = !isCompare;
    tlCtrls.hidden = isCompare;
    if (mode === "compare") {
      cmpClipImg.src = "assets/crop_2002.webp";
      cmpClipImg.alt = "National classified land-use map 2001/02";
      cmpBaseImg.src = "assets/crop_2026.webp";
      cmpBaseImg.alt = "National classified land-use map 2025/26";
      cmpLeftLbl.textContent = "2001/02";
      cmpRightLbl.textContent = "2025/26";
      modeLbl.textContent = "Net change";
      yrBadge.textContent = "01/02 → 25/26";
      renderBars(crops[crops.length - 1], crops[0]);
      filmBtns.forEach((btn) => btn.setAttribute("aria-current", "false"));
    } else if (mode === "compare-v4" && v4CropBar) {
      cmpClipImg.src = "assets/crop_2026.webp";
      cmpClipImg.alt = "National classified land-use map 2025/26 (baseline)";
      cmpBaseImg.src = "assets/crop_2026_v4.webp";
      cmpBaseImg.alt = "National classified land-use map 2025/26 (recipe v4, prior_tau=0.12)";
      cmpLeftLbl.textContent = "2025/26 baseline";
      cmpRightLbl.textContent = "2025/26 v4 (τ=0.12)";
      modeLbl.textContent = "Recipe v4 shift";
      yrBadge.textContent = "v1/v2 → v4";
      renderBars(v4CropBar, crops[crops.length - 1]);
      filmBtns.forEach((btn) => btn.setAttribute("aria-current", "false"));
    } else {
      modeLbl.textContent = "Crop year";
      update(idx);
    }
  }

  $$("[data-atlas-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setAtlasMode(btn.dataset.atlasMode));
  });
  range.addEventListener("input", () => { stopPlay(); update(Number(range.value)); });
  playBtn.addEventListener("click", () => {
    if (timer) { stopPlay(); return; }
    playBtn.textContent = "Pause";
    timer = setInterval(() => update((idx + 1) % crops.length), 650);
  });

  update(idx);
}

/* ------------------------------------------------------------------ navigation observer */
function initNav() {
  const links = $$(".nav a[href^='#']");
  const byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  const sections = [...byId.keys()].map((id) => document.getElementById(id)).filter(Boolean);
  if ("IntersectionObserver" in window && sections.length) {
    const obs = new IntersectionObserver(
      (entries) => {
        const vis = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (vis.length) {
          links.forEach((a) => a.classList.toggle("active", a === byId.get(vis[0].target.id)));
        }
      },
      { rootMargin: "-15% 0px -70% 0px", threshold: 0 },
    );
    sections.forEach((s) => obs.observe(s));
  }
}

/* ------------------------------------------------------------------ boot */
async function main() {
  Tip.init();
  $$(".compare").forEach(initCompare);
  $$(".text-toggle").forEach((btn) => {
    const baseText = btn.textContent;
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.target);
      const open = target.hidden;
      target.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
      btn.textContent = open ? baseText.replace(/^Show /, "Hide ") : baseText;
    });
  });

  const data = await fetch("assets/data.json").then((r) => r.json());
  const H = data.headline;

  // Projected vector borders & geographic labels on all map plates
  hydrateMapOverlays(data.maps);

  // Editorial Ledger (4 hairline-separated figures, zero cards)
  const ledger = $("#hero-ledger");
  const ledgerItems = [
    {
      val: `${fmt.int(H.masked_loss_km2)} km²`,
      lbl: "Brazil-masked persistent vegetation loss",
      sub: `2000–Jul 2026 · ${H.masked_vs_prodes.toFixed(2)}× PRODES Amazon + Cerrado`,
    },
    {
      val: `${fmt.signedInt(H.forest_delta_km2)} km²`,
      lbl: "Net national forest class change",
      sub: `2001/02 → 2025/26 (${fmt.m(H.forest_2002_km2)} to ${fmt.m(H.forest_2026_km2)} km²)`,
    },
    {
      val: `+${fmt.int(H.core_cropland_added_km2)} km²`,
      lbl: "Core cropland added (Soy, Cane, Rice)",
      sub: `${fmt.ratio(H.core_cropland_mult)} growth · All 5 crops: ${fmt.ratio(H.all_cropland_mult)}`,
    },
    {
      val: `r = ${fmt.dec(data.audit.scorecard[0].r, 3)}`,
      lbl: "National soy trend vs. CONAB planted",
      sub: `25 crop years · ${fmt.ratio(data.audit.scorecard[0].mean_ratio)} mean area ratio`,
    },
  ];
  for (const it of ledgerItems) {
    const cell = el("div", "ledger-item");
    cell.append(
      el("dd", "num", it.val),
      el("dt", null, it.lbl),
      el("span", "ledger-sub", it.sub),
    );
    ledger.append(cell);
  }

  // Sync Section III narrative straight from data.json
  const pastureDelta = H.pasture_2026_km2 - H.pasture_2002_km2;
  const p1 = $("#p-exchange-1");
  if (p1) {
    p1.innerHTML =
      `Anchoring every land-use class to zero change in 2001/02 clarifies how forest, pasture, and cropland trade places. ` +
      `Forest changes by <strong>${fmt.signedInt(H.forest_delta_km2)} km²</strong> (${fmt.int(H.forest_2002_km2)} to ${fmt.int(H.forest_2026_km2)} km²), closely echoing MapBiomas Forest (${fmt.int(H.mb_forest_delta_2002_2024_km2)} km² through 2024). ` +
      `Core cropland expands by <strong>+${fmt.int(H.core_cropland_added_km2)} km²</strong> (${fmt.ratio(H.core_cropland_mult)}), ` +
      `while pasture acts as the buffer—peaking +218k km² in 2021–2024 before settling at ${fmt.signedK(pastureDelta)} km² as crops absorb older grazing land.`;
  }
  const p2 = $("#p-exchange-2");
  if (p2) {
    const prodesMbRatio = (H.prodes_total_km2 / H.mb_agri_added_2002_2024_km2).toFixed(2);
    p2.textContent =
      `Any single “loss-to-crop ratio” depends heavily on the denominator: Brazil-masked EVI loss (${fmt.k(H.masked_loss_km2)} km²) equals ${H.ratio_masked_to_core.toFixed(2)} km² per km² of newly mapped core cropland, ` +
      `whereas INPE PRODES (${fmt.k(H.prodes_total_km2)} km²) equals ${H.ratio_prodes_to_core.toFixed(2)} km² per km² of core cropland—and ${prodesMbRatio}× MapBiomas’s more conservative +${fmt.k(H.mb_agri_added_2002_2024_km2)} km² agriculture gain.`;
  }

  // Booktabs tables
  renderTable(
    $("#tbl-loss"),
    ["Year", "Newly flagged (Dec–Dec) km²", "Cumulative (Dec) km²", "Onset-attributed km²", "INPE PRODES km²"],
    [
      ["2000 (Aug–Dec base)", fmt.int(H.loss_2000_base_km2), fmt.int(H.loss_2000_base_km2), "—", "—"],
      ...data.loss.annual.map((r) => [r.label, fmt.int(r.delta_km2), fmt.int(r.cum_km2), fmt.int(r.attribution_km2), fmt.int(r.prodes_km2)]),
    ],
  );
  renderTable(
    $("#tbl-crops"),
    ["Crop year", "Soy km²", "CONAB Soy km²", "Sugarcane km²", "Rice km²", "Cotton km²", "Coffee km²"],
    data.crops.map((r) => [r.crop_year, fmt.int(r.soy), fmt.int(r.conab_soy), fmt.int(r.sugarcane), fmt.int(r.rice), fmt.int(r.cotton), fmt.int(r.coffee)]),
  );
  renderTable(
    $("#tbl-exchange"),
    ["Crop year", "Core Cropland km²", "All-5 Cropland km²", "MapBiomas Agri km²", "Pasture km²", "Forest km²"],
    data.crops.map((r) => [r.crop_year, fmt.int(r.core_cropland), fmt.int(r.all_cropland), fmt.int(r.mb_agriculture), fmt.int(r.pasture), fmt.int(r.forest)]),
  );
  renderTable(
    $("#tbl-audit"),
    ["Series", "Reference", "Years", "r", "Mean ratio", "Verdict"],
    data.audit.scorecard.map((r) => {
      const vCell = el("span", `verdict-cell ${r.verdict}`);
      vCell.append(el("i", "verdict-dot"), document.createTextNode(r.verdict[0].toUpperCase() + r.verdict.slice(1)));
      return [
        r.series,
        r.reference,
        r.years.length ? `${r.years[0]}–${r.years[1]}` : "—",
        fmt.dec(r.r, 3),
        fmt.ratio(r.mean_ratio),
        vCell,
      ];
    }),
    new Set([5]),
  );
  renderTable(
    $("#tbl-mt"),
    ["Crop year", "Model km²", "CONAB", "÷ CONAB", "MapBiomas", "÷ MB"],
    data.audit.mt_soy.map((r) => [
      r.crop_year,
      fmt.int(r.model_km2),
      fmt.int(r.conab_km2),
      fmt.ratio(r.ratio_conab),
      fmt.int(r.mapbiomas_km2),
      fmt.ratio(r.ratio_mapbiomas),
    ]),
  );
  if (data.audit.v4_national && data.audit.v4_national.length) {
    renderTable(
      $("#tbl-v4-national"),
      ["Class (27 UFs)", "Old 2026 (×)", "v4 2026 (×)", "Delta km²", "Reference"],
      data.audit.v4_national.map((r) => [
        r.class,
        `${fmt.int(r.old_km2)} (${fmt.ratio(r.old_ratio)})`,
        `${fmt.int(r.v4_km2)} (${fmt.ratio(r.v4_ratio)})`,
        fmt.signedInt(r.delta_km2),
        `${fmt.int(r.ref_km2)} · ${r.ref_source}`,
      ]),
    );
  }
  if (data.audit.v4_olofsson && data.audit.v4_olofsson.length) {
    renderTable(
      $("#tbl-v4-olofsson"),
      ["State", "Sample OA (v6 → v8)", "Area-Wt OA (±SE)", "Kappa (v6 → v8)", "n"],
      data.audit.v4_olofsson.map((r) => [
        r.uf,
        `${(r.v6_oa * 100).toFixed(1)}% → ${(r.v8_oa * 100).toFixed(1)}%`,
        r.v8_aw_oa == null ? "—" : `${(r.v8_aw_oa * 100).toFixed(1)}% (±${((r.v8_aw_se || 0) * 100).toFixed(1)}%)`,
        `${fmt.dec(r.v6_kappa, 3)} → ${fmt.dec(r.v8_kappa, 3)}`,
        fmt.int(r.n_points),
      ]),
    );
  }

  // Interactive chart state
  let lossMode = "confirmed";
  let showProdes = true;
  let showConab = true;
  let cropDef = "core";
  let showMbAgri = true;

  function renderAllCharts() {
    // 1a. Cumulative loss (full monthly curve, crisp unshaded line + direct end value)
    const monthly = data.loss.monthly;
    const i2016 = monthly.findIndex((m) => m.m === "2016-07");
    drawLineChart($("#chart-loss-cum"), {
      series: [{
        label: "Cumulative loss (masked)",
        endLabel: `${fmt.k(H.masked_loss_km2)} km²`,
        color: cssVar("--c-loss"),
        values: monthly.map((m) => m.km2),
      }],
      xLabels: monthly.map((m) => m.m.slice(0, 4)),
      yMin: 0,
      yMax: 500000,
      yTicks: [0, 125000, 250000, 375000, 500000],
      xTickStep: 60,
      rightPad: 76,
      annotations: i2016 > 0 ? [{ idx: i2016, y: monthly[i2016].km2, text: "2016 drought surge", dy: -22, align: "end", dx: -4 }] : [],
    });
    $("#cap-loss-cum").textContent = `Reaches ${fmt.int(H.masked_loss_km2)} km² by July 2026 inside Brazil’s 27 states (0.70× PRODES Amazon + Cerrado of ${fmt.int(H.prodes_total_km2)} km²).`;

    // 1b. Annual loss vs PRODES
    drawAnnualLossChart($("#chart-loss-annual"), data.loss.annual, lossMode, showProdes);
    const rVal = lossMode === "attribution" ? H.r_attr_prodes : H.r_confirmed_prodes;
    $("#cap-loss-annual").textContent = `PRODES-year correlation r = ${fmt.dec(rVal, 2)}. Early 2000s clearing peaks in PRODES contrast with late drought bursts in the EVI detector.`;

    // 1c. Seasonal matrix
    drawHeatmap($("#chart-heatmap"), data.loss.quarters);

    // 2a. Major crops (Soy & Sugarcane) vs CONAB
    const lastCrop = data.crops[data.crops.length - 1];
    const cropSeries = [
      { label: "Soy (MODIS)", endLabel: `Soy ${fmt.k(lastCrop.soy)}`, color: cssVar("--c-soy"), values: data.crops.map((r) => r.soy) },
      { label: "Sugarcane (MODIS)", endLabel: `Cane ${fmt.k(lastCrop.sugarcane)}`, color: cssVar("--c-cane"), values: data.crops.map((r) => r.sugarcane) },
    ];
    if (showConab) {
      cropSeries.push(
        { label: "CONAB Soy", endLabel: `CONAB Soy ${fmt.k(lastCrop.conab_soy)}`, color: cssVar("--c-soy"), values: data.crops.map((r) => r.conab_soy), dashed: true },
        { label: "CONAB Sugarcane", endLabel: `CONAB Cane ${fmt.k(lastCrop.conab_sugarcane)}`, color: cssVar("--c-cane"), values: data.crops.map((r) => r.conab_sugarcane), dashed: true },
      );
    }
    drawLineChart($("#chart-crops"), {
      series: cropSeries,
      xLabels: data.crops.map((r) => r.crop_year),
      yMin: 0,
      yMax: 700000,
      yTicks: [0, 175000, 350000, 525000, 700000],
      xTickStep: 4,
      width: 980,
      height: 300,
      rightPad: 152,
    });

    // 2b. 5-panel individual-scale small multiples
    renderMultiples(data.crops);

    // 3a. Diverging Zero-Baseline Net-Change Exchange Chart (since 2001/02)
    const base = data.crops[0];
    const cropKey = cropDef === "core" ? "core_cropland" : "all_cropland";
    const cropShort = cropDef === "core" ? "Core crops" : "All-5 crops";
    const cumByYear = new Map(data.loss.annual.map((r) => [r.year, r.cum_km2]));
    const loss2002 = cumByYear.get(2002) || 0;
    const pastureDeltas = data.crops.map((r) => r.pasture - base.pasture);
    const maxPastureIdx = pastureDeltas.indexOf(Math.max(...pastureDeltas));

    const exSeries = [
      {
        label: `${cropShort} net change`,
        endLabel: `${cropShort} ${fmt.signedK(lastCrop[cropKey] - base[cropKey])}`,
        color: cropDef === "core" ? cssVar("--c-core") : cssVar("--c-all"),
        values: data.crops.map((r) => r[cropKey] - base[cropKey]),
      },
      {
        label: "Cumulative loss since 2002",
        endLabel: `EVI loss +${fmt.k(H.masked_loss_km2 - loss2002)}`,
        color: cssVar("--c-loss"),
        values: data.crops.map((r) => (cumByYear.get(r.year) ?? null) != null ? cumByYear.get(r.year) - loss2002 : null),
      },
      {
        label: "Pasture net change",
        endLabel: `Pasture ${fmt.signedK(lastCrop.pasture - base.pasture)}`,
        color: cssVar("--c-pasture"),
        values: pastureDeltas,
      },
      {
        label: "Forest net change",
        endLabel: `Forest ${fmt.signedK(lastCrop.forest - base.forest)}`,
        color: cssVar("--c-forest"),
        values: data.crops.map((r) => r.forest - base.forest),
      },
    ];
    if (showMbAgri) {
      exSeries.push(
        {
          label: "MapBiomas Agri change",
          endLabel: `MB Agri +${fmt.k(H.mb_agri_added_2002_2024_km2)}`,
          color: cssVar("--c-prodes"),
          values: data.crops.map((r) => r.mb_agriculture != null ? r.mb_agriculture - base.mb_agriculture : null),
          dashed: true,
        },
        {
          label: "MapBiomas Forest change",
          endLabel: `MB Forest ${fmt.signedK(H.mb_forest_delta_2002_2024_km2)}`,
          color: cssVar("--c-forest"),
          values: data.crops.map((r) => r.mb_forest != null ? r.mb_forest - base.mb_forest : null),
          dashed: true,
        },
      );
    }
    drawLineChart($("#chart-exchange"), {
      series: exSeries,
      xLabels: data.crops.map((r) => r.crop_year),
      yMin: -400000,
      yMax: 520000,
      yTicks: [-400000, -200000, 0, 200000, 400000],
      yFmt: (v) => (v === 0 ? "0" : fmt.signedK(v)),
      xTickStep: 6,
      height: 300,
      rightPad: 136,
      valueFmt: (v) => `${fmt.signedInt(v)} km²`,
    });
    $("#cap-exchange").textContent = cropDef === "core"
      ? `Anchored at 2001/02 = 0: core cropland adds +${fmt.int(H.core_cropland_added_km2)} km² while forest loses ${fmt.int(H.forest_delta_km2)} km². Pasture peaks at ${fmt.signedK(pastureDeltas[maxPastureIdx])} km² in 2021–24 before receding.`
      : `Anchored at 2001/02 = 0: all-5 cropland adds +${fmt.int(H.all_cropland_added_km2)} km² (lower gain due to noisy early coffee baseline). Pasture peaks at ${fmt.signedK(pastureDeltas[maxPastureIdx])} km² in 2021–24.`;

    // 3b. Indexed chart (2001/02 = 100)
    const idxCore = (lastCrop.core_cropland / base.core_cropland) * 100;
    const idxAll = (lastCrop.all_cropland / base.all_cropland) * 100;
    const idxPast = (lastCrop.pasture / base.pasture) * 100;
    const idxFor = (lastCrop.forest / base.forest) * 100;
    drawLineChart($("#chart-indexed"), {
      series: [
        { label: "Core cropland", endLabel: `Core ${Math.round(idxCore)}`, color: cssVar("--c-core"), values: data.crops.map((r) => (r.core_cropland / base.core_cropland) * 100) },
        { label: "All-5 cropland", endLabel: `All-5 ${Math.round(idxAll)}`, color: cssVar("--c-all"), values: data.crops.map((r) => (r.all_cropland / base.all_cropland) * 100), dashed: true },
        { label: "Pasture", endLabel: `Pasture ${Math.round(idxPast)}`, color: cssVar("--c-pasture"), values: data.crops.map((r) => (r.pasture / base.pasture) * 100) },
        { label: "Forest", endLabel: `Forest ${Math.round(idxFor)}`, color: cssVar("--c-forest"), values: data.crops.map((r) => (r.forest / base.forest) * 100) },
      ],
      xLabels: data.crops.map((r) => r.crop_year),
      yMin: 80,
      yMax: 230,
      yTicks: [80, 100, 140, 180, 220],
      yFmt: (v) => String(Math.round(v)),
      yRef: 100,
      xTickStep: 6,
      height: 300,
      rightPad: 102,
      unit: "index",
    });

    // 4. Audit calibration scatter + Mato Grosso soy verification
    drawCalibrationChart($("#chart-calibration"), data.audit.scorecard);
    drawMtSoyChart($("#chart-mt-soy"), data.audit.mt_soy);
  }

  // Controls
  $$("[data-loss-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      lossMode = btn.dataset.lossMode;
      $$("[data-loss-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderAllCharts();
    });
  });
  $("#toggle-prodes").addEventListener("change", (e) => { showProdes = e.target.checked; renderAllCharts(); });
  $("#toggle-conab").addEventListener("change", (e) => { showConab = e.target.checked; renderAllCharts(); });
  $$("[data-crop-def]").forEach((btn) => {
    btn.addEventListener("click", () => {
      cropDef = btn.dataset.cropDef;
      $$("[data-crop-def]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderAllCharts();
    });
  });
  $("#toggle-mb-agri").addEventListener("change", (e) => { showMbAgri = e.target.checked; renderAllCharts(); });

  initAtlas(data.crops, data.audit.v4_crop_bar);
  renderAllCharts();
  initNav();

  // Provenance colophon footer
  const f = $("#footer");
  f.append(
    el("p", null, "Imagery: MOD13Q1 v6.1 (Terra MODIS, 16-day, 250 m) via Brasil Data Cube / INPE · Training labels: MapBiomas Collection 10, year-matched · Official reference series: INPE PRODES (2000–2025), CONAB Série Histórica (1977–2026), MapBiomas Collection 10 (2000–2024), IBGE 2023."),
    el("p", null, `Built ${data.meta.built} · commit ${data.meta.commit} · generated from reports/forest_furrow/build.py.`),
  );
}

main().catch((err) => {
  console.error(err);
  document.body.prepend(el("p", null, `Failed to load report data: ${err.message}`));
});
