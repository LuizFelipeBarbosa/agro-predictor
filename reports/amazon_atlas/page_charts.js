/* Chart helpers (D3 v7). Colours come from CSS tokens so both themes work. */

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const ENTITY = () => ({
  forest: css("--forest"), pasture: css("--pasture"), savanna: css("--savanna"), crop: css("--crop"),
  cleared: css("--cleared"), water: css("--water"), prodes: css("--prodes"), neutral: css("--neutral"),
  ink: css("--ink"), ink2: css("--ink-2"), ink3: css("--ink-3"), grid: css("--grid"), rule: css("--rule"), paper: css("--paper"),
});
const fmt = {
  km: (v) => (Math.abs(v) >= 1e5 ? d3.format(",.0f")(v / 1000) + "k" : d3.format(",.0f")(v)),
  int: d3.format(",.0f"),
  pct: (v, d = 0) => `${(100 * v).toFixed(d)}%`,
  r: (v) => (Number.isFinite(v) ? v.toFixed(2) : "–"),
  cy: (y) => `${y - 1}/${String(y).slice(2)}`,
};

/* ---------- render a chart at its container's width, and again when that width changes */
function live(chart, draw) {
  let lastW = 0;
  const run = () => {
    const w = Math.round(chart.getBoundingClientRect().width);
    if (!w || Math.abs(w - lastW) < 16) return;
    lastW = w;
    chart.replaceChildren();
    draw(Math.max(300, w));
  };
  run();
  new ResizeObserver(() => { clearTimeout(chart._rt); chart._rt = setTimeout(run, 140); }).observe(chart);
}

/* ---------- tooltip (one per page) */
const Tip = {
  el: null,
  init() { this.el = document.querySelector(".tooltip"); },
  show(ev, head, rows) {
    const el = this.el;
    el.replaceChildren();
    const h = document.createElement("div");
    h.className = "tt-head";
    h.textContent = head;
    el.append(h);
    for (const r of rows) {
      const row = document.createElement("div");
      row.className = "tt-row";
      const key = document.createElement("span");
      key.className = "tt-key";
      key.style.background = r.color || "transparent";
      const lab = document.createElement("span");
      lab.textContent = r.label;
      const val = document.createElement("b");
      val.textContent = r.value;
      row.append(key, lab, val);
      el.append(row);
    }
    el.hidden = false;
    const pad = 14, w = el.offsetWidth, h2 = el.offsetHeight;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > innerWidth - 8) x = ev.clientX - w - pad;
    if (y + h2 > innerHeight - 8) y = ev.clientY - h2 - pad;
    el.style.left = `${Math.max(8, x)}px`;
    el.style.top = `${Math.max(8, y)}px`;
  },
  hide() { if (this.el) this.el.hidden = true; },
};

/* ---------- figure scaffold: title, subtitle, legend, chart, table toggle, caption */
function figure(host, { title, sub, legend = [], caption, table, controls }) {
  const fig = document.createElement("figure");
  const t = document.createElement("div");
  t.className = "fig-title";
  t.textContent = title;
  fig.append(t);
  if (sub) {
    const s = document.createElement("div");
    s.className = "fig-sub";
    s.textContent = sub;
    fig.append(s);
  }
  const tools = document.createElement("div");
  tools.className = "fig-tools";
  if (legend.length) {
    const lg = document.createElement("div");
    lg.className = "leg";
    for (const l of legend) {
      const sp = document.createElement("span");
      const i = document.createElement("i");
      if (l.line) i.className = "line";
      i.style.background = l.color;
      if (l.hatch) i.style.background = `repeating-linear-gradient(135deg, ${l.color} 0 2px, transparent 2px 5px)`;
      sp.append(i, document.createTextNode(l.label));
      lg.append(sp);
    }
    tools.append(lg);
  }
  if (controls) tools.append(controls);
  fig.append(tools);
  const chart = document.createElement("div");
  chart.className = "chart";
  fig.append(chart);
  let wrap = null;
  if (table) {
    const btn = document.createElement("button");
    btn.className = "toggle-table";
    btn.type = "button";
    btn.textContent = "Show the numbers";
    wrap = document.createElement("div");
    wrap.className = "table-wrap";
    wrap.hidden = true;
    btn.addEventListener("click", () => {
      wrap.hidden = !wrap.hidden;
      btn.textContent = wrap.hidden ? "Show the numbers" : "Hide the numbers";
      if (!wrap.hidden && !wrap.firstChild) wrap.append(buildTable(typeof table === "function" ? table() : table));
    });
    tools.append(btn);
    fig.append(wrap);
  }
  if (caption) {
    const c = document.createElement("figcaption");
    c.textContent = caption;
    fig.append(c);
  }
  host.append(fig);
  return { fig, chart, setTable: (tb) => { table = tb; if (wrap) wrap.replaceChildren(); } };
}

function buildTable({ head, rows }) {
  const t = document.createElement("table");
  const th = t.createTHead().insertRow();
  for (const h of head) { const c = document.createElement("th"); c.textContent = h; th.append(c); }
  const tb = t.createTBody();
  for (const r of rows) {
    const tr = tb.insertRow();
    for (const v of r) { const td = tr.insertCell(); td.textContent = v; }
  }
  return t;
}

function svgFor(chart, w, h) {
  const svg = d3.select(chart).append("svg").attr("viewBox", `0 0 ${w} ${h}`).attr("role", "img");
  const defs = svg.append("defs");
  const pat = defs.append("pattern").attr("id", `hatch-${Math.random().toString(36).slice(2, 8)}`)
    .attr("patternUnits", "userSpaceOnUse").attr("width", 6).attr("height", 6).attr("patternTransform", "rotate(45)");
  pat.append("rect").attr("width", 6).attr("height", 6).attr("fill", "transparent");
  pat.append("line").attr("x1", 0).attr("y1", 0).attr("x2", 0).attr("y2", 6).attr("stroke", ENTITY().rule).attr("stroke-width", 2);
  svg.hatch = `url(#${pat.attr("id")})`;
  return svg;
}

function yAxis(g, y, w, ticks = 5, f = fmt.km) {
  g.append("g").attr("class", "gridline").call(d3.axisLeft(y).ticks(ticks).tickSize(-w).tickFormat(""));
  g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(ticks).tickFormat(f).tickSizeOuter(0)).call((s) => s.select(".domain").remove());
}

/* ---------- bars (one series) + lines on one axis, with crosshair tooltip */
function clockChart(chart, { years, bars, lines, hatchYears = [], annotations = [], height = 330, yLabel = "km² per year", xfmt = (y) => `${y}`, width = 760 }) {
  const W = width, H = height, m = { t: 26, r: 14, b: 30, l: 52 };
  const svg = svgFor(chart, W, H);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x = d3.scaleBand().domain(years).range([0, iw]).paddingInner(0.28);
  const maxV = d3.max([...(bars ? bars.values : []), ...lines.flatMap((l) => l.values)].filter(Number.isFinite));
  const y = d3.scaleLinear().domain([0, maxV * 1.08]).nice().range([ih, 0]);
  for (const hy of hatchYears) {
    if (!years.includes(hy)) continue;
    g.append("rect").attr("x", x(hy) - x.step() * 0.14).attr("width", x.step()).attr("y", 0).attr("height", ih).attr("fill", svg.hatch).attr("opacity", 0.7);
  }
  yAxis(g, y, iw);
  g.append("text").attr("class", "axis").attr("x", -m.l).attr("y", -12).attr("fill", ENTITY().ink3).attr("font-size", 11).text(yLabel);
  if (bars) {
    const bw = Math.min(x.bandwidth(), 24);
    g.selectAll("path.bar").data(years.map((yy, i) => [yy, bars.values[i]]).filter((d) => Number.isFinite(d[1]))).join("path")
      .attr("class", "bar").attr("fill", bars.color)
      .attr("d", ([yy, v]) => roundedBar(x(yy) + (x.bandwidth() - bw) / 2, y(v), bw, ih - y(v), 4));
  }
  for (const l of lines) {
    const pts = years.map((yy, i) => [yy, l.values[i]]).filter((d) => Number.isFinite(d[1]));
    g.append("path").attr("fill", "none").attr("stroke", l.color).attr("stroke-width", 2.2).attr("stroke-linejoin", "round")
      .attr("d", d3.line().x((d) => x(d[0]) + x.bandwidth() / 2).y((d) => y(d[1]))(pts));
    g.selectAll(null).data(pts).join("circle").attr("cx", (d) => x(d[0]) + x.bandwidth() / 2).attr("cy", (d) => y(d[1]))
      .attr("r", 3.4).attr("fill", l.color).attr("stroke", ENTITY().paper).attr("stroke-width", 1.6);
  }
  const ticks = years.filter((yy, i) => i % Math.ceil(years.length / 9) === 0 || i === years.length - 1);
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).tickValues(ticks).tickFormat(xfmt).tickSizeOuter(0));
  for (const a of annotations) {
    if (!years.includes(a.year)) continue;
    const ax = x(a.year) + x.bandwidth() / 2;
    const an = g.append("g").attr("class", "anno");
    an.append("line").attr("x1", ax).attr("x2", ax).attr("y1", -4).attr("y2", ih).attr("stroke-width", 1).attr("opacity", 0.5);
    an.append("text").attr("x", ax + 4).attr("y", -6 + (a.row || 0) * 12).text(a.label);
  }
  const cross = g.append("line").attr("y1", 0).attr("y2", ih).attr("stroke", ENTITY().ink3).attr("opacity", 0);
  g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
    .on("pointermove", (ev) => {
      const [px] = d3.pointer(ev);
      const i = Math.max(0, Math.min(years.length - 1, Math.floor(px / x.step())));
      const yy = years[i];
      cross.attr("x1", x(yy) + x.bandwidth() / 2).attr("x2", x(yy) + x.bandwidth() / 2).attr("opacity", 0.6);
      const rows = [];
      if (bars) rows.push({ label: bars.label, value: Number.isFinite(bars.values[i]) ? fmt.int(bars.values[i]) + " km²" : "–", color: bars.color });
      for (const l of lines) rows.push({ label: l.label, value: Number.isFinite(l.values[i]) ? fmt.int(l.values[i]) + " km²" : "–", color: l.color });
      Tip.show(ev, xfmt(yy), rows);
    })
    .on("pointerleave", () => { cross.attr("opacity", 0); Tip.hide(); });
  return svg;
}

function roundedBar(x, y, w, h, r) {
  if (h <= 0) return "";
  r = Math.min(r, w / 2, h);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

/* ---------- stacked area over years */
function stackedArea(chart, { years, series, height = 320, yfmt = fmt.km, yLabel = "km²", hatchYears = [], width = 760 }) {
  const W = width, H = height, m = { t: 22, r: 14, b: 30, l: 56 };
  const svg = svgFor(chart, W, H);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x = d3.scaleLinear().domain(d3.extent(years)).range([0, iw]);
  const rows = years.map((yy, i) => Object.fromEntries([["year", yy], ...series.map((s) => [s.key, s.values[i]])]));
  const stack = d3.stack().keys(series.map((s) => s.key))(rows);
  const y = d3.scaleLinear().domain([0, d3.max(stack.at(-1), (d) => d[1]) * 1.05]).nice().range([ih, 0]);
  yAxis(g, y, iw, 5, yfmt);
  g.append("text").attr("class", "axis").attr("x", -m.l).attr("y", -10).attr("fill", ENTITY().ink3).attr("font-size", 11).text(yLabel);
  const col = Object.fromEntries(series.map((s) => [s.key, s.color]));
  g.selectAll("path.layer").data(stack).join("path").attr("class", "layer").attr("fill", (d) => col[d.key]).attr("stroke", ENTITY().paper).attr("stroke-width", 1.5)
    .attr("d", d3.area().x((d) => x(d.data.year)).y0((d) => y(d[0])).y1((d) => y(d[1])).curve(d3.curveMonotoneX));
  for (const hy of hatchYears) g.append("rect").attr("x", x(hy) - iw / years.length / 2).attr("width", iw / years.length).attr("height", ih).attr("fill", svg.hatch).attr("opacity", 0.6);
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(8).tickFormat(d3.format("d")).tickSizeOuter(0));
  const cross = g.append("line").attr("y1", 0).attr("y2", ih).attr("stroke", ENTITY().ink).attr("opacity", 0);
  g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
    .on("pointermove", (ev) => {
      const [px] = d3.pointer(ev);
      const yy = Math.round(x.invert(px));
      const i = years.indexOf(Math.max(years[0], Math.min(years.at(-1), yy)));
      cross.attr("x1", x(years[i])).attr("x2", x(years[i])).attr("opacity", 0.5);
      Tip.show(ev, fmt.cy(years[i]), [...series].reverse().map((s) => ({ label: s.label, value: yfmt(s.values[i]) + (yLabel.startsWith("km") ? " km²" : ""), color: s.color })));
    })
    .on("pointerleave", () => { cross.attr("opacity", 0); Tip.hide(); });
}

/* ---------- multi-line (index) chart */
function lineChart(chart, { years, series, height = 300, yfmt = d3.format("d"), yLabel = "", baseline = null, domain = null, width = 760 }) {
  const W = width, H = height, narrow = W < 560, m = { t: 22, r: narrow ? 40 : 128, b: 30, l: 46 };
  const svg = svgFor(chart, W, H);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x = d3.scaleLinear().domain(d3.extent(years)).range([0, iw]);
  const all = series.flatMap((s) => s.values).filter(Number.isFinite);
  const y = d3.scaleLinear().domain(domain || [Math.min(0, d3.min(all)), d3.max(all) * 1.06]).nice().range([ih, 0]);
  yAxis(g, y, iw, 6, yfmt);
  if (yLabel) g.append("text").attr("class", "axis").attr("x", -m.l).attr("y", -10).attr("fill", ENTITY().ink3).attr("font-size", 11).text(yLabel);
  if (baseline !== null) g.append("line").attr("x1", 0).attr("x2", iw).attr("y1", y(baseline)).attr("y2", y(baseline)).attr("stroke", ENTITY().ink3).attr("stroke-width", 1);
  const labels = [];
  for (const s of series) {
    const pts = years.map((yy, i) => [yy, s.values[i]]).filter((d) => Number.isFinite(d[1]));
    g.append("path").attr("fill", "none").attr("stroke", s.color).attr("stroke-width", 2.2).attr("d", d3.line().x((d) => x(d[0])).y((d) => y(d[1])).curve(d3.curveMonotoneX)(pts));
    const last = pts.at(-1);
    g.append("circle").attr("cx", x(last[0])).attr("cy", y(last[1])).attr("r", 4).attr("fill", s.color).attr("stroke", ENTITY().paper).attr("stroke-width", 2);
    labels.push({ y: y(last[1]), text: narrow ? yfmt(last[1]) : `${s.label} ${yfmt(last[1])}`, x: x(last[0]) + 8 });
  }
  labels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 13) labels[i].y = labels[i - 1].y + 13;
  g.selectAll(null).data(labels).join("text").attr("x", (d) => d.x).attr("y", (d) => d.y + 4).attr("fill", ENTITY().ink2).attr("font-size", 11).text((d) => d.text);
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(8).tickFormat(d3.format("d")).tickSizeOuter(0));
  const cross = g.append("line").attr("y1", 0).attr("y2", ih).attr("stroke", ENTITY().ink).attr("opacity", 0);
  g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
    .on("pointermove", (ev) => {
      const [px] = d3.pointer(ev);
      const i = years.indexOf(Math.max(years[0], Math.min(years.at(-1), Math.round(x.invert(px)))));
      cross.attr("x1", x(years[i])).attr("x2", x(years[i])).attr("opacity", 0.5);
      Tip.show(ev, fmt.cy(years[i]), series.map((s) => ({ label: s.label, value: yfmt(s.values[i]), color: s.color })));
    })
    .on("pointerleave", () => { cross.attr("opacity", 0); Tip.hide(); });
}

/* ---------- 100% horizontal bars (one row per group) */
function shareBars(chart, { rows, cats, height, width = 760 }) {
  const W = width, rowH = 34, H = height || rows.length * (rowH + 20) + 20, m = { t: 6, r: 10, b: 6, l: W < 520 ? 96 : 120 };
  const svg = svgFor(chart, W, H);
  const iw = W - m.l - m.r;
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  rows.forEach((r, ri) => {
    const tot = cats.reduce((a, c) => a + (r.values[c.key] || 0), 0) || 1;
    const yy = ri * (rowH + 20) + 10;
    g.append("text").attr("x", -10).attr("y", yy + rowH / 2 + 4).attr("text-anchor", "end").attr("fill", ENTITY().ink).attr("font-size", 13).attr("font-weight", 600).text(r.label);
    let x0 = 0;
    for (const c of cats) {
      const v = (r.values[c.key] || 0) / tot;
      const w = v * iw;
      if (w <= 0) continue;
      const seg = g.append("rect").attr("x", x0 + 1).attr("y", yy).attr("width", Math.max(w - 2, 0.5)).attr("height", rowH).attr("rx", 3).attr("fill", c.color);
      if (w > 46) g.append("text").attr("x", x0 + 7).attr("y", yy + rowH / 2 + 4).attr("fill", c.textOn || "#fff").attr("font-size", 11.5).attr("font-weight", 600).attr("pointer-events", "none").text(fmt.pct(v));
      seg.on("pointermove", (ev) => Tip.show(ev, `${r.label}: ${c.label}`, [{ label: "share", value: fmt.pct(v, 1), color: c.color }, { label: "area", value: fmt.int(r.values[c.key] || 0) + " km²" }]))
        .on("pointerleave", () => Tip.hide());
      x0 += w;
    }
  });
}

/* ---------- histogram (columns) */
function columns(chart, { labels, values, color, height = 260, xLabel = "", yLabel = "km²", width = 760 }) {
  const W = width, H = height, m = { t: 20, r: 10, b: 40, l: 52 };
  const svg = svgFor(chart, W, H);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x = d3.scaleBand().domain(labels).range([0, iw]).paddingInner(0.25);
  const y = d3.scaleLinear().domain([0, d3.max(values) * 1.1]).nice().range([ih, 0]);
  yAxis(g, y, iw, 5);
  g.append("text").attr("class", "axis").attr("x", -m.l).attr("y", -8).attr("fill", ENTITY().ink3).attr("font-size", 11).text(yLabel);
  const bw = Math.min(x.bandwidth(), 24);
  g.selectAll(null).data(labels.map((l, i) => [l, values[i]])).join("path").attr("fill", color)
    .attr("d", ([l, v]) => roundedBar(x(l) + (x.bandwidth() - bw) / 2, y(v), bw, ih - y(v), 4))
    .on("pointermove", (ev, [l, v]) => Tip.show(ev, `${l} ${xLabel}`, [{ label: "area", value: fmt.int(v) + " km²", color }]))
    .on("pointerleave", () => Tip.hide());
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).tickSizeOuter(0).tickValues(labels.filter((l, i) => i % 2 === 0)));
  g.append("text").attr("class", "axis").attr("x", iw / 2).attr("y", ih + 34).attr("text-anchor", "middle").attr("fill", ENTITY().ink3).attr("font-size", 11).text(xLabel);
}

/* ---------- stacked columns over years */
function stackedColumns(chart, { years, series, height = 300, yLabel = "km² per year", annotations = [], width = 760 }) {
  const W = width, H = height, m = { t: 26, r: 10, b: 30, l: 52 };
  const svg = svgFor(chart, W, H);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x = d3.scaleBand().domain(years).range([0, iw]).paddingInner(0.25);
  const rows = years.map((yy, i) => Object.fromEntries([["year", yy], ...series.map((s) => [s.key, s.values[i]])]));
  const stack = d3.stack().keys(series.map((s) => s.key))(rows);
  const y = d3.scaleLinear().domain([0, d3.max(stack.at(-1), (d) => d[1]) * 1.06]).nice().range([ih, 0]);
  yAxis(g, y, iw, 5);
  g.append("text").attr("class", "axis").attr("x", -m.l).attr("y", -12).attr("fill", ENTITY().ink3).attr("font-size", 11).text(yLabel);
  const bw = Math.min(x.bandwidth(), 24);
  const col = Object.fromEntries(series.map((s) => [s.key, s.color]));
  for (const layer of stack) {
    g.selectAll(null).data(layer).join("rect").attr("x", (d) => x(d.data.year) + (x.bandwidth() - bw) / 2).attr("width", bw)
      .attr("y", (d) => y(d[1]) + 1).attr("height", (d) => Math.max(0, y(d[0]) - y(d[1]) - 1)).attr("fill", col[layer.key]);
  }
  for (const a of annotations) {
    if (!years.includes(a.year)) continue;
    const ax = x(a.year) + x.bandwidth() / 2;
    const an = g.append("g").attr("class", "anno");
    an.append("line").attr("x1", ax).attr("x2", ax).attr("y1", -4).attr("y2", ih).attr("opacity", 0.5);
    an.append("text").attr("x", ax + 4).attr("y", -8).text(a.label);
  }
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).tickValues(years.filter((yy, i) => i % 3 === 0)).tickSizeOuter(0));
  g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
    .on("pointermove", (ev) => {
      const [px] = d3.pointer(ev);
      const i = Math.max(0, Math.min(years.length - 1, Math.floor(px / x.step())));
      const tot = series.reduce((a, s) => a + (s.values[i] || 0), 0) || 1;
      Tip.show(ev, fmt.cy(years[i]), [...series].reverse().map((s) => ({ label: s.label, value: `${fmt.int(s.values[i])} km² · ${fmt.pct(s.values[i] / tot)}`, color: s.color })));
    })
    .on("pointerleave", () => Tip.hide());
}

/* ---------- alluvial: snapshot years as columns, decoded groups as nodes; links drawn as filled ribbons */
function alluvial(chart, { years, links, colors, labels, height = 420, width = 760 }) {
  const W = width, H = height, narrow = W < 560, m = { t: 26, r: narrow ? 46 : 130, b: 10, l: 6 };
  const svg = svgFor(chart, W, H);
  const used = years.map(() => new Set());
  for (const l of links) if (l.value > 0) { used[l.from].add(l.a); used[l.from + 1].add(l.b); }
  const nodes = [];
  const index = new Map();
  years.forEach((yy, yi) => [...used[yi]].sort((a, b) => a - b).forEach((grp) => { index.set(`${yi}:${grp}`, nodes.length); nodes.push({ grp, yi }); }));
  const ls = links.filter((l) => l.value > 0).map((l) => ({ source: index.get(`${l.from}:${l.a}`), target: index.get(`${l.from + 1}:${l.b}`), value: l.value, a: l.a, b: l.b, from: l.from }));
  const sankey = d3.sankey().nodeId((d) => d.index).nodeWidth(10).nodePadding(narrow ? 7 : 10).nodeSort(null).extent([[m.l, m.t], [W - m.r, H - m.b]]);
  const graph = sankey({ nodes: nodes.map((d) => ({ ...d })), links: ls.map((d) => ({ ...d })) });
  const ribbon = (d) => {
    const x0 = d.source.x1, x1 = d.target.x0, h = d.width / 2, cx = (x0 + x1) / 2;
    return `M${x0},${d.y0 - h}C${cx},${d.y0 - h} ${cx},${d.y1 - h} ${x1},${d.y1 - h}L${x1},${d.y1 + h}C${cx},${d.y1 + h} ${cx},${d.y0 + h} ${x0},${d.y0 + h}Z`;
  };
  const g = svg.append("g");
  g.append("g").selectAll("path").data(graph.links).join("path").attr("d", ribbon).attr("fill", (d) => colors[d.b])
    .attr("fill-opacity", (d) => (d.a === d.b ? 0.16 : 0.55))
    .on("pointermove", (ev, d) => Tip.show(ev, `${labels[d.a]} → ${labels[d.b]}`, [{ label: `${fmt.cy(years[d.from])} → ${fmt.cy(years[d.from + 1])}`, value: fmt.int(d.value) + " km²", color: colors[d.b] }]))
    .on("pointerleave", () => Tip.hide());
  g.append("g").selectAll("rect").data(graph.nodes).join("rect").attr("x", (d) => d.x0).attr("y", (d) => d.y0).attr("width", (d) => d.x1 - d.x0)
    .attr("height", (d) => Math.max(1, d.y1 - d.y0)).attr("fill", (d) => colors[d.grp]).attr("rx", 2);
  const last = graph.nodes.filter((d) => d.yi === years.length - 1 && d.y1 - d.y0 > 7);
  g.append("g").selectAll("text").data(last).join("text").attr("x", (d) => d.x1 + 6).attr("y", (d) => (d.y0 + d.y1) / 2 + 4)
    .attr("fill", ENTITY().ink2).attr("font-size", 11.5).text((d) => (narrow ? fmt.km(d.value) : `${labels[d.grp]} ${fmt.km(d.value)}`));
  g.append("g").selectAll("text").data(years).join("text").attr("x", (d, i) => graph.nodes.find((n) => n.yi === i)?.x0 ?? 0)
    .attr("y", 14).attr("fill", ENTITY().ink3).attr("font-size", 11).attr("text-anchor", (d, i) => (i === years.length - 1 && narrow ? "end" : "start"))
    .attr("dx", (d, i) => (i === years.length - 1 && narrow ? 10 : 0)).text((d) => fmt.cy(d));
}

/* ---------- trajectory carpet (canvas): one column per sampled pixel, one row per crop year */
function carpet(chart, { rows, colors, years }) {
  const n = rows.length, T = rows[0].t.length;
  const cw = 3, rh = 12;
  const wrap = document.createElement("div");
  wrap.className = "carpet-wrap";
  const grid = document.createElement("div");
  grid.className = "carpet-grid";
  const yl = document.createElement("div");
  yl.className = "carpet-years";
  for (let j = 0; j < T; j++) {
    const s = document.createElement("span");
    s.textContent = j % 4 === 0 || j === T - 1 ? fmt.cy(years[j]) : "";
    yl.append(s);
  }
  const canvas = document.createElement("canvas");
  canvas.width = n * cw;
  canvas.height = T * rh;
  const ctx = canvas.getContext("2d");
  rows.forEach((r, i) => {
    for (let j = 0; j < T; j++) {
      ctx.fillStyle = colors[r.t[j]];
      ctx.fillRect(i * cw, j * rh, cw, rh - 1);
    }
  });
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", `${n} sampled pixels of cleared forest, one column each, with one row per crop year`);
  grid.append(yl, canvas);
  const xl = document.createElement("div");
  xl.className = "carpet-x small";
  const a = document.createElement("span"), b = document.createElement("span");
  a.textContent = "← cleared earliest";
  b.textContent = "cleared most recently →";
  xl.append(a, b);
  wrap.append(grid, xl);
  chart.append(wrap);
  canvas.addEventListener("pointermove", (ev) => {
    const box = canvas.getBoundingClientRect();
    const i = Math.floor(((ev.clientX - box.left) / box.width) * n);
    const j = Math.floor(((ev.clientY - box.top) / box.height) * T);
    const r = rows[i];
    if (!r || j < 0 || j >= T) return;
    Tip.show(ev, `Pixel ${i + 1}${r.s ? ` · ${r.s}` : ""} · ${fmt.cy(years[j])}`, [
      { label: "label that year", value: r.names[j], color: colors[r.t[j]] },
      { label: "cleared", value: r.l ? fmt.cy(2000 + r.l) : "–" },
      { label: "fate", value: r.path },
    ]);
  });
  canvas.addEventListener("pointerleave", () => Tip.hide());
}

/* ---------- small multiple: bars (official) + line (model), own y scale */
function miniClock(host, { title, badge, years, bars, line, colorBars, colorLine, held }) {
  const div = document.createElement("div");
  div.className = "multiple";
  const head = document.createElement("div");
  head.className = "mh";
  const b = document.createElement("b");
  b.textContent = title;
  const bd = document.createElement("span");
  bd.className = `badge${held ? " held" : ""}`;
  bd.textContent = badge;
  head.append(b, bd);
  div.append(head);
  const chart = document.createElement("div");
  chart.className = "chart";
  div.append(chart);
  host.append(div);
  const W = 300, H = 150, m = { t: 8, r: 16, b: 20, l: 40 };
  const svg = svgFor(chart, W, H);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x = d3.scaleBand().domain(years).range([0, iw]).paddingInner(0.25);
  const y = d3.scaleLinear().domain([0, d3.max([...bars, ...line].filter(Number.isFinite)) * 1.1]).nice().range([ih, 0]);
  g.append("g").attr("class", "gridline").call(d3.axisLeft(y).ticks(3).tickSize(-iw).tickFormat(""));
  g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(3).tickFormat(fmt.km).tickSizeOuter(0)).call((s) => s.select(".domain").remove());
  g.selectAll(null).data(years.map((yy, i) => [yy, bars[i]])).join("rect").attr("x", (d) => x(d[0])).attr("width", x.bandwidth())
    .attr("y", (d) => y(d[1])).attr("height", (d) => ih - y(d[1])).attr("fill", colorBars).attr("rx", 1.5);
  g.append("path").attr("fill", "none").attr("stroke", colorLine).attr("stroke-width", 2)
    .attr("d", d3.line().x((d) => x(d[0]) + x.bandwidth() / 2).y((d) => y(d[1]))(years.map((yy, i) => [yy, line[i]])));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).tickValues([years[0], years[Math.floor(years.length / 2)], years.at(-1)]).tickSizeOuter(0));
  g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
    .on("pointermove", (ev) => {
      const [px] = d3.pointer(ev);
      const i = Math.max(0, Math.min(years.length - 1, Math.floor(px / x.step())));
      Tip.show(ev, `${title} · ${years[i]}`, [{ label: "PRODES", value: fmt.int(bars[i]) + " km²", color: colorBars }, { label: "this model", value: fmt.int(line[i]) + " km²", color: colorLine }]);
    })
    .on("pointerleave", () => Tip.hide());
}

/* ---------- comet: cumulative forest cleared vs cropland added, one path per state */
function comet(chart, { states, height = 440, width = 760 }) {
  const W = width, H = height, m = { t: 20, r: 60, b: 44, l: 64 };
  const svg = svgFor(chart, W, H);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x = d3.scaleLinear().domain([0, d3.max(states, (s) => d3.max(s.x)) * 1.05]).nice().range([0, iw]);
  const y = d3.scaleLinear().domain([0, d3.max(states, (s) => d3.max(s.y)) * 1.08]).nice().range([ih, 0]);
  g.append("g").attr("class", "gridline").call(d3.axisLeft(y).ticks(6).tickSize(-iw).tickFormat(""));
  g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(6).tickFormat(fmt.km)).call((s) => s.select(".domain").remove());
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).ticks(7).tickFormat(fmt.km));
  g.append("text").attr("class", "axis").attr("x", iw).attr("y", ih + 36).attr("text-anchor", "end").attr("fill", ENTITY().ink3).attr("font-size", 11).text("forest cleared since 2001/02, km² →");
  g.append("text").attr("class", "axis").attr("x", -m.l + 2).attr("y", -6).attr("fill", ENTITY().ink3).attr("font-size", 11).text("↑ cropland added since 2001/02, km²");
  const E = ENTITY();
  const groups = g.selectAll("g.st").data(states).join("g").attr("class", "st");
  const line = d3.line().x((d) => x(d[0])).y((d) => y(d[1])).curve(d3.curveCatmullRom.alpha(0.6));
  groups.append("path").attr("fill", "none").attr("stroke", E.ink3).attr("stroke-width", 1.6).attr("opacity", 0.55).attr("d", (s) => line(s.x.map((v, i) => [v, s.y[i]])));
  groups.append("circle").attr("cx", (s) => x(s.x.at(-1))).attr("cy", (s) => y(s.y.at(-1))).attr("r", 5).attr("fill", E.ink2).attr("stroke", E.paper).attr("stroke-width", 2);
  const ends = states.map((s) => ({ s, x: x(s.x.at(-1)), y: y(s.y.at(-1)), ly: y(s.y.at(-1)) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) {
    const prev = ends[i - 1];
    if (Math.abs(ends[i].x - prev.x) < 60 && ends[i].ly - prev.ly < 14) ends[i].ly = prev.ly + 14;
  }
  const lab = g.append("g");
  for (const e of ends) {
    if (Math.abs(e.ly - e.y) > 2) lab.append("line").attr("x1", e.x + 5).attr("y1", e.y).attr("x2", e.x + 9).attr("y2", e.ly - 4).attr("stroke", E.ink3);
    lab.append("text").attr("x", e.x + 10).attr("y", e.ly + (e.ly === e.y ? 4 : 0)).attr("fill", E.ink).attr("font-size", 12).attr("font-weight", 700).text(e.s.uf);
  }
  const focus = (uf) => {
    groups.select("path").attr("stroke", (s) => (s.uf === uf ? E.cleared : E.ink3)).attr("opacity", (s) => (uf && s.uf !== uf ? 0.18 : s.uf === uf ? 1 : 0.55)).attr("stroke-width", (s) => (s.uf === uf ? 2.6 : 1.6));
    groups.select("circle").attr("fill", (s) => (s.uf === uf ? E.cleared : E.ink2));
  };
  const pts = states.flatMap((s) => s.x.map((v, i) => ({ s, i, px: x(v), py: y(s.y[i]) })));
  const delaunay = d3.Delaunay.from(pts, (d) => d.px, (d) => d.py);
  g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
    .on("pointermove", (ev) => {
      const [px, py] = d3.pointer(ev);
      const d = pts[delaunay.find(px, py)];
      focus(d.s.uf);
      Tip.show(ev, `${d.s.name} · ${fmt.cy(2002 + d.i)}`, [{ label: "forest cleared since 2001/02", value: fmt.int(d.s.x[d.i]) + " km²", color: E.cleared }, { label: "cropland added", value: fmt.int(d.s.y[d.i]) + " km²", color: E.crop }]);
    })
    .on("pointerleave", () => { focus(null); Tip.hide(); });
}

/* ---------- municipality scatter with nearest-point hover and search */
function muniScatter(chart, { munis, colorOf, height = 520, onPick, width = 760 }) {
  const W = width, H = height, m = { t: 16, r: 18, b: 46, l: 58 };
  const svg = svgFor(chart, W, H);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  const x = d3.scaleSymlog().constant(10).domain([0, d3.max(munis, (d) => d.loss_total) * 1.05]).range([0, iw]);
  const y = d3.scaleSymlog().constant(10).domain([0, d3.max(munis, (d) => d.crop_new_total) * 1.08]).range([ih, 0]);
  const r = d3.scaleSqrt().domain([0, d3.max(munis, (d) => d.la_km2)]).range([1.6, 13]);
  const ticks = [0, 10, 100, 1000, 10000];
  const ty = ticks.filter((t) => t <= y.domain()[1]), tx = ticks.filter((t) => t <= x.domain()[1]);
  g.append("g").attr("class", "gridline").call(d3.axisLeft(y).tickValues(ty).tickSize(-iw).tickFormat(""));
  g.append("g").attr("class", "axis").call(d3.axisLeft(y).tickValues(ty).tickFormat(fmt.km)).call((s) => s.select(".domain").remove());
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`).call(d3.axisBottom(x).tickValues(tx).tickFormat(fmt.km));
  g.append("text").attr("class", "axis").attr("x", iw).attr("y", ih + 38).attr("text-anchor", "end").attr("fill", ENTITY().ink3).attr("font-size", 11).text("forest cleared 2001/02–2025/26, km² (log) →");
  g.append("text").attr("class", "axis").attr("x", -m.l + 2).attr("y", -4).attr("fill", ENTITY().ink3).attr("font-size", 11).text("↑ cropland added, km² (log)");
  const E = ENTITY();
  const dots = g.selectAll("circle").data([...munis].sort((a, b) => b.la_km2 - a.la_km2)).join("circle")
    .attr("cx", (d) => x(d.loss_total)).attr("cy", (d) => y(d.crop_new_total)).attr("r", (d) => r(d.la_km2))
    .attr("fill", (d) => colorOf(d)).attr("fill-opacity", 0.62).attr("stroke", E.paper).attr("stroke-width", 1);
  const ring = g.append("circle").attr("fill", "none").attr("stroke", E.ink).attr("stroke-width", 2).attr("opacity", 0);
  const label = g.append("text").attr("fill", E.ink).attr("font-size", 12).attr("font-weight", 700);
  const delaunay = d3.Delaunay.from(munis, (d) => x(d.loss_total), (d) => y(d.crop_new_total));
  const show = (d, ev) => {
    ring.attr("cx", x(d.loss_total)).attr("cy", y(d.crop_new_total)).attr("r", r(d.la_km2) + 3).attr("opacity", 1);
    label.attr("x", x(d.loss_total) + r(d.la_km2) + 6).attr("y", y(d.crop_new_total) + 4).text(`${d.name} (${d.uf})`);
    if (ev) Tip.show(ev, `${d.name}, ${d.uf}`, [
      { label: "forest cleared", value: fmt.int(d.loss_total) + " km²", color: E.cleared },
      { label: "cropland added", value: fmt.int(d.crop_new_total) + " km²", color: E.crop },
      { label: "area in the Legal Amazon", value: fmt.int(d.la_km2) + " km²" },
      { label: "PRODES clearing 2008–25", value: fmt.int(d.prodes_0825) + " km²" },
    ]);
  };
  g.append("rect").attr("width", iw).attr("height", ih).attr("fill", "transparent")
    .on("pointermove", (ev) => { const [px, py] = d3.pointer(ev); show(munis[delaunay.find(px, py)], ev); })
    .on("pointerleave", () => { Tip.hide(); ring.attr("opacity", 0); label.text(""); })
    .on("click", (ev) => { const [px, py] = d3.pointer(ev); onPick?.(munis[delaunay.find(px, py)]); });
  return { highlight: (d) => show(d, null) };
}

/* ---------- sparkline */
function spark(values, color, w = 84, h = 22) {
  const svg = d3.create("svg").attr("viewBox", `0 0 ${w} ${h}`).attr("width", w).attr("height", h);
  const x = d3.scaleLinear().domain([0, values.length - 1]).range([1, w - 1]);
  const y = d3.scaleLinear().domain([0, d3.max(values) || 1]).range([h - 2, 2]);
  svg.append("path").attr("d", d3.area().x((d, i) => x(i)).y0(h - 1).y1((d) => y(d))(values)).attr("fill", color).attr("opacity", 0.18);
  svg.append("path").attr("d", d3.line().x((d, i) => x(i)).y((d) => y(d))(values)).attr("fill", "none").attr("stroke", color).attr("stroke-width", 1.5);
  return svg.node();
}
