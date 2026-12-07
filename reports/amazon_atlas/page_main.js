/* Page assembly: loads the assets, wires the hero map, renders every chapter. */

const BASE = "assets/";
const STATE_NAMES = { AC: "Acre", AM: "Amazonas", AP: "Amapá", MA: "Maranhão", MT: "Mato Grosso", PA: "Pará", RO: "Rondônia", RR: "Roraima", TO: "Tocantins" };
const BIOME_NAMES = { 1: "Amazon biome", 2: "Cerrado", 3: "Pantanal" };
const CAL = new Set(["PA", "MT", "RO"]);
const MODE_DEFS = [
  { id: 0, label: "Land use", tip: "Dominant land-cover shares per 1.25 km cell in the selected crop year" },
  { id: 1, label: "Year cleared", tip: "First crop year of persistent forest or savanna clearing" },
  { id: 2, label: "Crops arrive", tip: "Crop year when cropland first became established" },
  { id: 3, label: "Fate of cleared forest", tip: "Whether cleared forest became pasture, direct crop, crop via pasture, or regrew" },
  { id: 4, label: "Greenness", tip: "Raw late dry-season (August) MODIS EVI satellite greenness" },
  { id: 5, label: "INPE PRODES", tip: "Official INPE 30 m primary-forest clear-cut record (2008–2025)" },
];
const POLICY = [
  { year: 2004, label: "PPCDAm", text: "Federal plan against Amazon deforestation launched" },
  { year: 2006, label: "Soy Moratorium", text: "Traders stop buying soy from newly cleared Amazon land" },
  { year: 2008, label: "Priority list", text: "Credit cut for the worst-clearing municipalities" },
  { year: 2012, label: "Forest Code", text: "Law 12,651 rewrites legal-reserve rules" },
  { year: 2019, label: "Enforcement cut", text: "Fines and inspections fall; clearing climbs to 2021" },
  { year: 2023, label: "PPCDAm restarts", text: "The plan's fifth phase; clearing falls again" },
];

const sum = (a) => a.reduce((s, v) => s + (Number.isFinite(v) ? v : 0), 0);
const cumsum = (a) => { let s = 0; return a.map((v) => (s += v || 0)); };
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
const para = (host, text) => host.append(el("p", null, text));
const $ = (s) => document.querySelector(s);

async function loadJSON(name) {
  const r = await fetch(BASE + name);
  if (!r.ok) throw new Error(`could not load ${name}`);
  return r.json();
}

/* ------------------------------------------------------------------ derived numbers */
function derive(data) {
  const years = data.meta.years;
  const R = data.regions;
  const la = R.la;
  const iy = (y) => years.indexOf(y);
  const off = data.official.prodes_amazon;
  const prodes = (uf, y) => off[uf][String(y)];
  const snap = (reg, g) => reg.snap[g];
  const forest0 = snap(la, "forest")[0];
  const lossTotal = sum(la.loss_forest) + (la.loss_forest_undated || 0);
  const savLoss = sum(la.loss_savanna) + sum(la.loss_wetland);
  const crop0 = snap(la, "cropland")[0];
  const crop1 = snap(la, "cropland").at(-1);
  const orig = la.origin;
  const newCrop = sum(Object.entries(orig).filter(([k]) => k !== "crop at start").map(([, v]) => v));
  const fromCleared = (orig["forest cleared"] || 0) + (orig["savanna cleared"] || 0) + (orig["wetland cleared"] || 0);
  const prodesSpan = sum(years.filter((y) => y >= 2003 && y <= 2025).map((y) => prodes("BR", y)));
  const sens = data.validation.sensitivity;
  return { years, R, la, iy, prodes, forest0, lossTotal, savLoss, crop0, crop1, newCrop, fromCleared, prodesSpan, sens };
}

/* ------------------------------------------------------------------ hero */
function heroLegend(mode) {
  const lg = $("#legend");
  lg.replaceChildren();
  const add = (title) => { lg.append(el("h4", null, title)); };
  const list = (items, isolate) => {
    const ul = el("ul");
    items.forEach((it, i) => {
      const li = el("li");
      const b = el("button");
      b.type = "button";
      const sw = el("span", "sw");
      sw.style.background = it.color;
      b.append(sw, document.createTextNode(it.label));
      if (isolate) {
        b.setAttribute("aria-pressed", "false");
        b.addEventListener("click", () => {
          const on = HERO.map.state.isolate === i ? -1 : i;
          HERO.map.state.isolate = on;
          ul.querySelectorAll("button").forEach((x, j) => { x.setAttribute("aria-pressed", String(j === on)); x.parentNode.classList.toggle("dim", on >= 0 && j !== on); });
          HERO.map.render();
        });
      } else b.style.cursor = "default";
      li.append(b);
      ul.append(li);
    });
    lg.append(ul);
  };
  const ramp = (stops, from, to) => {
    const r = el("div", "ramp");
    r.style.background = `linear-gradient(90deg, ${stops.join(",")})`;
    const ax = el("div", "ramp-axis");
    ax.append(el("span", null, from), el("span", null, to));
    lg.append(r, ax);
  };
  const note = (t) => lg.append(el("div", "note", t));
  const C = MAP_COLORS;
  if (mode === 0) {
    add("Land use in the crop year");
    list([
      { label: "Forest", color: C.forest }, { label: "Savanna and wetland", color: C.savanna },
      { label: "Pasture already in 2001/02", color: C.pasture }, { label: "Cleared since 2001/02", color: C.cleared },
      { label: "Cropland", color: C.crop }, { label: "Water", color: C.water },
    ], true);
    note("Click a class to isolate it. Each 1.25 km cell shows the right shares of its land uses; their exact layout inside the cell is not mapped.");
  } else if (mode === 1) {
    add("Year the land was cleared");
    ramp(HEAT_STOPS, "2002/03", "2025/26");
    list([{ label: "Forest still standing", color: C.dimForest }, { label: "Other land", color: C.dimOther }], false);
    note("Cleared forest and savanna, dated by the first crop year of persistent pasture, cropland or settlement.");
  } else if (mode === 2) {
    add("Year cropland arrived");
    ramp(GOLD_STOPS, "2002/03", "2025/26");
    list([{ label: "Already cropland in 2001/02", color: "#8c784c" }, { label: "Forest", color: C.dimForest }, { label: "Other land", color: C.dimOther }], false);
    note("Cropland means soy systems, rice and cotton. Second-crop corn grows on the same fields.");
  } else if (mode === 3) {
    add("What forest cleared since 2001/02 became, by 2025/26");
    list(["direct to crop", "crop via pasture", "pasture", "regrew", "other use"].map((p) => ({ label: p[0].toUpperCase() + p.slice(1), color: PATH_COLORS[p] })), false);
    note("Each cell takes the most common fate of its cleared forest; brighter cells lost more forest.");
  } else if (mode === 4) {
    add("August greenness (EVI)");
    ramp(["#9a7b4f", "#c8bd7a", "#7fa84e", "#2f6b30", "#0b3d1e"], "bare or dry", "dense canopy");
    note("Late dry-season MODIS greenness, a satellite view rather than a classification. Harvested fields look bare in August, so this view cannot show crops. Faint banding after 2022 comes from Terra's orbit drift.");
  } else if (mode === 5) {
    add("INPE PRODES, the official record");
    ramp(HEAT_STOPS, "2008", "2025");
    list([{ label: "Forest (PRODES)", color: C.forest }, { label: "Cleared by 2007", color: C.prodesOld }, { label: "Non-forest vegetation", color: "#206a60" }], false);
    note("PRODES maps clear-cut primary forest from 30 m imagery. It dates clearing yearly from 2008; earlier clearing is one class.");
  }
}

const HERO = { map: null, playing: false, timer: 0 };

function setYearLabel(code) {
  const y = 2000 + code;
  $("#yr").textContent = fmt.cy(y);
  $("#yr-note").textContent = `Crop year September ${y - 1} to August ${y}${y === 2026 ? " (latest, provisional)" : ""}`;
}

function heroReadout(d, data, munisById) {
  const box = $("#readout");
  if (!d) { box.hidden = true; return; }
  const c = d.cell;
  box.replaceChildren();
  const mu = munisById.get(d.muni);
  const place = el("div", "place", mu ? `${mu.name}, ${mu.uf}` : STATE_NAMES[data.meta.states[c.state - 1]] || "Legal Amazon");
  const prot = [c.protect & 1 ? "Indigenous land" : "", c.protect & 2 ? "strict protection unit" : "", c.protect & 4 ? "sustainable-use unit" : ""].filter(Boolean).join(", ");
  const meta = el("div", "meta", `${BIOME_NAMES[c.biome] || ""}${prot ? " · " + prot : ""} · 1.25 km cell`);
  box.append(place, meta);
  const y = d.year;
  const sh = cellShares(c, y);
  const bars = el("div", "bars");
  const keys = [["forest", MAP_COLORS.forest], ["savanna", MAP_COLORS.savanna], ["pasture", MAP_COLORS.pasture], ["cleared", MAP_COLORS.cleared], ["crop", MAP_COLORS.crop], ["water", MAP_COLORS.water]];
  for (const [k, col] of keys) {
    if (sh[k] <= 0) continue;
    const s = el("span");
    s.style.flex = String(sh[k]);
    s.style.background = col;
    bars.append(s);
  }
  box.append(bars);
  const parts = [];
  const pc = (v) => `${Math.round(100 * v)}%`;
  parts.push(`In ${fmt.cy(2000 + y)}: forest ${pc(sh.forest)}, cleared since 2001/02 ${pc(sh.cleared)}, cropland ${pc(sh.crop)}.`);
  const cleared = c.clF + c.clS;
  if (cleared > 0.03 && c.l[1] > 0) {
    const span = c.l[0] === c.l[2] ? `${2000 + c.l[1]}` : `${2000 + c.l[0]}–${2000 + c.l[2]}`;
    parts.push(`About ${pc(cleared)} of the cell was cleared, mostly ${span}.`);
  }
  if (c.cropN > 0.03 && c.k[1] > 0) parts.push(`Cropland arrived on ${pc(c.cropN)}, typically around ${2000 + c.k[1]}.`);
  if (mu && mu.loss_total > 0) parts.push(`${mu.name}: ${fmt.int(mu.loss_total)} km² of forest cleared since 2001/02, ${fmt.int(mu.crop_new_total)} km² of new cropland.`);
  box.append(el("div", "story", parts.join(" ")));
  box.hidden = false;
}

/* inverse spherical Albers (display units -> lon/lat), for the cursor readout */
function albersInverse(x, y) {
  const R = 6371007.2, toR = Math.PI / 180;
  const p1 = -2 * toR, p2 = -22 * toR, p0 = -12 * toR, l0 = -54 * toR;
  const n = (Math.sin(p1) + Math.sin(p2)) / 2;
  const C = Math.cos(p1) ** 2 + 2 * n * Math.sin(p1);
  const rho0 = (R * Math.sqrt(C - 2 * n * Math.sin(p0))) / n;
  const yy = rho0 - y;
  let rho = Math.sign(n) * Math.sqrt(x * x + yy * yy);
  const theta = Math.atan2(Math.sign(n) * x, Math.sign(n) * yy);
  const lat = Math.asin((C - ((rho * n) / R) ** 2) / (2 * n));
  return [(l0 + theta / n) / toR, lat / toR];
}

async function initHero(data, outlines, cells, munis) {
  const munisById = new Map(munis.map((m) => [m.i, m]));
  const root = $("#atlas");
  const map = new AtlasMap(root, {
    meta: { ...data.meta, cells },
    outlines, labels: outlines.labels, munis,
    onHover: (d) => {
      heroReadout(d, data, munisById);
      if (d) {
        const [lon, lat] = albersInverse(cells.x0 + d.mx * 1250, cells.y0 - d.my * 1250);
        $("#cursor-ll").textContent = `≈ ${Math.abs(lat).toFixed(2)}°${lat < 0 ? "S" : "N"} ${Math.abs(lon).toFixed(2)}°W`;
      }
    },
  });
  HERO.map = map;
  try {
    await map.ready;
  } catch (err) {
    $("#cmp-note").textContent = "This browser has no WebGL2, so the map shows a still image of 2025/26.";
    return null;
  }
  await map.loadLevel("2500");
  root.querySelector(".poster").style.opacity = "0";
  map.loadLevel("1250").catch(() => {});
  // modes
  const modes = $("#modes");
  for (const m of MODE_DEFS) {
    const b = el("button", "chip", m.label);
    b.type = "button";
    if (m.tip) b.title = m.tip;
    b.setAttribute("aria-pressed", String(m.id === 0));
    b.addEventListener("click", async () => {
      modes.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", "false"));
      b.setAttribute("aria-pressed", "true");
      map.state.isolate = -1;
      heroLegend(m.id);
      await map.setMode(m.id);
      if (m.id === 5 && map.state.year < 8) { $("#year").value = 8; await map.setYear(8); setYearLabel(8); }
      updateCompare();
    });
    modes.append(b);
  }
  heroLegend(0);
  const slider = $("#year");
  slider.addEventListener("input", async () => { const v = +slider.value; setYearLabel(v); await map.setYear(v); updateCompare(); KPI.update(v); });
  setYearLabel(26);
  const play = $("#play");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  play.addEventListener("click", () => {
    HERO.playing = !HERO.playing;
    play.innerHTML = HERO.playing ? '<svg viewBox="0 0 16 16"><path d="M3 2h4v12H3zM9 2h4v12H9z"/></svg>' : '<svg viewBox="0 0 16 16"><path d="M3 1.5v13l11-6.5z"/></svg>';
    play.setAttribute("aria-label", HERO.playing ? "Pause" : "Play the 25 crop years");
    clearInterval(HERO.timer);
    if (HERO.playing) {
      if (+slider.value >= 26) { slider.value = map.state.mode === 5 ? 8 : 2; }
      HERO.timer = setInterval(async () => {
        let v = +slider.value + 1;
        if (v > 26) { v = 26; HERO.playing = false; clearInterval(HERO.timer); play.innerHTML = '<svg viewBox="0 0 16 16"><path d="M3 1.5v13l11-6.5z"/></svg>'; }
        slider.value = v;
        setYearLabel(v);
        await map.setYear(v);
        updateCompare();
        KPI.update(v);
      }, reduce ? 1400 : 650);
    }
  });
  $("#btn-reset").addEventListener("click", () => map.fit());
  const tog = (id, fn) => { const b = $(id); b.addEventListener("click", () => { const on = b.getAttribute("aria-pressed") !== "true"; b.setAttribute("aria-pressed", String(on)); fn(on); }); };
  tog("#btn-munis", async (on) => { map.state.borders = on; await map.loadMuni(); map.render(); });
  tog("#btn-ti", (on) => map.showLayer("ti", on));
  tog("#btn-uc", (on) => map.showLayer("uc", on));
  // compare
  const handle = root.querySelector(".swipe-handle");
  const tags = root.querySelector(".swipe-labels");
  const updateCompare = async () => {
    const on = $("#cmp").checked;
    handle.hidden = !on;
    tags.hidden = !on;
    if (!on) { await map.setCompare(false); return; }
    const what = $("#cmp-what").value;
    const modeName = MODE_DEFS[map.state.mode].label;
    let modeB = map.state.mode, yearB = map.state.year, label = "";
    if (what === "year") { yearB = modeB === 5 ? 8 : 2; label = `${modeName}, ${modeB === 5 ? "2008" : "2001/02"}`; }
    if (what === "prodes") { modeB = 5; yearB = Math.max(map.state.year, 8); label = `INPE PRODES to ${Math.min(2000 + yearB, 2025)}`; }
    if (what === "greenness") { modeB = 4; label = `August greenness, ${2000 + yearB}`; }
    if (what === "story") { modeB = 0; label = `Land use, ${fmt.cy(2000 + yearB)}`; }
    root.querySelector(".tag-left").textContent = `${modeName}, ${fmt.cy(2000 + map.state.year)}`;
    root.querySelector(".tag-right").textContent = label;
    await map.setCompare(true, modeB, yearB);
    placeHandle();
  };
  const placeHandle = () => {
    const w = root.querySelector(".map-frame").getBoundingClientRect().width;
    handle.style.left = `${map.state.split * w - 1}px`;
    tags.style.left = `${Math.max(8, map.state.split * w - 230)}px`;
  };
  $("#cmp").addEventListener("change", updateCompare);
  $("#cmp-what").addEventListener("change", updateCompare);
  let drag = false;
  handle.addEventListener("pointerdown", (e) => { drag = true; handle.setPointerCapture(e.pointerId); e.stopPropagation(); });
  handle.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const b = root.querySelector(".map-frame").getBoundingClientRect();
    map.state.split = Math.max(0.03, Math.min(0.97, (e.clientX - b.left) / b.width));
    placeHandle();
    map.render();
  });
  handle.addEventListener("pointerup", () => { drag = false; });
  handle.addEventListener("pointerdown", (e) => e.stopPropagation());
  new ResizeObserver(placeHandle).observe(root.querySelector(".map-frame"));
  return map;
}

/* ------------------------------------------------------------------ KPI strip (follows the map year) */
const KPI = {
  init(D) {
    this.D = D;
    const host = $("#kpis");
    const mk = (key, color, label) => {
      const d = el("div", "kpi");
      const bar = el("span", "bar");
      bar.style.background = color;
      const v = el("div", "v");
      v.dataset.k = key;
      d.append(bar, v, el("div", "l", label));
      host.append(d);
    };
    const E = ENTITY();
    const sp = D.sens && D.sens.spread && D.sens.spread.la_forest_loss_km2;
    mk("loss", E.cleared, `of forest cleared since 2001/02, by the model's count of persistent clearings${sp ? ` (${fmt.km(sp.min)}–${fmt.km(sp.max)} km² across the five best rule settings)` : ""}`);
    mk("crop", E.crop, "of cropland added since 2001/02");
    mk("share", E.crop, "of the new cropland stands on land the model saw cleared since 2001/02");
    mk("prodes", E.prodes, "cleared over the same crop years in INPE's official PRODES record");
    this.update(26);
  },
  update(code) {
    const { D } = this;
    const y = 2000 + code;
    const i = D.iy(y);
    const la = D.la;
    const loss = sum(la.loss_forest.slice(0, i + 1));
    const crop = sum(la.crop_new.slice(0, i + 1));
    const byO = la.crop_new_by_origin;
    const cl = ["forest cleared", "savanna cleared", "wetland cleared"].map((k) => sum(byO[k].slice(0, i + 1))).reduce((a, b) => a + b, 0);
    const pr = sum(D.years.filter((yy) => yy >= 2003 && yy <= Math.min(y, 2025)).map((yy) => D.prodes("BR", yy)));
    const set = (k, v, unit) => { const n = document.querySelector(`.kpi .v[data-k="${k}"]`); n.replaceChildren(document.createTextNode(v)); if (unit) n.append(el("small", null, unit)); };
    set("loss", fmt.int(loss), "km²");
    set("crop", fmt.int(crop), "km²");
    set("share", crop > 0 ? fmt.pct(cl / crop) : "–");
    set("prodes", y >= 2003 ? fmt.int(pr) : "–", "km²");
  },
};

/* ------------------------------------------------------------------ chapter 1: the ledger */
function chLedger(D, data) {
  const E = ENTITY();
  const yrs = D.years.filter((y) => y >= 2003 && y <= 2025);
  const prodesV = yrs.map((y) => D.prodes("BR", y));
  const modelV = yrs.map((y) => D.la.loss_forest_pd[D.iy(y)]);
  const modelAll = yrs.map((y) => D.la.loss_forest[D.iy(y)]);
  const cmp = compareProdes(D, "BR");
  const best = { ratio: cmp.ratio, r0: cmp.r, nnls_a: cmp.a, nnls_b: cmp.b };
  const cropIdx = (y) => D.la.snap.cropland[D.iy(y)];
  const p = $("#p-ledger");
  para(p, `INPE's PRODES survey, the official record, counted ${fmt.int(D.prodes("BR", 2004))} km² of Amazon forest cleared in 2004 and ${fmt.int(D.prodes("BR", 2012))} km² in 2012, a fall of ${fmt.pct(1 - D.prodes("BR", 2012) / D.prodes("BR", 2004))}. Clearing climbed again to ${fmt.int(D.prodes("BR", 2021))} km² in 2021, then fell to ${fmt.int(D.prodes("BR", 2025))} km² in 2025.`);
  para(p, `The classifier behind this atlas never saw PRODES. Counting only forest that PRODES also treats as forest, it finds ${fmt.int(sum(modelV))} km² cleared over 2003–2025 against PRODES's ${fmt.int(sum(prodesV))} km² (ratio ${best.ratio.toFixed(2)}), and its yearly totals track the official ones with a correlation of ${best.r0.toFixed(2)}.`);
  para(p, `The match is partly two errors cancelling. Pixel by pixel, the model catches about half of the clearings PRODES maps, while about a third of the clearings it counts after 2008 are regrowth cleared a second time, which PRODES leaves out. The shape of the record holds; single years and single places carry more error than the totals suggest.`);
  para(p, `Cropland behaved differently. The model's cropland in the Legal Amazon grew from ${fmt.int(cropIdx(2002))} km² in 2001/02 to ${fmt.int(cropIdx(2012))} km² in 2011/12, while clearing collapsed, and reached ${fmt.int(cropIdx(2026))} km² in 2025/26.`);
  const host = $("#f-clocks");
  const f1 = figure(host, {
    title: "Two clocks: forest cleared per year",
    sub: "km² per year · Legal Amazon · bars INPE PRODES, line this model inside the PRODES forest area",
    legend: [{ label: "INPE PRODES (official)", color: E.prodes }, { label: "This model", color: E.cleared, line: true }, { label: "Edge or provisional year", color: E.rule, hatch: true }],
    caption: `The model dates a clearing by the first crop year in which it sees persistent pasture or cropland. Most clearing happens in the dry season, so a clearing in PRODES year Y often shows up in crop year Y or Y+1; a least-squares fit puts ${Math.round(100 * best.nnls_a / (best.nnls_a + best.nnls_b))}% of the model's yearly signal in the same PRODES year. Hatched years have thin evidence: 2003–04 sit at the start of the record, 2025 at its end.`,
    table: { head: ["PRODES year", "PRODES km²", "Model, PRODES forest area", "Model, all forest"], rows: yrs.map((y, i) => [y, fmt.int(prodesV[i]), fmt.int(modelV[i]), fmt.int(modelAll[i])]) },
  });
  live(f1.chart, (w) => clockChart(f1.chart, {
    years: yrs, bars: { label: "INPE PRODES", values: prodesV, color: E.prodes }, lines: [{ label: "This model", values: modelV, color: E.cleared }],
    hatchYears: [2003, 2004, 2025], annotations: POLICY.map((p2, i) => ({ year: p2.year, label: p2.label, row: i % 2 })), height: 380, width: w,
  }));
  const rail = $("#rail");
  for (const p2 of POLICY) { const d = el("div"); d.append(el("b", null, String(p2.year)), el("span", null, `${p2.label}. ${p2.text}`)); rail.append(d); }
  const host2 = $("#f-ledger2");
  const cso = D.la.crop_snap_origin;
  const series = [
    { key: "start", label: "Cropland already in 2001/02", color: E.neutral, values: cso["crop at start"] },
    { key: "anth", label: "On pasture or other farmland", color: E.pasture, values: cso["anthropic at start"] },
    { key: "sav", label: "On savanna cleared since 2001/02", color: E.savanna, values: cso["savanna cleared"].map((v, i) => v + cso["wetland cleared"][i]) },
    { key: "for", label: "On forest cleared since 2001/02", color: E.cleared, values: cso["forest cleared"] },
    { key: "unr", label: "Origin unresolved", color: E.rule, values: cso.unresolved },
  ];
  const f2 = figure(host2, {
    title: "What the new cropland was before",
    sub: "km² of cropland · Legal Amazon · stacked by the land it replaced",
    legend: series.map((s) => ({ label: s.label, color: s.color })),
    caption: "Cropland means soy systems, rice and cotton. Areas are the model's full-rotation footprint, which runs above planted-area statistics (CONAB soy ×1.1–1.7 by state in 2025).",
    table: { head: ["Crop year", ...series.map((s) => s.label)], rows: D.years.map((y, i) => [fmt.cy(y), ...series.map((s) => fmt.int(s.values[i]))]) },
  });
  live(f2.chart, (w) => stackedArea(f2.chart, { years: D.years, series, height: 330, width: w }));
  const sn = D.la.snap;
  const idx = (a) => a.map((v) => (100 * v) / a[0]);
  const forest = sn.forest.map((v, i) => v + sn.regrowth[i]);
  const anth = sn["pasture at start"].map((v, i) => v + sn["cleared since 2002"][i]);
  const sav = sn.savanna.map((v, i) => v + sn.wetland[i]);
  const f3 = figure(host2, {
    title: "Four land uses from one start line",
    sub: "index, 2001/02 = 100 · Legal Amazon",
    legend: [{ label: "Cropland", color: E.crop, line: true }, { label: "Pasture and cleared land", color: E.pasture, line: true }, { label: "Forest", color: E.forest, line: true }, { label: "Savanna and wetland", color: E.savanna, line: true }],
    caption: "Raw km² are in the table. Forest includes regrowth on cleared land, which the model sees on a small share of clearings.",
    table: { head: ["Crop year", "Cropland km²", "Pasture and cleared km²", "Forest km²", "Savanna and wetland km²"], rows: D.years.map((y, i) => [fmt.cy(y), fmt.int(sn.cropland[i]), fmt.int(anth[i]), fmt.int(forest[i]), fmt.int(sav[i])]) },
  });
  live(f3.chart, (w) => lineChart(f3.chart, {
    years: D.years, baseline: 100, yLabel: "index (2001/02 = 100)", height: 330, width: w,
    series: [{ label: "Cropland", color: E.crop, values: idx(sn.cropland) }, { label: "Pasture and cleared", color: E.pasture, values: idx(anth) }, { label: "Forest", color: E.forest, values: idx(forest) }, { label: "Savanna", color: E.savanna, values: idx(sav) }],
  }));
}

/* ------------------------------------------------------------------ chapter 2: the relay */
const DISP_GROUPS = { 1: 0, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4, 8: 5 };
const DISP_LABELS = ["Forest", "Savanna and wetland", "Pasture at start", "Cleared since 2001/02", "Cropland", "Regrowth"];

function chRelay(D, data) {
  const E = ENTITY();
  const la = D.la;
  const pw = la.pathway;
  const fate = ["pasture", "crop via pasture", "direct to crop", "crop, timing uncertain", "other use", "regrew"];
  const fateTot = sum(fate.map((k) => pw[k] || 0));
  const toCrop = (pw["crop via pasture"] || 0) + (pw["direct to crop"] || 0) + (pw["crop, timing uncertain"] || 0);
  const lag = la.lag_exact_forest;
  const lagS = la.lag_exact_savanna;
  const lagTot = sum(lag);
  const median = (h) => { const t = sum(h); let a = 0; for (let i = 0; i < h.length; i++) { a += h[i]; if (a >= t / 2) return i; } return 0; };
  const med = median(lag), medS = median(lagS);
  const lagV2 = D.sens && D.sens.rows ? (D.sens.rows.find((r) => r.mode26 === "v2only") || {}).median_lag_years : undefined;
  const lagNote = Number.isFinite(lagV2) && lagV2 !== med ? ` (${lagV2} if the refined 2025/26 map replaces the consensus layer)` : "";
  const p = $("#p-relay");
  para(p, `Follow every pixel the model saw cleared from forest since 2001/02 and the usual next step is pasture: by 2025/26, ${fmt.pct((pw.pasture || 0) / fateTot)} of that land was pasture and ${fmt.pct(toCrop / fateTot)} had become cropland. Of the cleared forest that became cropland, ${fmt.pct((pw["crop via pasture"] || 0) / Math.max(toCrop, 1))} passed through at least one year as pasture first.`);
  para(p, `Where a forest clearing and its first harvest are both dated to the exact year, the typical wait between them is ${med} year${med === 1 ? "" : "s"}${lagNote}; cleared savanna is usually planted ${medS === 0 ? "in the very next crop year" : `after ${medS} year${medS === 1 ? "" : "s"}`}. Most new cropland did not come from fresh clearing at all: ${fmt.pct((la.origin["anthropic at start"] || 0) / D.newCrop)} of it replaced pasture or other farmland that was already open in 2001/02.`);
  // alluvial with a biome toggle
  const host = $("#f-alluvial");
  const seg = el("div", "seg");
  const opts = [["la", "Legal Amazon"], ["biome:amazon", "Amazon biome"], ["biome:cerrado", "Cerrado"]];
  const f = figure(host, {
    title: "Where the land went, six years at a time",
    sub: "km² · decoded land use in 2001/02, 2007/08, 2013/14, 2019/20 and 2025/26",
    legend: DISP_LABELS.map((l, i) => ({ label: l, color: [E.forest, E.savanna, E.pasture, E.cleared, E.crop, "#7fbf5a"][i] })),
    controls: seg,
    caption: "Flows come from each pixel's decoded history, not from raw yearly labels, so classifier flicker does not show up as land changing hands. Water and unknown pixels are left out.",
    table: () => alluvialTable(D, "la"),
  });
  const colors = [E.forest, E.savanna, E.pasture, E.cleared, E.crop, "#7fbf5a"];
  const draw = (key) => {
    f.chart.replaceChildren();
    f.chart._rt && clearTimeout(f.chart._rt);
    const reg = D.R[key];
    const pairs = ["2002-2008", "2008-2014", "2014-2020", "2020-2026"];
    const links = [];
    pairs.forEach((pk, from) => {
      const m = reg.transitions[pk];
      const agg = new Map();
      for (let a = 0; a < 9; a++) for (let b = 0; b < 9; b++) {
        const ga = DISP_GROUPS[a], gb = DISP_GROUPS[b];
        if (ga === undefined || gb === undefined) continue;
        const k = `${ga}:${gb}`;
        agg.set(k, (agg.get(k) || 0) + m[a * 9 + b]);
      }
      for (const [k, v] of agg) { const [a, b] = k.split(":").map(Number); links.push({ from, a, b, value: v }); }
    });
    live(f.chart, (w) => alluvial(f.chart, { years: [2002, 2008, 2014, 2020, 2026], links, colors, labels: DISP_LABELS, height: w < 560 ? 400 : 440, width: w }));
  };
  for (const [key, label] of opts) {
    const b = el("button", null, label);
    b.type = "button";
    b.setAttribute("aria-pressed", String(key === "la"));
    b.addEventListener("click", () => { seg.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", "false")); b.setAttribute("aria-pressed", "true"); draw(key); f.setTable(() => alluvialTable(D, key)); });
    seg.append(b);
  }
  draw("la");
  // fate + origin bars by biome
  const hostF = $("#f-fate");
  const fateCats = [
    { key: "pasture", label: "Pasture", color: E.pasture }, { key: "crop via pasture", label: "Crop via pasture", color: E.crop },
    { key: "direct to crop", label: "Straight to crop", color: "#e07b00" }, { key: "crop, timing uncertain", label: "Crop, timing unclear", color: "#b89a4e", textOn: "#1b1b1b" },
    { key: "other use", label: "Other use", color: E.neutral, textOn: "#1b1b1b" }, { key: "regrew", label: "Regrew", color: E.forest },
  ];
  const rowsF = [["la", "Legal Amazon"], ["biome:amazon", "Amazon biome"], ["biome:cerrado", "Cerrado"]].map(([k, l]) => ({ label: l, values: D.R[k].pathway }));
  const ff = figure(hostF, {
    title: "What cleared forest became",
    sub: "share of forest cleared since 2001/02, by its state in 2025/26",
    legend: fateCats.map((c) => ({ label: c.label, color: c.color })),
    caption: "Excludes clearings first seen in 2025 or 2026 (too recent to follow) and pixels that flip between forest and farmland four or more times.",
    table: { head: ["Region", ...fateCats.map((c) => c.label)], rows: rowsF.map((r) => [r.label, ...fateCats.map((c) => fmt.int(r.values[c.key] || 0) + " km²")]) },
  });
  live(ff.chart, (w) => shareBars(ff.chart, { rows: rowsF, cats: fateCats, width: w }));
  const origCats = [
    { key: "anthropic at start", label: "Pasture or farmland open in 2001/02", color: E.pasture },
    { key: "forest cleared", label: "Forest cleared since", color: E.cleared },
    { key: "savanna cleared", label: "Savanna cleared since", color: E.savanna },
    { key: "wetland cleared", label: "Wetland cleared since", color: E.water },
    { key: "unresolved", label: "Unresolved", color: E.neutral, textOn: "#1b1b1b" },
  ];
  const rowsO = [["la", "Legal Amazon"], ["biome:amazon", "Amazon biome"], ["biome:cerrado", "Cerrado"]].map(([k, l]) => ({ label: l, values: D.R[k].origin }));
  const fo = figure(hostF, {
    title: "What new cropland replaced",
    sub: "share of cropland that appeared after 2001/02, by the land it replaced",
    legend: origCats.map((c) => ({ label: c.label, color: c.color })),
    caption: "In Acre, Amapá and Amazonas the classifier had no savanna class, so their open land counts as pasture here.",
    table: { head: ["Region", ...origCats.map((c) => c.label)], rows: rowsO.map((r) => [r.label, ...origCats.map((c) => fmt.int(r.values[c.key] || 0) + " km²")]) },
  });
  live(fo.chart, (w) => shareBars(fo.chart, { rows: rowsO, cats: origCats, width: w }));
  // lag histogram + origin by arrival year in the Amazon biome
  const hostL = $("#f-lag");
  const labels = lag.map((_, i) => String(i)).slice(0, 23);
  const fl = figure(hostL, {
    title: "How long cleared forest waits for its first crop",
    sub: "km² of cleared forest that became cropland, by years between clearing and first crop",
    caption: `Only forest clearings and harvests dated to an exact crop year (${fmt.pct(lagTot / Math.max(la.lag_eligible_forest, 1))} of eligible area). A wait of 0 means the first crop year after clearing was already cropland. Cleared savanna, not shown, is planted faster.`,
    table: { head: ["Years", "Forest km²", "Savanna km²"], rows: labels.map((l, i) => [l, fmt.int(lag[i]), fmt.int(lagS[i])]) },
  });
  live(fl.chart, (w) => columns(fl.chart, { labels, values: lag.slice(0, 23), color: E.crop, xLabel: "years from clearing to first crop", width: w }));
  const am = D.R["biome:amazon"].crop_new_by_origin;
  const yrs = D.years.filter((y) => y >= 2004 && y <= 2025);
  const ser = [
    { key: "a", label: "On pasture or farmland open in 2001/02", color: E.pasture, values: yrs.map((y) => am["anthropic at start"][D.iy(y)]) },
    { key: "f", label: "On forest cleared since 2001/02", color: E.cleared, values: yrs.map((y) => am["forest cleared"][D.iy(y)]) },
    { key: "u", label: "Unresolved", color: E.neutral, values: yrs.map((y) => am.unresolved[D.iy(y)] + am["savanna cleared"][D.iy(y)] + am["wetland cleared"][D.iy(y)]) },
  ];
  const fm = figure(hostL, {
    title: "New cropland inside the Amazon biome, by year and origin",
    sub: "km² of cropland first seen each crop year · Amazon biome only",
    legend: ser.map((s) => ({ label: s.label, color: s.color })),
    caption: "The 2006 Soy Moratorium covers soy on Amazon-biome land cleared after July 2008. A pixel cleared before the moratorium and planted later still counts as forest cleared since 2001/02.",
    table: { head: ["Crop year", ...ser.map((s) => s.label)], rows: yrs.map((y, i) => [fmt.cy(y), ...ser.map((s) => fmt.int(s.values[i]))]) },
  });
  live(fm.chart, (w) => stackedColumns(fm.chart, { years: yrs, series: ser, annotations: [{ year: 2006, label: "Moratorium" }, { year: 2009, label: "Cut-off" }], width: w }));
  // carpet
  const hostC = $("#f-carpet");
  const TOK = { U: "#3a3f3c", F: E.forest, W: "#3aa6b8", S: E.savanna, P: E.pasture, C: E.crop, R: E.neutral };
  const NAMES = { U: "no evidence that year", F: "forest", W: "wetland", S: "savanna", P: "pasture", C: "cropland", R: "settlement" };
  const rows = data.carpet.filter((r) => r.l > 0 && r.p > 0 && r.p < 8).sort((a, b) => a.l - b.l || (a.k || 99) - (b.k || 99)).filter((_, i, arr) => i % Math.max(1, Math.floor(arr.length / 600)) === 0)
    .map((r) => ({ ...r, names: [...r.t].map((c) => NAMES[c]), path: data.meta.pathways[r.p] }));
  const fc = figure(hostC, {
    title: `${rows.length} pixels, twenty-five years each`,
    sub: "one column per sampled pixel of cleared forest, sorted by the year it was cleared; one row per crop year, 2001/02 at the top",
    legend: Object.entries(TOK).map(([k, c]) => ({ label: NAMES[k], color: c })),
    caption: "These are the classifier's raw yearly labels before any filtering, so the flicker is real: a pixel can read pasture one year and forest the next. The rules that date clearing ask for a run of evidence, not a single year.",
  });
  carpet(fc.chart, { rows, colors: TOK, years: D.years });
}

function alluvialTable(D, key) {
  const reg = D.R[key];
  const rows = [];
  for (const pk of ["2002-2008", "2008-2014", "2014-2020", "2020-2026"]) {
    const m = reg.transitions[pk];
    for (let a = 0; a < 9; a++) for (let b = 0; b < 9; b++) {
      const v = m[a * 9 + b];
      if (v >= 50 && a !== b) rows.push([pk.replace("-", "→"), data_groups[a], data_groups[b], fmt.int(v)]);
    }
  }
  return { head: ["Years", "From", "To", "km²"], rows };
}
let data_groups = [];

/* ------------------------------------------------------------------ chapter 3: biomes */
function chBiomes(D, data) {
  const E = ENTITY();
  const am = D.R["biome:amazon"], ce = D.R["biome:cerrado"], pa = D.R["biome:pantanal"];
  const lossAll = (r) => sum(r.loss_forest) + sum(r.loss_savanna) + sum(r.loss_wetland);
  const tot = lossAll(am) + lossAll(ce) + lossAll(pa);
  const cropTot = sum(am.crop_new) + sum(ce.crop_new) + sum(pa.crop_new);
  const p = $("#p-biomes");
  para(p, `The Legal Amazon is a political line, not an ecological one: it takes in the rainforest, a broad belt of Cerrado savanna in Mato Grosso, Tocantins and Maranhão, and a corner of the Pantanal. ${fmt.pct(lossAll(am) / tot)} of all native vegetation the model saw cleared since 2001/02 was in the Amazon biome, but only ${fmt.pct(sum(am.crop_new) / cropTot)} of the new cropland.`);
  para(p, `In the Cerrado part, ${fmt.int(sum(ce.loss_savanna))} km² of savanna went under the plough or the cattle, and ${fmt.int(sum(ce.crop_new))} km² of cropland appeared, much of it on land that was already open.`);
  const host = $("#f-biomes");
  const yrs = D.years.filter((y) => y >= 2003);
  for (const [key, name] of [["biome:amazon", "Amazon biome"], ["biome:cerrado", "Cerrado (inside the Legal Amazon)"]]) {
    const r = D.R[key];
    const clear = yrs.map((y) => r.loss_forest[D.iy(y)] + r.loss_savanna[D.iy(y)] + r.loss_wetland[D.iy(y)]);
    const crop = yrs.map((y) => r.crop_new[D.iy(y)]);
    const f = figure(host, {
      title: name,
      sub: "km² per crop year · native vegetation cleared (bars) and cropland first seen (line), same axis",
      legend: [{ label: "Native vegetation cleared", color: E.cleared }, { label: "New cropland", color: E.crop, line: true }],
      table: { head: ["Crop year", "Cleared km²", "New cropland km²"], rows: yrs.map((y, i) => [fmt.cy(y), fmt.int(clear[i]), fmt.int(crop[i])]) },
    });
    live(f.chart, (w) => clockChart(f.chart, { years: yrs, bars: { label: "Native vegetation cleared", values: clear, color: E.cleared }, lines: [{ label: "New cropland", values: crop, color: E.crop }], hatchYears: [2003, 2004, 2025, 2026], height: 280, xfmt: (y) => fmt.cy(y), width: w }));
  }
  // savanna check against PRODES Cerrado (MT + TO, both wholly inside the Legal Amazon)
  const pc = data.official.prodes_cerrado;
  if (pc.MT && pc.TO) {
    const yy = D.years.filter((y) => y >= 2013 && y <= 2025);
    const model = yy.map((y) => ["MT", "TO"].map((uf) => D.R[`state:${uf}`].loss_savanna[D.iy(y)]).reduce((a, b) => a + b, 0));
    const off = yy.map((y) => (pc.MT[String(y)] || 0) + (pc.TO[String(y)] || 0));
    const f = figure(host, {
      title: "Savanna clearing in Mato Grosso and Tocantins",
      sub: "km² per year · bars INPE PRODES Cerrado, line this model's savanna clearing",
      legend: [{ label: "PRODES Cerrado", color: E.prodes }, { label: "This model", color: E.savanna, line: true }],
      caption: `PRODES Cerrado is annual from 2013. The model counts savanna only inside the Cerrado and Pantanal biomes, where its savanna class is trustworthy. Totals 2013–2025: model ${fmt.int(sum(model))} km², PRODES ${fmt.int(sum(off))} km² (r = ${fmt.r(pearsonJS(model, off))}).`,
      table: { head: ["Year", "PRODES Cerrado km²", "Model km²"], rows: yy.map((y, i) => [y, fmt.int(off[i]), fmt.int(model[i])]) },
    });
    live(f.chart, (w) => clockChart(f.chart, { years: yy, bars: { label: "PRODES Cerrado", values: off, color: E.prodes }, lines: [{ label: "This model", values: model, color: E.savanna }], height: 280, width: w }));
  }
}

/* model (PRODES forest area) vs PRODES, 2005-2024, full run: ratio, r, NNLS same-year : previous-year */
function compareProdes(D, uf) {
  const yrs = D.years.filter((y) => y >= 2005 && y <= 2024);
  const reg = uf === "BR" ? D.la : D.R[`state:${uf}`];
  const m = yrs.map((y) => reg.loss_forest_pd[D.iy(y)]);
  const p0 = yrs.map((y) => D.prodes(uf, y)), p1 = yrs.map((y) => D.prodes(uf, y - 1));
  let a = 0, b = 0;
  const s11 = p0.reduce((t, v) => t + v * v, 0), s22 = p1.reduce((t, v) => t + v * v, 0), s12 = p0.reduce((t, v, i) => t + v * p1[i], 0);
  const y1 = p0.reduce((t, v, i) => t + v * m[i], 0), y2 = p1.reduce((t, v, i) => t + v * m[i], 0);
  const det = s11 * s22 - s12 * s12;
  if (det > 0) { a = (y1 * s22 - y2 * s12) / det; b = (y2 * s11 - y1 * s12) / det; }
  if (a < 0 || b < 0) { const aa = Math.max(y1 / s11, 0), bb = Math.max(y2 / s22, 0); const e1 = m.reduce((t, v, i) => t + (v - aa * p0[i]) ** 2, 0), e2 = m.reduce((t, v, i) => t + (v - bb * p1[i]) ** 2, 0); [a, b] = e1 <= e2 ? [aa, 0] : [0, bb]; }
  return { ratio: sum(m) / sum(p0), r: pearsonJS(m, p0), a, b };
}

function pearsonJS(a, b) {
  const n = a.length, ma = sum(a) / n, mb = sum(b) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  return sab / Math.sqrt(saa * sbb);
}

/* ------------------------------------------------------------------ chapter 4: states */
function chStates(D, data) {
  const E = ENTITY();
  const states = data.meta.states;
  const scores = Object.fromEntries(states.map((uf) => { const c = compareProdes(D, uf); return [uf, { ratio: c.ratio, r0: c.r }]; }));
  const p = $("#p-states");
  const sorted = [...states].sort((a, b) => sum(D.R[`state:${b}`].loss_forest) - sum(D.R[`state:${a}`].loss_forest));
  const mt = D.R["state:MT"], pa = D.R["state:PA"];
  para(p, `${STATE_NAMES[sorted[0]]} and ${STATE_NAMES[sorted[1]]} together account for ${fmt.pct((sum(D.R[`state:${sorted[0]}`].loss_forest) + sum(D.R[`state:${sorted[1]}`].loss_forest)) / sum(D.la.loss_forest))} of the forest the model saw cleared. Their paths split: Mato Grosso added ${fmt.int(sum(mt.crop_new))} km² of cropland, Pará ${fmt.int(sum(pa.crop_new))} km².`);
  para(p, "Each state below sets its own scale. The badge gives the model-to-PRODES ratio over 2005–2024 and the correlation of yearly totals; Pará, Mato Grosso and Rondônia tuned the rules, the other six were held out and test them.");
  const host = $("#f-comet");
  const statesData = states.map((uf) => {
    const r = D.R[`state:${uf}`];
    return { uf, name: STATE_NAMES[uf], x: cumsum(r.loss_forest.map((v) => v || 0)), y: cumsum(r.crop_new.map((v) => v || 0)) };
  });
  const f = figure(host, {
    title: "Forest cleared against cropland added, state by state",
    sub: "cumulative km² since 2001/02 · each path runs from 2001/02 to 2025/26",
    caption: "A path that runs flat and long cleared forest without planting it; a steep path planted without clearing much forest. Hover a path to follow one state.",
    table: { head: ["State", "Forest cleared km²", "Cropland added km²"], rows: statesData.map((s) => [s.name, fmt.int(s.x.at(-1)), fmt.int(s.y.at(-1))]) },
  });
  live(f.chart, (w) => comet(f.chart, { states: statesData, width: w, height: w < 560 ? 380 : 460 }));
  const mh = $("#f-multiples");
  const wrapM = el("div", "multiples");
  mh.append(wrapM);
  const yrs = D.years.filter((y) => y >= 2003 && y <= 2025);
  for (const uf of sorted) {
    const s = scores[uf];
    miniClock(wrapM, {
      title: STATE_NAMES[uf], badge: `${s.ratio.toFixed(2)}× · r ${s.r0.toFixed(2)} · ${CAL.has(uf) ? "tuned" : "held out"}`, held: !CAL.has(uf), years: yrs,
      bars: yrs.map((y) => D.prodes(uf, y)), line: yrs.map((y) => D.R[`state:${uf}`].loss_forest_pd[D.iy(y)]), colorBars: E.prodes, colorLine: E.cleared,
    });
  }
  const conab = data.official.conab_soy;
  const rows = sorted.map((uf) => {
    const r = D.R[`state:${uf}`], w = D.R[`whole:${uf}`];
    const soy25 = w.raw.soy[D.iy(2025)], c25 = conab[uf] ? conab[uf]["2025"] : null;
    const soyCell = !c25 ? "–" : soy25 > 0 ? `${(soy25 / c25).toFixed(2)}×` : "no crop class";
    return [STATE_NAMES[uf], fmt.int(r.area_km2), fmt.int(r.snap.forest[0]), fmt.int(sum(r.loss_forest)), fmt.pct(sum(r.loss_forest) / r.snap.forest[0], 1),
      fmt.int(r.snap.cropland[0]), fmt.int(r.snap.cropland.at(-1)), soyCell, `${scores[uf].ratio.toFixed(2)}×`, scores[uf].r0.toFixed(2)];
  });
  const ft = figure($("#f-statetable"), {
    title: "The nine states in numbers",
    sub: "Legal Amazon part of each state (Maranhão west of 44°W); soy compared with CONAB on whole states",
    caption: "Soy is the classifier's soy-system footprint, which counts every field in the rotation; CONAB reports planted area, so ratios above 1 are expected.",
  });
  ft.chart.append(buildTable({ head: ["State", "Area km²", "Forest 2001/02", "Forest cleared", "Share cleared", "Cropland 2001/02", "Cropland 2025/26", "Soy vs CONAB 2025", "Clearing vs PRODES", "r"], rows }));
  ft.chart.classList.add("table-wrap");
  ft.chart.style.maxHeight = "none";
}

/* ------------------------------------------------------------------ chapter 5: places */
function chPlaces(D, data, munis) {
  const E = ENTITY();
  const p = $("#p-places");
  const byLoss = [...munis].sort((a, b) => b.loss_total - a.loss_total);
  const byCrop = [...munis].sort((a, b) => b.crop_new_total - a.crop_new_total);
  para(p, `Twenty-five-kilometre squares show where clearing and planting overlap. The deep red squares along the southern and eastern rim are the arc of deforestation; the gold squares in Mato Grosso's plateaus are cropland that grew mostly on land opened before 2001/02. Where both are high, forest went to the plough within the record.`);
  para(p, `Among the ${munis.length} municipalities, ${byLoss[0].name} (${byLoss[0].uf}) lost the most forest, ${fmt.int(byLoss[0].loss_total)} km²; ${byCrop[0].name} (${byCrop[0].uf}) added the most cropland, ${fmt.int(byCrop[0].crop_new_total)} km².`);
  bivariateMap($("#f-biv"), D, data);
  // scatter
  const biomeColor = { 1: E.forest, 2: E.crop, 3: E.water };
  const search = el("div", "search");
  const input = el("input");
  input.type = "search";
  input.placeholder = "Find a municipality";
  input.setAttribute("aria-label", "Find a municipality");
  input.setAttribute("list", "muni-list");
  const dl = el("datalist");
  dl.id = "muni-list";
  for (const m of munis) { const o = el("option"); o.value = `${m.name} (${m.uf})`; dl.append(o); }
  search.append(input, dl);
  const fs = figure($("#f-scatter"), {
    title: "Every municipality: forest cleared against cropland added",
    sub: "km², 2001/02 to 2025/26, log scales · dot size is the area inside the Legal Amazon",
    legend: [{ label: "Mostly Amazon biome", color: biomeColor[1] }, { label: "Mostly Cerrado", color: biomeColor[2] }, { label: "Mostly Pantanal", color: biomeColor[3] }],
    controls: search,
    caption: "Upper left: cropland without much clearing. Lower right: clearing that stayed pasture. Municipalities with under 5 km² inside the Legal Amazon are left out.",
    table: () => ({ head: ["Municipality", "State", "Forest cleared km²", "Cropland added km²", "Area in Legal Amazon km²"], rows: byLoss.map((m) => [m.name, m.uf, fmt.int(m.loss_total), fmt.int(m.crop_new_total), fmt.int(m.la_km2)]) }),
  });
  let sc = null;
  live(fs.chart, (w) => { sc = muniScatter(fs.chart, { munis, colorOf: (m) => biomeColor[m.biome] || E.neutral, width: w, height: w < 560 ? 420 : 540 }); });
  input.addEventListener("change", () => {
    const m = munis.find((x) => `${x.name} (${x.uf})` === input.value);
    if (m && sc) sc.highlight(m);
  });
  // boards
  const boards = $("#f-boards");
  const board = (title, list, key, series, color) => {
    const b = el("div", "board");
    b.append(el("h3", null, title));
    const ol = el("ol");
    list.slice(0, 10).forEach((m, i) => {
      const li = el("li");
      const nm = el("span", "nm");
      const em = el("em", null, m.name);
      nm.append(em, document.createTextNode(` ${m.uf}`));
      li.append(el("span", "rank", String(i + 1)), nm, el("span", "val", `${fmt.int(m[key])} km²`), spark(m[series], color));
      ol.append(li);
    });
    b.append(ol);
    boards.append(b);
  };
  board("Most forest cleared", byLoss, "loss_total", "loss", E.cleared);
  board("Most cropland added", byCrop, "crop_new_total", "crop_new", E.crop);
  // protected land
  const host = $("#f-protect");
  const cats = [["unprotected", "Unprotected land"], ["indigenous", "Indigenous lands"], ["strict", "Strict protection units"], ["sustainable", "Sustainable-use units"]];
  for (const [bk, bn] of [["amazon", "Amazon biome"], ["cerrado", "Cerrado"]]) {
    const rows = cats.map(([k, l]) => {
      const r = D.R[`protect:${bk}:${k}`];
      const f0 = r.snap.forest[0] + r.snap.savanna[0] + r.snap.wetland[0];
      const lost = sum(r.loss_forest) + sum(r.loss_savanna) + sum(r.loss_wetland);
      return { label: l, value: f0 > 0 ? lost / f0 : 0, lost, f0 };
    });
    const f = figure(host, {
      title: `Clearing inside and outside protected land: ${bn}`,
      sub: "share of 2001/02 native vegetation cleared by 2025/26",
      caption: bk === "amazon" ? "Boundaries are today's; some units were created during the record. Pixels in both an Indigenous land and a unit count as Indigenous land." : "Protected areas cover little of the Cerrado inside the Legal Amazon.",
      table: { head: ["Land", "Native vegetation 2001/02 km²", "Cleared km²", "Share"], rows: rows.map((r) => [r.label, fmt.int(r.f0), fmt.int(r.lost), fmt.pct(r.value, 1)]) },
    });
    live(f.chart, (w) => hbars(f.chart, rows, [E.cleared, E.forest, E.forest, E.forest], w));
  }
}

function hbars(chart, rows, colors, width = 760) {
  const W = width, rowH = 26, H = rows.length * (rowH + 14) + 16, m = { l: W < 520 ? 150 : 190, r: 60 };
  const svg = svgFor(chart, W, H);
  const x = d3.scaleLinear().domain([0, d3.max(rows, (r) => r.value) * 1.1 || 1]).range([0, W - m.l - m.r]);
  const E = ENTITY();
  rows.forEach((r, i) => {
    const y = 8 + i * (rowH + 14);
    svg.append("text").attr("x", m.l - 10).attr("y", y + rowH / 2 + 4).attr("text-anchor", "end").attr("fill", E.ink).attr("font-size", 13).text(r.label);
    svg.append("rect").attr("x", m.l).attr("y", y).attr("height", rowH).attr("width", Math.max(1, x(r.value))).attr("rx", 3).attr("fill", colors[i] || E.neutral);
    svg.append("text").attr("x", m.l + x(r.value) + 6).attr("y", y + rowH / 2 + 4).attr("fill", E.ink2).attr("font-size", 12).text(fmt.pct(r.value, 1));
  });
}

function bivariateMap(host, D, data) {
  const g = data.grid25;
  const E = ENTITY();
  const BIV = [["#28312d", "#6a2a3c", "#e2384f"], ["#6d5b22", "#9b4a37", "#ef6a3a"], ["#e6b12b", "#f2a23a", "#ffe3a3"]];
  const lossCut = [0.02, 0.1], cropCut = [0.02, 0.1];
  const cls = (v, cut) => (v < cut[0] ? 0 : v < cut[1] ? 1 : 2);
  const legend = el("div", "biv-wrap");
  const sq = el("div", "biv-legend");
  for (let r = 2; r >= 0; r--) for (let c = 0; c < 3; c++) { const s = el("span"); s.style.background = BIV[r][c]; sq.append(s); }
  const lab = el("div", "small", "Across: forest cleared since 2001/02 (under 2%, 2–10%, over 10% of the square). Up: cropland added (same steps).");
  legend.append(sq, lab);
  const f = figure(host, {
    title: "Clearing and planting, square by square",
    sub: "25 km squares · share of each square cleared of forest and share turned to new cropland, 2001/02 to 2025/26",
    controls: legend,
    caption: "Red: cleared and left as pasture. Gold: new cropland without much clearing. Cream: forest cleared and planted within the record.",
    table: () => ({ head: ["Row", "Col", "Area km²", "Forest 2001/02 km²", "Forest cleared km²", "Cropland 2001/02 km²", "Cropland 2025/26 km²"], rows: g.cells.filter((c) => c[4] > 25 || c[6] - c[5] > 25).map((c) => c.map((v, i) => (i < 2 ? v : fmt.int(v)))) }),
  });
  const canvas = document.createElement("canvas");
  const s = 6;
  canvas.width = g.w * s;
  canvas.height = g.h * s;
  canvas.style.width = "100%";
  canvas.style.background = "#07120f";
  canvas.style.borderRadius = "6px";
  const ctx = canvas.getContext("2d");
  const byKey = new Map();
  for (const c of g.cells) {
    const [r, col, area, , loss, c02, c26] = c;
    const lc = cls(loss / area, lossCut), cc = cls(Math.max(c26 - c02, 0) / area, cropCut);
    ctx.fillStyle = BIV[cc][lc];
    ctx.fillRect(col * s, r * s, s - 0.6, s - 0.6);
    byKey.set(r * g.w + col, c);
  }
  f.chart.append(canvas);
  canvas.addEventListener("pointermove", (ev) => {
    const b = canvas.getBoundingClientRect();
    const col = Math.floor(((ev.clientX - b.left) / b.width) * g.w), r = Math.floor(((ev.clientY - b.top) / b.height) * g.h);
    const c = byKey.get(r * g.w + col);
    if (!c) { Tip.hide(); return; }
    Tip.show(ev, "25 km square", [
      { label: "forest cleared", value: `${fmt.int(c[4])} km² · ${fmt.pct(c[4] / c[2])}`, color: E.cleared },
      { label: "new cropland", value: `${fmt.int(Math.max(c[6] - c[5], 0))} km² · ${fmt.pct(Math.max(c[6] - c[5], 0) / c[2])}`, color: E.crop },
      { label: "forest in 2001/02", value: `${fmt.pct(c[3] / c[2])}`, color: E.forest },
    ]);
  });
  canvas.addEventListener("pointerleave", () => Tip.hide());
}

/* ------------------------------------------------------------------ chapter 6: lenses */
function chLenses(D, lenses) {
  const p = $("#p-lenses");
  para(p, "Six frontier squares, 50 km on a side, in Landsat true colour. Drag across each photo to compare the earliest and latest cloud-free dry-season scenes. Turn on an overlay to lay the classifier's own pixels, or INPE's PRODES clearings, over the photograph for any crop year.");
  const host = $("#lens-list");
  for (const L of lenses) {
    if (!Object.keys(L.epochs).length) continue;
    const lens = new Lens(host, L, D.years, BASE);
    const loss = L.series.cleared.at(-1), crop = L.series.crop.at(-1) - L.series.crop[0], f0 = L.series.forest[0], s0 = L.series.savanna[0];
    const veg = s0 > f0 ? `savanna and wetland covered ${fmt.int(s0)} km² and forest ${fmt.int(f0)} km²` : `forest covered ${fmt.int(f0)} km²`;
    lens.el.querySelector(".lens-text").textContent =
      `In 2001/02 ${veg} of this 2,500 km² square. By 2025/26 the model counts ${fmt.int(loss)} km² cleared since then and still not cropland, and ${fmt.int(Math.max(crop, 0))} km² of new cropland.`;
  }
}

/* ------------------------------------------------------------------ chapter 7: trust */
function chTrust(D, data) {
  const E = ENTITY();
  const p = $("#p-trust");
  const pix = D.la.pixel;
  const best = data.calibration.best;
  const gated = data.gates.filter((g) => g.pass !== null);
  para(p, `Before publishing, the build had to pass ${gated.length} checks written down in advance. ${gated.filter((g) => g.pass).length} passed. The ${gated.filter((g) => !g.pass).length} failures are listed with the rest, and the page reports ranges where a number was not stable.`);
  para(p, `Pixel by pixel against INPE's 30 m PRODES map, the model finds ${fmt.pct(pix.detected / Math.max(pix.prodes_cleared, 1))} of the MODIS pixels that PRODES shows at least half cleared since 2008, and dates ${fmt.pct(pix.dated / Math.max(pix.detected, 1))} of those within a year. ${fmt.pct(pix.events_on_old / Math.max(pix.events_late, 1))} of the model's post-2008 clearings sit on land PRODES had already counted as cleared by 2007: regrowth cleared again, which PRODES does not count.`);
  const host = $("#f-trust");
  const gf = figure(host, { title: "The publishing checks", sub: "pass or fail, with the measured value" });
  const list = el("div", "gates");
  for (const g of data.gates) {
    const row = el("div", "gate");
    const mark = g.pass === null ? el("span", "info", "·") : el("span", g.pass ? "ok" : "no", g.pass ? "✓" : "✕");
    mark.setAttribute("aria-label", g.pass === null ? "for information" : g.pass ? "passed" : "failed");
    row.append(mark, el("span", null, g.gate), el("span", "gv", g.shown));
    list.append(row);
  }
  gf.chart.append(list);
  const tbl = data.calibration.table.slice(0, 8);
  const cf = figure(host, {
    title: "Tuning the clearing rule",
    sub: `${data.calibration.table.length} rule settings scored on Pará, Mato Grosso and Rondônia; best: ${best.params}`,
    caption: "w and k: a clearing needs at least k of the next w valid years to read pasture, cropland or settlement. r: share of the earlier years that must read natural vegetation. The first grid's best sat on its strict edge, so it was extended once with three stricter settings.",
  });
  cf.chart.append(buildTable({ head: ["Setting", "Score", "PA ratio / r", "MT ratio / r", "RO ratio / r", "Legal Amazon ratio / r"],
    rows: tbl.map((t) => [t.params, t.objective.toFixed(3), ...["PA", "MT", "RO", "BR"].map((uf) => `${t.scores[uf].ratio.toFixed(2)} / ${t.scores[uf][`r${t.lag}`].toFixed(2)}`)]) }));
  cf.chart.classList.add("table-wrap");
  const notes = $("#notes");
  const note = (title, text) => { const d = el("div", "note-card"); d.append(el("b", null, title), el("p", null, text)); notes.append(d); };
  note("A pixel is 5.4 hectares", "MODIS pixels are 231 m across. Clearings smaller than about half a pixel are invisible, and a pixel flips only once most of it is open. The map's 1.25 km cells add up exact pixel counts but do not place them inside the cell.");
  note("The model's forest is not PRODES forest", "PRODES counts clear-cutting of primary forest only. The classifier's Forest class also includes old regrowth and the denser savanna woodland of Tocantins, Maranhão and southern Mato Grosso, so comparisons are made inside the PRODES forest area.");
  note("Gaps in the classifier", "Each state and year had its own model. Amazonas never had a crop class, Pará had no soy class before 2006, and four state-years (Amazonas 2002, Mato Grosso 2002, 2013 and 2020) used a generic experimental model; those years are treated as missing, not as evidence.");
  note("Classes the rules ignore", "Sugarcane (mostly misclassification in these states), planted forest (often babaçu palm), bare ground and water can neither start nor confirm a change. In Pará and the other rainforest states, the savanna class is treated the same way.");
  note("The last crop year is provisional", "2025/26 is a consensus of two classifier recipes, kept only where both agree, and a change first seen in 2025 or 2026 has too few later years to confirm it.");
  note("Cropland is a footprint", "The soy class covers every field in the soy rotation. Against CONAB planted area the 2025 ratio runs from 1.1 in Mato Grosso to 1.7 in Pará and higher in the small soy states.");
}

/* ------------------------------------------------------------------ footer */
function footer(data) {
  const f = $("#footer");
  const m = data.meta;
  const add = (t) => f.append(el("p", null, t));
  add(`Method: per-pixel trajectories over ${m.years.length} annual MODIS land-use maps (Terra MOD13Q1, 231 m, via Brazil Data Cube), one random-forest model per state and crop year trained on year-matched MapBiomas Collection 10 samples. A clearing needs ${m.params.k} of the next ${m.params.w} valid years in pasture, cropland or settlement, after at least ${Math.round(m.params.rpre * 100)}% natural years. Rule tuned on PRODES for Pará, Mato Grosso and Rondônia only.`);
  add("Sources: INPE PRODES Amazônia Legal raster 2025 (TerraBrasilis) and PRODES state series; IBGE Amazônia Legal 2024 outline and municipalities, IBGE biomes 1:250,000 (2019); FUNAI Indigenous lands and conservation units via TerraBrasilis; CONAB crop series; MapBiomas Collection 10 statistics; Landsat Collection 2 surface reflectance (USGS) via the Microsoft Planetary Computer; MODIS EVI composites via Brazil Data Cube.");
  add(`Inputs: class stack ${m.inputs.stack}, ${m.inputs.prodes_raster}, ${m.inputs.legal_amazon}, ${m.inputs.biomes}. Built ${m.built}.`);
  const links = el("p");
  links.append(document.createTextNode("Companion pages: "));
  const a1 = el("a", null, "Ground Truth");
  a1.href = "https://claude.ai/artifact/MAUQY3drSW2qTmYftgPR5m";
  const a2 = el("a", null, "Forest & Furrow");
  a2.href = "https://lfpmb.com/projects/forest-furrow";
  links.append(a1, document.createTextNode(" checks the national series against official data; "), a2, document.createTextNode(" tells the same story for all of Brazil."));
  f.append(links);
}

/* ------------------------------------------------------------------ navigation & theme */
function initNav() {
  const links = [...document.querySelectorAll(".toc a[href^='#']")];
  const byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  const setActive = (id) => {
    links.forEach((a) => a.classList.toggle("active", a === byId.get(id)));
  };
  const sections = [...byId.keys()].map((id) => document.getElementById(id)).filter(Boolean);
  if ("IntersectionObserver" in window && sections.length) {
    const obs = new IntersectionObserver(
      (entries) => {
        const vis = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (vis.length) setActive(vis[0].target.id);
      },
      { rootMargin: "-15% 0px -70% 0px", threshold: 0 },
    );
    sections.forEach((s) => obs.observe(s));
  }
  const btn = $("#theme-toggle");
  if (btn) {
    const isDark = () => {
      const explicit = document.documentElement.dataset.theme;
      if (explicit) return explicit === "dark";
      return matchMedia("(prefers-color-scheme: dark)").matches;
    };
    const syncLabel = () => { btn.textContent = isDark() ? "Light mode" : "Dark mode"; };
    syncLabel();
    btn.addEventListener("click", () => {
      document.documentElement.dataset.theme = isDark() ? "light" : "dark";
      syncLabel();
    });
  }
}

/* ------------------------------------------------------------------ boot */
async function main() {
  Tip.init();
  initNav();
  const [data, outlines, cells, munis, lenses] = await Promise.all([
    loadJSON("data.json"), loadJSON("outlines.json"), loadJSON("cells.json"), loadJSON("munis.json"), loadJSON("lenses.json").catch(() => []),
  ]);
  data_groups = data.meta.groups;
  $("#built-date").textContent = data.meta.built;
  const D = derive(data);
  initHero(data, outlines, cells, munis).catch((e) => console.error(e));
  KPI.init(D);
  const steps = [() => chLedger(D, data), () => chRelay(D, data), () => chBiomes(D, data), () => chStates(D, data), () => chPlaces(D, data, munis), () => chLenses(D, lenses), () => chTrust(D, data), () => footer(data)];
  for (const s of steps) { try { s(); } catch (e) { console.error(e); } }
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => location.reload());
}
main();
