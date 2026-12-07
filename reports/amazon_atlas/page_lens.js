/* Frontier lenses: Landsat epochs with a swipe, plus an "X-ray" of the classifier or PRODES. */

const RAW_CLASS_COLORS = {
  0: null, 1: "#2a8c80", 2: "#1d6b43", 3: "#7c62ab", 4: "#5c6b2a", 5: "#f5bb2e", 6: "#e0559d", 7: "#2f6fcf", 8: "#3aa6b8",
  9: "#2a8c80", 10: "#f5bb2e", 11: "#f5bb2e", 12: "#f5bb2e", 13: "#f5bb2e", 14: "#38c6e8", 15: "#9b6b3a", 16: "#ff9fd0",
  17: "#ff6b6b", 18: "#d8c08a",
};
const DECODED_COLORS = { 0: null, 1: "#1d6b43", 2: "#2a8c80", 3: "#3aa6b8", 4: "#7c62ab", 5: "#ff4d57", 6: "#f5bb2e", 7: "#2f6fcf", 8: "#8fd16a" };

function rgbaOf(hex, a = 255) {
  if (!hex) return [0, 0, 0, 0];
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255, a];
}

class Lens {
  constructor(host, lens, years, base = "assets/") {
    this.lens = lens;
    this.years = years;
    this.base = `${base}lens/${lens.id}/`;
    this.host = host;
    this.state = { a: null, b: null, split: 0.5, layer: "none", year: years.length - 1, opacity: 0.75 };
    this.cache = {};
    this.build();
  }

  build() {
    const L = this.lens;
    const epochs = Object.keys(L.epochs).sort();
    this.state.a = epochs[0];
    this.state.b = epochs.at(-1);
    const el = document.createElement("article");
    el.className = "lens";
    el.innerHTML = `
      <div class="lens-view" tabindex="0" aria-label="${L.title}: drag to compare satellite images">
        <img class="ep-a" alt="" draggable="false" loading="lazy" decoding="async">
        <img class="ep-b" alt="" draggable="false" loading="lazy" decoding="async">
        <canvas class="xray" width="1000" height="1000"></canvas>
        <span class="tag tag-a" style="left:10px"></span>
        <span class="tag tag-b" style="right:10px"></span>
        <div class="swipe-handle" style="left:50%"></div>
        <div class="scalebar"><i></i>10 km</div>
      </div>
      <div class="lens-side">
        <div><h3></h3><div class="place"></div></div>
        <p class="lens-text"></p>
        <div class="lens-ctl">
          <label>Left image <select class="sel-a"></select><span></span></label>
          <label>Right image <select class="sel-b"></select><span></span></label>
          <label>Overlay <select class="sel-layer">
            <option value="none">None, just the photos</option>
            <option value="decoded">Land-use story (filtered)</option>
            <option value="raw">Classifier, raw labels</option>
            <option value="prodes">INPE PRODES clearings</option>
          </select><span></span></label>
          <label>Overlay year <input class="rng-year" type="range" min="0" max="${this.years.length - 1}" value="${this.years.length - 1}"><span class="out-year num"></span></label>
          <label>Opacity <input class="rng-op" type="range" min="0" max="100" value="75"><span class="out-op num"></span></label>
        </div>
        <div class="lens-chart"></div>
        <p class="small lens-src"></p>
      </div>`;
    this.host.append(el);
    this.el = el;
    const q = (s) => el.querySelector(s);
    q("h3").textContent = L.title;
    q(".place").textContent = L.place;
    for (const sel of [q(".sel-a"), q(".sel-b")]) {
      for (const ep of epochs) {
        const o = document.createElement("option");
        o.value = ep;
        o.textContent = `${L.epochs[ep].date.slice(0, 4)} · ${L.epochs[ep].platform.replace("landsat-", "Landsat ")}`;
        sel.append(o);
      }
    }
    q(".sel-a").value = this.state.a;
    q(".sel-b").value = this.state.b;
    q(".sel-a").addEventListener("change", (e) => { this.state.a = e.target.value; this.drawImages(); });
    q(".sel-b").addEventListener("change", (e) => { this.state.b = e.target.value; this.drawImages(); });
    q(".sel-layer").addEventListener("change", (e) => { this.state.layer = e.target.value; this.drawXray(); });
    q(".rng-year").addEventListener("input", (e) => { this.state.year = +e.target.value; this.drawXray(); });
    q(".rng-op").addEventListener("input", (e) => { this.state.opacity = e.target.value / 100; this.drawXray(); });
    const view = q(".lens-view");
    const handle = q(".swipe-handle");
    const setSplit = (clientX) => {
      const b = view.getBoundingClientRect();
      this.state.split = Math.max(0.02, Math.min(0.98, (clientX - b.left) / b.width));
      this.applySplit();
    };
    let drag = false;
    view.addEventListener("pointerdown", (e) => { drag = true; view.setPointerCapture(e.pointerId); setSplit(e.clientX); });
    view.addEventListener("pointermove", (e) => { if (drag) setSplit(e.clientX); });
    view.addEventListener("pointerup", () => { drag = false; });
    view.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        this.state.split = Math.max(0.02, Math.min(0.98, this.state.split + (e.key === "ArrowLeft" ? -0.05 : 0.05)));
        this.applySplit();
        e.preventDefault();
      }
    });
    this.handle = handle;
    this.drawImages();
    this.drawChart();
    this.drawXray();
    const src = Object.entries(L.epochs).map(([, v]) => `${v.platform.replace("landsat-", "Landsat ")} ${v.date}`).join(", ");
    q(".lens-src").textContent = `Scenes: ${src}. Collection 2 surface reflectance via the Microsoft Planetary Computer, one fixed stretch for every image. Square is 50 × 50 km.`;
  }

  applySplit() {
    const pct = (this.state.split * 100).toFixed(2);
    this.el.querySelector(".ep-b").style.clipPath = `inset(0 0 0 ${pct}%)`;
    this.handle.style.left = `${pct}%`;
  }

  drawImages() {
    const q = (s) => this.el.querySelector(s);
    const L = this.lens;
    q(".ep-a").src = `${this.base}landsat_${this.state.a}.webp`;
    q(".ep-b").src = `${this.base}landsat_${this.state.b}.webp`;
    q(".ep-a").alt = `Landsat true colour, ${L.epochs[this.state.a].date}`;
    q(".ep-b").alt = `Landsat true colour, ${L.epochs[this.state.b].date}`;
    q(".tag-a").textContent = L.epochs[this.state.a].date.slice(0, 4);
    q(".tag-b").textContent = L.epochs[this.state.b].date.slice(0, 4);
    this.applySplit();
  }

  async layerData(kind) {
    if (this.cache[kind]) return this.cache[kind];
    const file = { raw: "classes.bin", decoded: "decoded.bin", prodes: "prodes.bin" }[kind];
    const bytes = await fetchGz(this.base + file);
    this.cache[kind] = bytes;
    return bytes;
  }

  async drawXray() {
    const q = (s) => this.el.querySelector(s);
    const yr = this.years[this.state.year];
    q(".out-year").textContent = fmt.cy(yr);
    q(".out-op").textContent = `${Math.round(this.state.opacity * 100)}%`;
    const canvas = q("canvas.xray");
    const ctx = canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const kind = this.state.layer;
    if (kind === "none") return;
    const bytes = await this.layerData(kind);
    if (kind !== this.state.layer) return;
    const meta = kind === "prodes" ? this.lens.prodes : this.lens.classes;
    const w = meta.w, h = meta.h, n = w * h;
    const img = new ImageData(w, h);
    const a = Math.round(255 * this.state.opacity);
    if (kind === "prodes") {
      const code = yr - 2000;
      for (let i = 0; i < n; i++) {
        const v = bytes[i];
        let c = null;
        if (v === 7) c = [122, 92, 132, a];
        else if (v >= 8 && v <= 25 && v <= code) c = [...heatColor(v).map((x) => Math.round(255 * x)), a];
        else if (v >= 50 && v <= 65 && v - 42 <= code) c = [...heatColor(v - 42).map((x) => Math.round(255 * x)), a];
        else if (v === 91) c = [47, 111, 207, Math.round(a * 0.7)];
        if (c) img.data.set(c, i * 4);
      }
    } else {
      const t = this.state.year;
      const pal = kind === "raw" ? RAW_CLASS_COLORS : DECODED_COLORS;
      const lut = new Uint8ClampedArray(256 * 4);
      for (let k = 0; k < 256; k++) lut.set(rgbaOf(pal[k] || null, a), k * 4);
      const off = t * n;
      for (let i = 0; i < n; i++) { const k = bytes[off + i] * 4; img.data[i * 4] = lut[k]; img.data[i * 4 + 1] = lut[k + 1]; img.data[i * 4 + 2] = lut[k + 2]; img.data[i * 4 + 3] = lut[k + 3]; }
    }
    const off = new OffscreenCanvas(w, h);
    off.getContext("2d").putImageData(img, 0, 0);
    const [ax, bx, cx, ay, by, cy] = meta.affine;
    const e = cx - 0.5 * (ax + bx) + 0.5, f = cy - 0.5 * (ay + by) + 0.5;
    ctx.imageSmoothingEnabled = false;
    ctx.setTransform(ax, ay, bx, by, e, f);
    ctx.drawImage(off, 0, 0);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }

  drawChart() {
    const s = this.lens.series;
    const E = ENTITY();
    const host = this.el.querySelector(".lens-chart");
    const { chart } = figure(host, {
      title: "Inside this square",
      sub: "km², land-use story from the filtered classifier",
      legend: [
        { label: "Forest", color: E.forest }, { label: "Savanna and wetland", color: E.savanna }, { label: "Pasture at start", color: E.pasture },
        { label: "Cleared since 2001/02", color: E.cleared }, { label: "Cropland", color: E.crop },
      ],
      table: () => ({ head: ["Crop year", "Forest", "Savanna", "Pasture at start", "Cleared", "Cropland"],
        rows: this.years.map((y, i) => [fmt.cy(y), fmt.int(s.forest[i]), fmt.int(s.savanna[i]), fmt.int(s.pasture_start[i]), fmt.int(s.cleared[i]), fmt.int(s.crop[i])]) }),
    });
    live(chart, (w) => stackedArea(chart, {
      years: this.years, height: 220, width: w,
      series: [
        { key: "forest", label: "Forest", color: E.forest, values: s.forest },
        { key: "savanna", label: "Savanna and wetland", color: E.savanna, values: s.savanna },
        { key: "pasture", label: "Pasture at start", color: E.pasture, values: s.pasture_start },
        { key: "cleared", label: "Cleared since 2001/02", color: E.cleared, values: s.cleared },
        { key: "crop", label: "Cropland", color: E.crop, values: s.crop },
      ],
    }));
  }
}
