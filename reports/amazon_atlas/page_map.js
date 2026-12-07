/* AtlasMap: WebGL2 renderer for the per-cell land-use textures (see build/04_cells.py). */

const MAP_COLORS = {
  forest: "#1d6b43", savanna: "#2a8c80", pasture: "#7c62ab", cleared: "#ff4d57",
  crop: "#f5bb2e", water: "#2f6fcf", unknown: "#39403d", regrowth: "#8fd16a",
  dimForest: "#163a2a", dimOther: "#2a2c33", dimWater: "#16304f", prodesOld: "#6a5470",
};
// Year cleared: semantic heat; old clearing has cooled to wine, recent clearing glows.
const HEAT_STOPS = ["#4b0f2e", "#97203d", "#df3a3c", "#ff7a22", "#ffc53d", "#fff3b8"];
// Crop arrival: one-hue gold, dark (early) to bright (recent).
const GOLD_STOPS = ["#6e4c05", "#ffe27a"];
const PATH_COLORS = {
  "direct to crop": "#ff9f1c", "crop via pasture": "#f5bb2e", "crop, timing uncertain": "#c9a75a",
  pasture: "#a184d6", "other use": "#8a8f8c", regrew: "#8fd16a", provisional: "#fff3b8",
  unstable: "#4a504d", inconsistent: "#4a504d", none: "#000000",
};
const MODES = ["story", "cleared", "crops", "pathway", "greenness", "prodes"];

function hexToRgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
}
function heatColor(code) {
  const t = Math.max(0, Math.min(1, (code - 3) / 23)) * (HEAT_STOPS.length - 1);
  const i = Math.min(Math.floor(t), HEAT_STOPS.length - 2);
  const a = hexToRgb(HEAT_STOPS[i]), b = hexToRgb(HEAT_STOPS[i + 1]), f = t - i;
  return a.map((x, j) => x + (b[j] - x) * f);
}

const VERT = `#version 300 es
in vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }`;

const FRAG = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D uT0, uT1, uT2, uT3, uP0, uP1, uM;
uniform sampler2D uEvi;
uniform vec2 uCanvas; uniform vec3 uXf; uniform float uLevel; uniform ivec2 uTex; uniform ivec2 uTexM;
uniform float uSplitX; uniform ivec2 uModes; uniform vec2 uYears; uniform int uIsolate; uniform int uHover;
uniform int uFlags; uniform vec2 uEviSize;
uniform vec3 uPal[16]; uniform vec3 uHeat[6]; uniform vec3 uGold[2]; uniform vec3 uPath[10];
out vec4 o;
float hi(uint v){ return float(v >> 4u) / 15.0; }
float lo(uint v){ return float(v & 15u) / 15.0; }
float st3(float y, float a, float b, float c){ return a < 0.5 ? 0.0 : (step(a, y) + step(b, y) + step(c, y)) / 3.0; }
float hash(vec2 p){ p = fract(p * vec2(0.1031, 0.1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x); }
vec3 heat(float y){ float t = clamp((y - 3.0) / 23.0, 0.0, 1.0) * 5.0; int i = int(min(floor(t), 4.0)); return mix(uHeat[i], uHeat[i + 1], t - float(i)); }
vec3 gold(float y){ return mix(uGold[0], uGold[1], clamp((y - 3.0) / 23.0, 0.0, 1.0)); }
// pick a category from 8 shares, by dither threshold (or blend when thr < 0)
vec3 pick(float f[8], vec3 c[8], float thr, int iso, out int which){
  float tot = 0.0; for (int i = 0; i < 8; i++) tot += f[i];
  which = -1;
  if (tot <= 0.0) return vec3(0.0);
  if (thr < 0.0) {
    vec3 acc = vec3(0.0);
    for (int i = 0; i < 8; i++) { float w = f[i] / tot; vec3 col = c[i]; if (iso >= 0 && iso != i) col *= 0.22; acc += w * col; }
    return acc;
  }
  float cum = 0.0; float t = thr * tot;
  for (int i = 0; i < 8; i++) { cum += f[i]; if (t < cum) { which = i; return (iso >= 0 && iso != i) ? c[i] * 0.22 : c[i]; } }
  which = 7; return c[7];
}
vec4 cellColor(ivec2 cell, vec2 sub, int mode, float y, float thr){
  uvec4 t3 = texelFetch(uT3, cell, 0);
  float la = float(t3.g) / 255.0;
  if (la < 0.03) return vec4(0.0);
  uvec4 t0 = texelFetch(uT0, cell, 0), t1 = texelFetch(uT1, cell, 0), t2 = texelFetch(uT2, cell, 0);
  float forest0 = hi(t0.r), sav0 = lo(t0.r), anth0 = hi(t0.g), crop0 = lo(t0.g), water = hi(t0.b);
  float clF = lo(t0.b), clS = hi(t0.a), cropN = lo(t0.a), cropNC = hi(t1.r), regrew = lo(t1.r);
  float l1 = float(t1.g), l2 = float(t1.b), l3 = float(t1.a);
  float k1 = float(t2.r), k2 = float(t2.g), k3 = float(t2.b), g50 = float(t2.a);
  float cdfL = st3(y, l1, l2, l3), cdfK = st3(y, k1, k2, k3);
  float f[8]; vec3 c[8]; int which;
  for (int i = 0; i < 8; i++) { f[i] = 0.0; c[i] = vec3(0.0); }
  if (mode == 0) {
    float cf = clF * cdfL, cs = clS * cdfL, cn = cropN * cdfK, cnc = min(cropNC * cdfK, cf + cs);
    float rg = (g50 > 0.5 && y >= g50) ? min(regrew, cf) : 0.0;
    f[0] = max(forest0 - cf + rg, 0.0); f[1] = max(sav0 - cs, 0.0); f[2] = max(anth0 - max(cn - cnc, 0.0), 0.0);
    f[3] = max(cf + cs - cnc - rg, 0.0); f[4] = crop0 + cn; f[5] = water;
    c[0] = uPal[0]; c[1] = uPal[1]; c[2] = uPal[2]; c[3] = uPal[3]; c[4] = uPal[4]; c[5] = uPal[5];
  } else if (mode == 1) {
    float cl = clF + clS;
    f[0] = max(forest0 - clF, 0.0) + max(sav0 - clS, 0.0) * 0.0; f[1] = max(sav0 - clS, 0.0);
    f[2] = cl * (l1 > 0.5 && y >= l1 ? 1.0 / 3.0 : 0.0); f[3] = cl * (l2 > 0.5 && y >= l2 ? 1.0 / 3.0 : 0.0); f[4] = cl * (l3 > 0.5 && y >= l3 ? 1.0 / 3.0 : 0.0);
    f[5] = anth0 + crop0 + cl * (1.0 - cdfL); f[6] = water;
    c[0] = uPal[6]; c[1] = uPal[7] * 0.9; c[2] = heat(l1); c[3] = heat(l2); c[4] = heat(l3); c[5] = uPal[7]; c[6] = uPal[8];
  } else if (mode == 2) {
    f[0] = crop0; f[1] = cropN * (k1 > 0.5 && y >= k1 ? 1.0 / 3.0 : 0.0); f[2] = cropN * (k2 > 0.5 && y >= k2 ? 1.0 / 3.0 : 0.0); f[3] = cropN * (k3 > 0.5 && y >= k3 ? 1.0 / 3.0 : 0.0);
    f[4] = max(forest0 - clF * cdfL, 0.0); f[5] = max(1.0 - forest0 - water - crop0 - cropN * cdfK, 0.0); f[6] = water;
    c[0] = vec3(0.55, 0.47, 0.30); c[1] = gold(k1); c[2] = gold(k2); c[3] = gold(k3); c[4] = uPal[6]; c[5] = uPal[7]; c[6] = uPal[8];
  } else if (mode == 3) {
    int p = int(t3.r >> 4u);
    f[0] = clF; f[1] = max(forest0 - clF, 0.0); f[2] = max(1.0 - forest0 - water, 0.0); f[3] = water;
    c[0] = uPath[p]; c[1] = uPal[6]; c[2] = uPal[7]; c[3] = uPal[8];
  } else if (mode == 5) {
    if ((uFlags & 2) == 0) return vec4(0.0);
    uvec4 p0 = texelFetch(uP0, cell, 0), p1 = texelFetch(uP1, cell, 0);
    float pf = hi(p0.r), pd = lo(p0.r), pc = hi(p0.g), pn = lo(p0.g), ph = float(p1.g) / 255.0;
    float q1 = float(p0.b), q2 = float(p0.a), q3 = float(p1.r);
    float a1 = (q1 > 0.5 && y >= q1) ? 1.0 / 3.0 : 0.0, a2 = (q2 > 0.5 && y >= q2) ? 1.0 / 3.0 : 0.0, a3 = (q3 > 0.5 && y >= q3) ? 1.0 / 3.0 : 0.0;
    f[0] = max(pf - pc * (a1 + a2 + a3), 0.0); f[1] = pd; f[2] = pc * a1; f[3] = pc * a2; f[4] = pc * a3; f[5] = pn; f[6] = ph;
    c[0] = uPal[0]; c[1] = uPal[9]; c[2] = heat(q1); c[3] = heat(q2); c[4] = heat(q3); c[5] = uPal[1] * 0.75; c[6] = uPal[5];
  }
  vec3 col = pick(f, c, thr, mode == 0 ? uIsolate : -1, which);
  return vec4(col, clamp(la * 1.4, 0.0, 1.0));
}
void main(){
  vec2 frag = vec2(gl_FragCoord.x, uCanvas.y - gl_FragCoord.y);
  vec2 m = (frag - uXf.yz) / uXf.x;
  bool right = uSplitX >= 0.0 && frag.x > uSplitX;
  int mode = right ? uModes.y : uModes.x;
  float y = right ? uYears.y : uYears.x;
  if (mode == 4) {
    vec2 uv = m / 2.0 / uEviSize;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) { o = vec4(0.0); return; }
    vec4 e = texture(uEvi, uv);
    o = vec4(e.rgb * e.a, e.a);
  } else {
    vec2 t = m / uLevel;
    ivec2 cell = ivec2(floor(t));
    if (any(lessThan(cell, ivec2(0))) || any(greaterThanEqual(cell, uTex))) { o = vec4(0.0); return; }
    float cellPx = uXf.x * uLevel;
    vec4 col;
    if (cellPx >= 7.0) {
      vec2 sub = floor(fract(t) * 4.0);
      float thr = hash(vec2(cell) * 4.0 + sub + 0.5);
      col = cellColor(cell, sub, mode, y, thr);
    } else if (cellPx >= 1.0) {
      col = cellColor(cell, vec2(0.0), mode, y, -1.0);
    } else {
      vec4 acc = vec4(0.0);
      for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) {
        vec2 tt = t + (vec2(float(dx), float(dy)) - 0.5) * (0.5 / cellPx);
        ivec2 cc = clamp(ivec2(floor(tt)), ivec2(0), uTex - 1);
        acc += cellColor(cc, vec2(0.0), mode, y, -1.0);
      }
      col = acc / 4.0;
    }
    o = vec4(col.rgb * col.a, col.a);
  }
  // municipality borders and hover highlight (1.25 km ids)
  if ((uFlags & 4) != 0 && uXf.x >= 2.0) {
    ivec2 mc = ivec2(floor(m));
    if (all(greaterThanEqual(mc, ivec2(0))) && all(lessThan(mc, uTexM - 1))) {
      uvec4 a = texelFetch(uM, mc, 0);
      uint id = a.r + a.g * 256u;
      uvec4 bx = texelFetch(uM, mc + ivec2(1, 0), 0), by = texelFetch(uM, mc + ivec2(0, 1), 0);
      uint idx = bx.r + bx.g * 256u, idy = by.r + by.g * 256u;
      vec2 fr = fract(m);
      float edge = 1.0 / uXf.x;
      bool bxE = fr.x > 1.0 - edge && idx != id, byE = fr.y > 1.0 - edge && idy != id;
      if ((uFlags & 1) != 0 && (bxE || byE) && id > 0u) o = mix(o, vec4(0.92, 0.95, 0.93, 1.0), 0.35);
      if (uHover > 0 && int(id) == uHover) {
        o.rgb = mix(o.rgb, vec3(1.0), 0.18);
        if (bxE || byE) o = vec4(1.0, 0.95, 0.72, 1.0);
      } else if (uHover > 0 && (int(idx) == uHover && fr.x > 1.0 - edge || int(idy) == uHover && fr.y > 1.0 - edge)) {
        o = vec4(1.0, 0.95, 0.72, 1.0);
      }
    }
  }
}`;

/* Binary layers ship as base64 text of gzipped bytes (x.bin is published as x.b64.txt). */
async function fetchGz(url) {
  const res = await fetch(url.replace(/\.bin$/, ".b64.txt"));
  if (!res.ok) throw new Error(`could not load ${url} (${res.status})`);
  const txt = (await res.text()).trim();
  const raw = atob(txt);
  const gz = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) gz[i] = raw.charCodeAt(i);
  const stream = new Blob([gz]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function interleave(planar, n, planes) {
  const out = new Uint8Array(n * 4);
  for (let p = 0; p < planes; p++) {
    const off = p * n;
    for (let i = 0; i < n; i++) out[i * 4 + p] = planar[off + i];
  }
  return out;
}

class AtlasMap {
  constructor(root, { meta, outlines, labels, munis, onHover, onYear, baseUrl = "assets/" }) {
    this.root = root;
    this.meta = meta;
    this.base = baseUrl;
    this.onHover = onHover;
    this.onYear = onYear;
    this.frame = root.querySelector(".map-frame");
    this.canvas = this.frame.querySelector("canvas");
    this.svg = this.frame.querySelector("svg");
    this.state = { mode: 0, year: 26, compare: false, modeB: 0, yearB: 2, split: 0.5, isolate: -1, hover: 0, borders: false };
    this.levels = {};
    this.level = null;
    this.muni = null;
    this.prodes = null;
    this.evi = {};
    this.munis = munis;
    this.outlines = outlines;
    this.labels = labels;
    this.ready = this.init();
  }

  async init() {
    const gl = this.canvas.getContext("webgl2", { premultipliedAlpha: true, antialias: false, alpha: true });
    if (!gl) throw new Error("WebGL2 unavailable");
    this.gl = gl;
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    gl.useProgram(prog);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "p");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.u = {};
    for (const name of ["uT0", "uT1", "uT2", "uT3", "uP0", "uP1", "uM", "uEvi", "uCanvas", "uXf", "uLevel", "uTex", "uTexM",
      "uSplitX", "uModes", "uYears", "uIsolate", "uHover", "uFlags", "uEviSize", "uPal", "uHeat", "uGold", "uPath"]) {
      this.u[name] = gl.getUniformLocation(prog, name);
    }
    const pal = ["forest", "savanna", "pasture", "cleared", "crop", "water", "dimForest", "dimOther", "dimWater", "prodesOld"]
      .map((k) => hexToRgb(MAP_COLORS[k]));
    while (pal.length < 16) pal.push([0, 0, 0]);
    gl.uniform3fv(this.u.uPal, pal.flat());
    gl.uniform3fv(this.u.uHeat, HEAT_STOPS.map(hexToRgb).flat());
    gl.uniform3fv(this.u.uGold, GOLD_STOPS.map(hexToRgb).flat());
    gl.uniform3fv(this.u.uPath, this.meta.pathways.map((p) => hexToRgb(PATH_COLORS[p] || "#000000")).flat());
    ["uT0", "uT1", "uT2", "uT3", "uP0", "uP1", "uM", "uEvi"].forEach((n, i) => gl.uniform1i(this.u[n], i));
    this.maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    // placeholder textures so samplers are always complete
    this.blankU = this.texU(1, 1, new Uint8Array(4));
    this.blankF = this.texF(null);
    for (let i = 0; i < 7; i++) this.bindTex(i, this.blankU);
    this.bindTex(7, this.blankF, true);
    this.setupZoom();
    this.drawOverlays();
    new ResizeObserver(() => this.resize()).observe(this.frame);
    this.resize();
  }

  texU(w, h, data) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.activeTexture(gl.TEXTURE15);  // scratch unit, so creation never disturbs a sampler's binding
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8UI, w, h, 0, gl.RGBA_INTEGER, gl.UNSIGNED_BYTE, data);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  texF(img) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.activeTexture(gl.TEXTURE15);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    if (img) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  bindTex(unit, tex) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
  }

  async loadLevel(key) {
    const lv = this.meta.cells.levels[key];
    if (!lv || Math.max(lv.width, lv.height) > this.maxTex) return false;
    const n = lv.width * lv.height;
    const out = { key, width: lv.width, height: lv.height, scale: lv.cell_m / 1250, planes: {}, tex: {} };
    await Promise.all(["T0", "T1", "T2", "T3"].map(async (name) => {
      const raw = await fetchGz(this.base + lv.files[name].file);
      out.planes[name] = raw;
      out.tex[name] = this.texU(lv.width, lv.height, interleave(raw, n, 4));
    }));
    this.levels[key] = out;
    if (!this.level || out.scale < this.level.scale) this.useLevel(out);
    return true;
  }

  useLevel(lv) {
    this.level = lv;
    ["T0", "T1", "T2", "T3"].forEach((n, i) => this.bindTex(i, lv.tex[n]));
    if (this.prodes && this.prodes.key !== lv.key) {
      this.prodes = null;
      if (this.state.mode === 5 || (this.state.compare && this.state.modeB === 5)) this.loadProdes();
    }
    this.render();
  }

  async loadProdes() {
    if (this.prodes) return this.prodes;
    const key = this.level.key;
    const lv = this.meta.cells.levels[key];
    const n = lv.width * lv.height;
    const [p0, p1] = await Promise.all(["P0", "P1"].map((nm) => fetchGz(this.base + lv.files[nm].file)));
    this.prodes = { key, p0, p1 };
    this.bindTex(4, this.texU(lv.width, lv.height, interleave(p0, n, 4)));
    this.bindTex(5, this.texU(lv.width, lv.height, interleave(p1, n, 4)));
    this.render();
    return this.prodes;
  }

  async loadMuni() {
    if (this.muni) return this.muni;
    const lv = this.meta.cells.levels["1250"];
    if (!lv || !lv.files.M || Math.max(lv.width, lv.height) > this.maxTex) return null;
    const n = lv.width * lv.height;
    const raw = await fetchGz(this.base + lv.files.M.file);
    const rgba = new Uint8Array(n * 4);
    for (let i = 0; i < n; i++) { rgba[i * 4] = raw[i]; rgba[i * 4 + 1] = raw[n + i]; }
    this.muni = { raw, w: lv.width, h: lv.height };
    this.bindTex(6, this.texU(lv.width, lv.height, rgba));
    this.render();
    return this.muni;
  }

  async loadEvi(year) {
    if (this.evi[year]) return this.evi[year];
    const img = new Image();
    img.decoding = "async";
    img.src = `${this.base}evi/evi_${year}.webp`;
    await img.decode();
    const tex = this.texF(img);
    this.evi[year] = { tex, w: img.naturalWidth, h: img.naturalHeight };
    const keys = Object.keys(this.evi);
    if (keys.length > 6) {  // keep memory modest on phones
      const drop = keys.find((k) => +k !== year && +k !== this.state.year + 2000);
      if (drop) { this.gl.deleteTexture(this.evi[drop].tex); delete this.evi[drop]; }
    }
    return this.evi[year];
  }

  eviYear(code) { return code + 2000 === 2026 ? 2026 : code + 2000; }

  setupZoom() {
    const W = this.meta.cells.levels["1250"].width, H = this.meta.cells.levels["1250"].height;
    this.mapW = W;
    this.mapH = H;
    this.zoom = d3.zoom()
      .scaleExtent([0.2, 40])
      .on("zoom", (ev) => { this.t = ev.transform; this.render(); this.updateOverlays(); });
    d3.select(this.frame).call(this.zoom).on("dblclick.zoom", null);
    this.frame.addEventListener("pointermove", (e) => this.hover(e));
    this.frame.addEventListener("pointerleave", () => { this.state.hover = 0; this.render(); this.onHover?.(null); });
    this.frame.addEventListener("click", (e) => this.hover(e, true));
  }

  fit() {
    const r = this.frame.getBoundingClientRect();
    const k = Math.min(r.width / this.mapW, r.height / this.mapH) * 0.98;
    const t = d3.zoomIdentity.translate((r.width - this.mapW * k) / 2, (r.height - this.mapH * k) / 2).scale(k);
    this.k0 = k;
    this.zoom.scaleExtent([k * 0.9, k * 28]);
    this.zoom.translateExtent([[-this.mapW * 0.1, -this.mapH * 0.1], [this.mapW * 1.1, this.mapH * 1.1]]);
    d3.select(this.frame).call(this.zoom.transform, t);
  }

  resize() {
    const r = this.frame.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.dpr = dpr;
    this.canvas.width = Math.round(r.width * dpr);
    this.canvas.height = Math.round(r.height * dpr);
    if (!this.t) this.fit();
    else this.render();
    this.updateOverlays();
  }

  async setYear(code) {
    this.state.year = code;
    if (this.state.mode === 4) {
      try { await this.loadEvi(this.eviYear(code)); } catch (e) { /* frame missing */ }
    }
    this.render();
    this.onYear?.(code);
  }

  async setMode(mode) {
    this.state.mode = mode;
    if (mode === 5 || this.state.modeB === 5) await this.loadProdes();
    if (mode === 4) await this.loadEvi(this.eviYear(this.state.year)).catch(() => {});
    this.render();
  }

  async setCompare(on, modeB, yearB) {
    this.state.compare = on;
    if (modeB !== undefined) this.state.modeB = modeB;
    if (yearB !== undefined) this.state.yearB = yearB;
    if (on && this.state.modeB === 5) await this.loadProdes();
    if (on && this.state.modeB === 4) await this.loadEvi(this.eviYear(this.state.yearB)).catch(() => {});
    this.render();
  }

  render() {
    if (!this.gl || !this.level || !this.t) return;
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = 0; this.draw(); });
  }

  draw() {
    const gl = this.gl, s = this.state, dpr = this.dpr, t = this.t;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(this.u.uCanvas, this.canvas.width, this.canvas.height);
    gl.uniform3f(this.u.uXf, t.k * dpr, t.x * dpr, t.y * dpr);
    gl.uniform1f(this.u.uLevel, this.level.scale);
    gl.uniform2i(this.u.uTex, this.level.width, this.level.height);
    gl.uniform2i(this.u.uTexM, this.muni ? this.muni.w : 1, this.muni ? this.muni.h : 1);
    gl.uniform1f(this.u.uSplitX, s.compare ? s.split * this.canvas.width : -1);
    gl.uniform2i(this.u.uModes, s.mode, s.compare ? s.modeB : s.mode);
    gl.uniform2f(this.u.uYears, s.year, s.compare ? s.yearB : s.year);
    gl.uniform1i(this.u.uIsolate, s.isolate);
    gl.uniform1i(this.u.uHover, s.hover);
    const prodesOk = this.prodes && this.prodes.key === this.level.key;
    gl.uniform1i(this.u.uFlags, (s.borders ? 1 : 0) | (prodesOk ? 2 : 0) | (this.muni ? 4 : 0));
    const ev = this.evi[this.eviYear(s.mode === 4 ? s.year : s.yearB)] || this.evi[this.eviYear(s.year)];
    if (ev) { this.bindTex(7, ev.tex); gl.uniform2f(this.u.uEviSize, ev.w, ev.h); }
    else gl.uniform2f(this.u.uEviSize, 1, 1);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  /* ---------------- overlays (SVG, map units = 1.25 km cells) */
  drawOverlays() {
    const svg = d3.select(this.svg);
    const g = svg.append("g").attr("class", "ovl");
    this.ovl = g;
    const add = (cls, d) => g.append("g").attr("class", cls).append("path").attr("d", d);
    this.layers = {
      ti: add("ovl-ti", this.outlines.indigenous),
      uc: add("ovl-uc", this.outlines.conservation),
      states: g.append("g").attr("class", "ovl-states"),
      biome: add("ovl-biome", this.outlines.biome_edge),
      la: add("ovl-la", this.outlines.legal_amazon),
    };
    for (const [uf, d] of Object.entries(this.outlines.states)) this.layers.states.append("path").attr("d", d).attr("data-uf", uf);
    this.layers.ti.node().parentNode.style.display = "none";
    this.layers.uc.node().parentNode.style.display = "none";
    this.labelLayer = svg.append("g").attr("class", "labels");
  }

  showLayer(name, on) {
    const node = this.layers[name].node();
    (node.tagName === "g" ? node : node.parentNode).style.display = on ? "" : "none";
  }

  updateOverlays() {
    if (!this.t || !this.ovl) return;
    const t = this.t;
    this.ovl.attr("transform", `translate(${t.x},${t.y}) scale(${t.k})`);
    const k = t.k / (this.k0 || t.k);
    const lab = this.labels.filter((l) => (l.minZoom || 0) <= k);
    const sel = this.labelLayer.selectAll("g.l").data(lab, (d) => d.text);
    sel.exit().remove();
    const ent = sel.enter().append("g").attr("class", "l");
    ent.filter((d) => d.kind === "town").append("circle").attr("class", "town-dot").attr("r", 2.6);
    ent.append("text").attr("class", (d) => `lbl lbl-${d.kind}`)
      .attr("x", (d) => (d.kind === "town" ? 5 : 0)).attr("y", (d) => (d.kind === "town" ? 4 : 0))
      .attr("text-anchor", (d) => (d.kind === "town" ? "start" : "middle"))
      .attr("transform", (d) => (d.rotate ? `rotate(${d.rotate})` : null))
      .text((d) => d.text);
    ent.merge(sel).attr("transform", (d) => `translate(${t.x + d.x * t.k},${t.y + d.y * t.k})`);
  }

  /* ---------------- hover readout */
  cellAt(e) {
    const r = this.frame.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    const mx = (px - this.t.x) / this.t.k, my = (py - this.t.y) / this.t.k;
    return { mx, my, px, py, rx: px / r.width };
  }

  async hover(e, click = false) {
    if (!this.level || !this.t) return;
    if (e.pointerType === "touch" && !click) return;
    const { mx, my, rx } = this.cellAt(e);
    if (!this.muni) this.loadMuni().then(() => this.render());
    const lv = this.level;
    const cx = Math.floor(mx / lv.scale), cy = Math.floor(my / lv.scale);
    if (cx < 0 || cy < 0 || cx >= lv.width || cy >= lv.height) { this.onHover?.(null); return; }
    const n = lv.width * lv.height, i = cy * lv.width + cx;
    const P = lv.planes;
    const la = P.T3[n + i];
    if (la < 8) { this.state.hover = 0; this.render(); this.onHover?.(null); return; }
    let muni = 0;
    if (this.muni) {
      const mxi = Math.floor(mx), myi = Math.floor(my);
      if (mxi >= 0 && myi >= 0 && mxi < this.muni.w && myi < this.muni.h) {
        const j = myi * this.muni.w + mxi;
        muni = this.muni.raw[j] + 256 * this.muni.raw[this.muni.w * this.muni.h + j];
      }
    }
    if (muni !== this.state.hover) { this.state.hover = muni; this.render(); }
    const right = this.state.compare && rx > this.state.split;
    const cell = {
      forest0: (P.T0[i] >> 4) / 15, sav0: (P.T0[i] & 15) / 15, anth0: (P.T0[n + i] >> 4) / 15, crop0: (P.T0[n + i] & 15) / 15,
      water: (P.T0[2 * n + i] >> 4) / 15, clF: (P.T0[2 * n + i] & 15) / 15, clS: (P.T0[3 * n + i] >> 4) / 15, cropN: (P.T0[3 * n + i] & 15) / 15,
      cropNC: (P.T1[i] >> 4) / 15, regrew: (P.T1[i] & 15) / 15, l: [P.T1[n + i], P.T1[2 * n + i], P.T1[3 * n + i]],
      k: [P.T2[i], P.T2[n + i], P.T2[2 * n + i]], g50: P.T2[3 * n + i], path: P.T3[i] >> 4, orig: P.T3[i] & 15,
      state: P.T3[2 * n + i] >> 4, biome: P.T3[2 * n + i] & 15, protect: P.T3[3 * n + i],
    };
    this.onHover?.({ cell, muni, year: right ? this.state.yearB : this.state.year, mode: right ? this.state.modeB : this.state.mode, mx, my, click });
  }
}

/* shares at a given year for a decoded cell (mirrors the shader's land-story branch) */
function cellShares(c, y) {
  const st3 = (a, b, d) => (a < 1 ? 0 : ((y >= a) + (y >= b) + (y >= d)) / 3);
  const cdfL = st3(...c.l), cdfK = st3(...c.k);
  const cf = c.clF * cdfL, cs = c.clS * cdfL, cn = c.cropN * cdfK, cnc = Math.min(c.cropNC * cdfK, cf + cs);
  const rg = c.g50 > 0 && y >= c.g50 ? Math.min(c.regrew, cf) : 0;
  const f = {
    forest: Math.max(c.forest0 - cf + rg, 0), savanna: Math.max(c.sav0 - cs, 0), pasture: Math.max(c.anth0 - Math.max(cn - cnc, 0), 0),
    cleared: Math.max(cf + cs - cnc - rg, 0), crop: c.crop0 + cn, water: c.water,
  };
  const tot = Object.values(f).reduce((a, b) => a + b, 0) || 1;
  for (const k in f) f[k] /= tot;
  return f;
}
