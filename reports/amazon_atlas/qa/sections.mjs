// Screenshot each section, report WebGL state and probe the hero canvas.
export default async function ({ evaluate, shot, sleep }) {
  const info = await evaluate(`(() => {
    const m = window.HERO && HERO.map;
    const c = document.querySelector('#atlas canvas');
    return {
      webgl: !!(m && m.gl), level: m && m.level && m.level.key, maxTex: m && m.maxTex,
      canvas: c ? [c.width, c.height] : null, docH: document.documentElement.scrollHeight,
      overflowX: document.documentElement.scrollWidth > document.documentElement.clientWidth,
      figures: document.querySelectorAll('figure').length, svgs: document.querySelectorAll('figure svg').length,
      lenses: document.querySelectorAll('.lens').length, kpis: [...document.querySelectorAll('.kpi .v')].map(e => e.textContent),
    };
  })()`);
  console.log("INFO", JSON.stringify(info));
  // probe: render, then read back pixels at a few spots
  const probe = await evaluate(`(async () => {
    const m = HERO.map; if (!m || !m.gl) return null;
    await new Promise(r => setTimeout(r, 1500));
    m.draw();
    const gl = m.gl, w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const px = new Uint8Array(4 * w * h); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    let lit = 0; const hist = {};
    for (let i = 0; i < w * h; i += 7) { const a = px[i*4+3]; if (a > 0) { lit++; const k = [px[i*4]>>5, px[i*4+1]>>5, px[i*4+2]>>5].join(','); hist[k] = (hist[k]||0) + 1; } }
    const top = Object.entries(hist).sort((a,b)=>b[1]-a[1]).slice(0,8);
    return { w, h, litShare: lit / Math.ceil(w*h/7), top };
  })()`);
  console.log("PROBE", JSON.stringify(probe));
  await shot("hero");
  const sections = ["#kpis", "#ledger", "#relay", "#biomes", "#states", "#places", "#lenses", "#trust", "#footer"];
  for (const sel of sections) {
    const box = await evaluate(`(() => { const r = document.querySelector('${sel}').getBoundingClientRect(); return { x: 0, y: r.top + scrollY, width: document.documentElement.clientWidth, height: Math.min(r.height, 4200) }; })()`);
    await evaluate(`window.scrollTo(0, ${Math.max(0, box.y - 10)})`);
    await sleep(600);
    await shot(sel.slice(1), box);
  }
}
