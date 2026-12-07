// Screenshot the hero map in each mode, a zoomed view, and the swipe compare.
export default async function ({ evaluate, shot, sleep }) {
  const clip = await evaluate(`(() => { const r = document.querySelector('#atlas').getBoundingClientRect(); return { x: 0, y: r.top + scrollY, width: r.width, height: r.height }; })()`);
  const modes = ["Land use", "Year cleared", "Crops arrive", "Fate of cleared forest", "Greenness", "INPE PRODES"];
  for (const [i, label] of modes.entries()) {
    await evaluate(`[...document.querySelectorAll('#modes .chip')].find(b => b.textContent === ${JSON.stringify(label)}).click()`);
    await sleep(2500);
    await shot(`mode${i}`, clip);
  }
  // zoom into the BR-163 / Xingu frontier with land use, municipality borders and a hover readout
  await evaluate(`[...document.querySelectorAll('#modes .chip')][0].click()`);
  await evaluate(`(async () => { const m = HERO.map; const r = m.frame.getBoundingClientRect();
    const t = d3.zoomIdentity.translate(r.width/2, r.height/2).scale(m.k0 * 5).translate(-1700, -1080);
    d3.select(m.frame).call(m.zoom.transform, t);
    document.querySelector('#btn-munis').click();
    await new Promise(res => setTimeout(res, 1500));
    m.frame.dispatchEvent(new PointerEvent('pointermove', { clientX: r.left + r.width/2, clientY: r.top + r.height/2, bubbles: true, pointerType: 'mouse' }));
  })()`);
  await sleep(2500);
  await shot("zoom", clip);
  // swipe: year cleared, model vs PRODES
  await evaluate(`[...document.querySelectorAll('#modes .chip')][1].click()`);
  await evaluate(`HERO.map.fit()`);
  await evaluate(`(() => { document.querySelector('#cmp-what').value = 'prodes'; const c = document.querySelector('#cmp'); c.checked = true; c.dispatchEvent(new Event('change')); })()`);
  await sleep(3500);
  await shot("swipe", clip);
  const state = await evaluate(`JSON.stringify(HERO.map.state)`);
  console.log("STATE", state);
}
