export default async function ({ evaluate, shot, sleep }) {
  const r = await evaluate(`JSON.stringify({ inner: innerWidth, client: document.documentElement.clientWidth, scroll: document.documentElement.scrollWidth,
    vv: visualViewport && visualViewport.width, body: document.body.getBoundingClientRect().width,
    wide: [...document.querySelectorAll('body *')].filter(e => e.getBoundingClientRect().right > innerWidth + 1).slice(0, 8).map(e => e.tagName + '.' + e.className + ' ' + Math.round(e.getBoundingClientRect().right)) })`);
  console.log("VP", r);
  await evaluate(`window.scrollTo(0, document.querySelector('#ledger').getBoundingClientRect().top + scrollY + 640)`);
  await sleep(500);
  await shot("ledger_phone");
  await evaluate(`window.scrollTo(0, document.querySelector('#relay').getBoundingClientRect().top + scrollY + 700)`);
  await sleep(500);
  await shot("relay_phone");
  await evaluate(`window.scrollTo(0, document.querySelector('#lenses').getBoundingClientRect().top + scrollY + 200)`);
  await sleep(800);
  await shot("lens_phone");
}
