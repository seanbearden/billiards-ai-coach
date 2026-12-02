// Render check: node check.js <width> <scheme> <outdir> [ids...]
const {chromium} = require('playwright');
const fs = require('fs');
(async () => {
  const W = +process.argv[2] || 1200;
  const scheme = process.argv[3] || 'light';
  const out = process.argv[4] || 'render_check';
  const only = process.argv.slice(5);
  fs.mkdirSync(out, {recursive: true});
  const b = await chromium.launch();
  const ctx = await b.newContext({viewport: {width: W, height: 900}, colorScheme: scheme, deviceScaleFactor: 1});
  const p = await ctx.newPage();
  const errs = [];
  p.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') errs.push(m.type() + ': ' + m.text()); });
  p.on('pageerror', e => errs.push('pageerror: ' + String(e) + '\n' + (e.stack || '')));
  p.on('requestfailed', r => errs.push('requestfailed: ' + r.url()));
  // where cdn.plot.ly cannot be reached, set PLOTLY_JS to a local copy of plotly 2.35.2 (the pip package plotly 5.24.1 ships one
  // as plotly/package_data/plotly.min.js)
  if (process.env.PLOTLY_JS) await p.route('**/plotly-2.35.2.min.js', r => r.fulfill({path: process.env.PLOTLY_JS, contentType: 'application/javascript'}));
  await p.goto(process.env.REPORT_URL || 'http://localhost:8765/index.html', {waitUntil: 'networkidle'});
  await p.waitForTimeout(800);
  const has = await p.evaluate(() => typeof window.__drawAll);
  if (has === 'function') await p.evaluate(() => window.__drawAll());
  await p.waitForTimeout(2500);
  // force lazy images to load
  await p.evaluate(() => { document.querySelectorAll('img[loading="lazy"]').forEach(i => i.loading = 'eager'); });
  await p.waitForTimeout(1500);
  const info = await p.evaluate(() => {
    const r = {};
    r.h = document.body.scrollHeight;
    r.sw = document.documentElement.scrollWidth;
    r.cw = document.documentElement.clientWidth;
    r.plots = [...document.querySelectorAll('.plot')].map(e => ({id: e.id, drawn: !!e.querySelector('.main-svg'), h: e.offsetHeight, w: e.offsetWidth, txt: e.querySelector('.main-svg') ? '' : e.textContent.slice(0, 80)}));
    r.legends = [...document.querySelectorAll('[id^="lg-"]')].map(e => ({id: e.id, n: e.children.length, txt: e.textContent.slice(0, 60)}));
    r.tables = [...document.querySelectorAll('[id^="tbl"]')].map(e => ({id: e.id, rows: e.querySelectorAll('tr').length}));
    r.imgs = [...document.images].filter(i => !i.complete || i.naturalWidth === 0).map(i => i.getAttribute('src'));
    // elements wider than the viewport
    r.wide = [...document.querySelectorAll('main *')].filter(e => e.getBoundingClientRect().right > document.documentElement.clientWidth + 1 && !e.closest('.tablewrap') && !e.closest('.main-svg') && !e.closest('.js-plotly-plot')).slice(0, 15).map(e => e.tagName + '.' + e.className + '#' + e.id + ' ' + Math.round(e.getBoundingClientRect().right));
    r.faces = document.getElementById('faces') ? document.getElementById('faces').children.length : -1;
    return r;
  });
  console.log(JSON.stringify(info, null, 0));
  console.log('ERRS', errs.length, errs.slice(0, 30).join('\n'));
  const ids = only.length ? only : info.plots.map(x => x.id);
  for (const id of ids) {
    const el = await p.$('#' + id);
    if (!el) { console.log('missing el', id); continue; }
    // capture the surrounding .chart card if there is one
    const card = await el.evaluateHandle(e => e.closest('.chart') || e);
    try { await card.asElement().screenshot({path: `${out}/${id}_${W}_${scheme}.png`}); } catch (e) { console.log('shot fail', id, String(e).slice(0, 100)); }
  }
  if (!only.length) await p.screenshot({path: `${out}/full_${W}_${scheme}.png`, fullPage: true});
  await b.close();
})();
