// Section screenshots: node sect.js <width> <scheme> <outdir> <name=selector[@index][:maxh]> ...
const {chromium} = require('playwright');
const fs = require('fs');
(async () => {
  const W = +process.argv[2] || 1200, scheme = process.argv[3] || 'light', out = process.argv[4];
  fs.mkdirSync(out, {recursive: true});
  const b = await chromium.launch();
  const ctx = await b.newContext({viewport: {width: W, height: 900}, colorScheme: scheme, deviceScaleFactor: 1});
  const p = await ctx.newPage();
  const errs = [];
  p.on('pageerror', e => errs.push(String(e)));
  p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
  // where cdn.plot.ly cannot be reached, set PLOTLY_JS to a local copy of plotly 2.35.2 (the pip package plotly 5.24.1 ships one
  // as plotly/package_data/plotly.min.js)
  if (process.env.PLOTLY_JS) await p.route('**/plotly-2.35.2.min.js', r => r.fulfill({path: process.env.PLOTLY_JS, contentType: 'application/javascript'}));
  await p.goto(process.env.REPORT_URL || 'http://localhost:8765/index.html', {waitUntil: 'networkidle'});
  await p.waitForTimeout(600);
  await p.evaluate(() => { document.querySelectorAll('img[loading="lazy"]').forEach(i => i.loading = 'eager'); if (window.__drawAll) window.__drawAll(); });
  await p.waitForTimeout(1500);
  for (let i = 0; i < 40; i++) { const left = await p.evaluate(() => [...document.images].filter(im => !im.complete).length); if (!left) break; await p.waitForTimeout(500); }
  await p.evaluate(() => Promise.all([...document.images].map(i => i.decode().catch(() => {}))));
  // hide the sticky nav so it does not cover element screenshots
  await p.addStyleTag({content: 'nav.toc, .toc{position:static !important}'});
  for (const spec of process.argv.slice(5)) {
    const [name, rest] = spec.split('=');
    const m = rest.match(/^(.*?)(?:@(\d+))?(?::(\d+))?$/);
    const sel = m[1], idx = +(m[2] || 0), maxh = +(m[3] || 0);
    const els = await p.$$(sel);
    if (!els[idx]) { console.log('missing', name, sel, idx, 'count', els.length); continue; }
    const box = await els[idx].boundingBox();
    if (!box) { console.log('nobox', name); continue; }
    const h = maxh ? Math.min(box.height, maxh) : box.height;
    await p.screenshot({path: `${out}/${name}_${W}_${scheme}.png`, fullPage: true, clip: {x: Math.max(0, box.x - 8), y: Math.max(0, box.y - 8), width: Math.min(W, box.width + 16), height: h + 16}});
    console.log(name, Math.round(box.width), Math.round(box.height));
  }
  console.log('ERRS', errs.length, errs.slice(0, 5).join(' | '));
  await b.close();
})();
