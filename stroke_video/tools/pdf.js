// Print version of a built report page: node pdf.js <out.pdf> [width px]   (env REPORT_URL, PLOTLY_JS as in tools/check.js)
// Every chart is drawn and every image loaded first; cards, figures, table rows and charts are not split across pages.
const {chromium} = require('playwright');
(async () => {
  const out = process.argv[2] || 'report.pdf';
  const W = +process.argv[3] || 1100;
  const b = await chromium.launch();
  const ctx = await b.newContext({viewport: {width: W, height: 900}, colorScheme: 'light', deviceScaleFactor: 1});
  const p = await ctx.newPage();
  const errs = [];
  p.on('pageerror', e => errs.push('pageerror: ' + String(e)));
  p.on('requestfailed', r => errs.push('requestfailed: ' + r.url()));
  if (process.env.PLOTLY_JS) await p.route('**/plotly-2.35.2.min.js', r => r.fulfill({path: process.env.PLOTLY_JS, contentType: 'application/javascript'}));
  await p.goto(process.env.REPORT_URL || 'http://localhost:8765/index.html', {waitUntil: 'networkidle'});
  await p.emulateMedia({media: 'screen', colorScheme: 'light'});
  await p.waitForTimeout(800);
  if (await p.evaluate(() => typeof window.__drawAll) === 'function') await p.evaluate(() => window.__drawAll());
  await p.waitForTimeout(3000);
  await p.evaluate(() => { document.querySelectorAll('img[loading="lazy"]').forEach(i => i.loading = 'eager'); });
  await p.waitForFunction(() => [...document.images].every(i => i.complete && i.naturalWidth > 0), null, {timeout: 60000});
  await p.addStyleTag({content: `
    .chart, .tile, .vcard li, .plan, .test, .eq, .ck, .pair, .shots, .shots2, .shots4, .sheet, .note, figure, tr, img, .js-plotly-plot, .two > * { break-inside: avoid; page-break-inside: avoid; }
    h2, h3, h4, .ckgroup > :first-child { break-after: avoid; page-break-after: avoid; }
    nav.toc { position: static !important; }
    nav.toc .in { flex-wrap: wrap; overflow: visible; row-gap: 0; }
    * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  `});
  const info = await p.evaluate(() => ({h: document.body.scrollHeight, plots: [...document.querySelectorAll('.plot')].filter(e => e.querySelector('.main-svg')).length, n: document.querySelectorAll('.plot').length}));
  await p.pdf({path: out, width: W + 'px', height: Math.round(W * 11 / 8.5) + 'px', printBackground: true, margin: {top: '28px', bottom: '28px', left: '0px', right: '0px'}});
  console.log(JSON.stringify(info), 'errs', errs.length, errs.slice(0, 5).join(' | '));
  await b.close();
})();
