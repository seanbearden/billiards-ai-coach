// Image load check: node imgcheck.js <width> <scheme>
const {chromium} = require('playwright');
(async () => {
  const W = +process.argv[2] || 390, scheme = process.argv[3] || 'light';
  const b = await chromium.launch();
  const ctx = await b.newContext({viewport: {width: W, height: 844}, colorScheme: scheme, deviceScaleFactor: 1});
  const p = await ctx.newPage();
  const fails = [];
  p.on('requestfailed', r => fails.push(r.url() + ' ' + (r.failure() ? r.failure().errorText : '')));
  // where cdn.plot.ly cannot be reached, set PLOTLY_JS to a local copy of plotly 2.35.2 (the pip package plotly 5.24.1 ships one
  // as plotly/package_data/plotly.min.js)
  if (process.env.PLOTLY_JS) await p.route('**/plotly-2.35.2.min.js', r => r.fulfill({path: process.env.PLOTLY_JS, contentType: 'application/javascript'}));
  await p.goto(process.env.REPORT_URL || 'http://localhost:8765/index.html', {waitUntil: 'networkidle'});
  // natural behaviour: scroll through the page the way a reader would, no forcing of lazy images
  const H = await p.evaluate(() => document.body.scrollHeight);
  for (let y = 0; y < H; y += 700) { await p.evaluate(yy => window.scrollTo(0, yy), y); await p.waitForTimeout(120); }
  await p.waitForTimeout(2500);
  const r = await p.evaluate(() => [...document.images].map(i => ({src: i.getAttribute('src'), ok: i.complete && i.naturalWidth > 0, nw: i.naturalWidth, w: Math.round(i.getBoundingClientRect().width), h: Math.round(i.getBoundingClientRect().height), aw: i.getAttribute('width'), ah: i.getAttribute('height')})));
  const bad = r.filter(x => !x.ok);
  console.log('images', r.length, 'bad', bad.length, JSON.stringify(bad));
  // aspect check: rendered ratio vs attribute ratio
  const skew = r.filter(x => x.ok && x.aw && x.ah && Math.abs((x.w / x.h) - (x.aw / x.ah)) > 0.03);
  console.log('skewed', skew.length, JSON.stringify(skew.slice(0, 8)));
  console.log('page height', H, 'request failures', fails.length, fails.slice(0, 5).join(' | '));
  await b.close();
})();
