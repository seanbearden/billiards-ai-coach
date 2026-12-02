'use strict';
const D = /*__DATA__*/;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const cfg = {displayModeBar: false, responsive: true};
const fin = x => x != null && isFinite(x);
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
function hexA(hex, a) { const h = hex.replace('#', ''); const n = parseInt(h, 16); return `rgba(${n >> 16 & 255},${n >> 8 & 255},${n & 255},${a})`; }
function base(extra) {
  const ink = css('--ink'), muted = css('--muted'), rule = css('--rule');
  const mk = () => ({gridcolor: rule, zerolinecolor: muted, linecolor: rule, tickfont: {color: muted, size: 12}, title: {font: {color: muted, size: 12.5}}, automargin: true, fixedrange: true});
  return Object.assign({paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: {family: 'IBM Plex Sans, system-ui, sans-serif', color: ink, size: 13},
    margin: {l: 58, r: 18, t: 10, b: 48}, showlegend: false, dragmode: false, hovermode: 'closest',
    hoverlabel: {bgcolor: css('--surface'), bordercolor: rule, font: {color: ink, size: 12.5}, align: 'left'}, xaxis: mk(), yaxis: mk()}, extra || {});
}
const TIP = 11.75;
const tp = mm => { const t = mm / TIP; return (Math.abs(t) < 0.245 ? t.toFixed(2) : t.toFixed(1)) + ' tip'; };
/* axis ticks every quarter tip, labelled in tips with mm underneath */
function tipAxis(ax, lo, hi, step) { const v = [], t = []; for (let k = Math.ceil(lo / (TIP * step)); k * TIP * step <= hi; k++) { const mm = k * TIP * step; v.push(mm); t.push((k * step).toFixed(2).replace(/\.?0+$/, '') + '<br>' + mm.toFixed(1) + ' mm'); } ax.tickvals = v; ax.ticktext = t; }
const who = s => `run ${s.run}, shot ${s.n}`;
const mark = good => good ? {symbol: 'circle', size: 10, color: css('--c3'), line: {color: css('--surface'), width: 1.5}}
                          : {symbol: 'x-thin', size: 10, line: {color: css('--c2'), width: 2.4}};
/* a fixed sideways offset per shot so equal values do not hide each other */
const jit = s => ((s.run * 37 + s.n * 11) % 13 - 6) / 13 * 0.5;

function wilson(k, n) { const z = 1.6449, p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [Math.max(0, c - h), Math.min(1, c + h)]; }

function rate() {
  const pos = [1, 2, 3, 4, 5, 6], k = [], n = [], lo = [], hi = [];
  pos.forEach(p => { const g = D.f2.filter(s => s.position === p); const kk = g.filter(s => s.good).length; k.push(kk); n.push(g.length); const w = wilson(kk, g.length); lo.push(w[0]); hi.push(w[1]); });
  const r = k.map((v, i) => v / n[i]);
  const L = base({bargap: 0.45}); L.xaxis.title.text = 'ladder position (cue ball one diamond farther back each step)'; L.xaxis.dtick = 1;
  L.yaxis.title.text = 'good stops'; L.yaxis.tickformat = '.0%'; L.yaxis.range = [0, 1.08];
  Plotly.newPlot('c_rate', [{type: 'bar', x: pos, y: r, marker: {color: css('--c3'), line: {width: 0}}, width: 0.5,
    error_y: {type: 'data', symmetric: false, array: hi.map((h, i) => h - r[i]), arrayminus: r.map((v, i) => v - lo[i]), color: css('--muted'), thickness: 1.5, width: 5},
    text: k.map((v, i) => v + ' of ' + n[i]), textposition: 'none',
    hovertemplate: 'position %{x}<br>%{text} good (%{y:.0%})<extra></extra>'},
    {type: 'scatter', mode: 'text', x: pos, y: hi.map(h => Math.min(1.03, h + 0.05)), text: k.map((v, i) => v + ' of ' + n[i]), textfont: {color: css('--ink'), size: 12.5}, hoverinfo: 'skip'}], L, cfg);
}

function height() {
  const tr = [], shapes = [];
  const means = {}; [1, 2, 3, 4, 5].forEach(p => { means[p] = mean(D.f2.filter(s => s.position === p && s.good).map(s => s.height_mm)); });
  Object.keys(means).forEach(p => { p = +p;
    shapes.push({type: 'rect', x0: p - 0.38, x1: p + 0.38, y0: means[p] - 1.5, y1: means[p] + 1.5, fillcolor: hexA(css('--c3'), 0.16), line: {width: 0}, layer: 'below'});
    shapes.push({type: 'line', x0: p - 0.38, x1: p + 0.38, y0: means[p], y1: means[p], line: {color: css('--muted'), width: 2}}); });
  [true, false].forEach(g => { const s = D.f2.filter(x => x.good === g);
    tr.push({type: 'scatter', mode: 'markers', x: s.map(x => x.position + jit(x)), y: s.map(x => x.height_mm), marker: mark(g),
      customdata: s.map(x => [who(x), x.position, x.speed_m_s, g ? 'good' : 'not good', tp(x.height_mm)]),
      hovertemplate: '%{customdata[0]}<br>position %{customdata[1]}<br>%{customdata[4]} (%{y:.1f} mm) below centre, %{customdata[2]:.1f} m/s<br>%{customdata[3]}<extra></extra>'}); });
  const L = base({shapes}); L.xaxis.title.text = 'ladder position'; L.xaxis.dtick = 1; L.xaxis.range = [0.4, 6.6];
  L.yaxis.title.text = 'cue line at the hit, tips below centre'; L.yaxis.range = [16, 0.5]; L.yaxis.zeroline = false; tipAxis(L.yaxis, 0, 16, 0.25);
  Plotly.newPlot('c_height', tr, L, cfg);
}

function stop() {
  const tr = [], S = D.f2.filter(s => fin(s.stop_from_contact_mm));
  const xs = [], ys = []; for (let d = -7; d <= 7.001; d += 0.1) { xs.push(d); ys.push(-Math.sign(d) * 57 * (d / 1.431) ** 2); }
  tr.push({type: 'scatter', mode: 'lines', x: xs, y: ys, line: {color: css('--muted'), width: 2}, hoverinfo: 'skip'});
  [true, false].forEach(g => { const s = S.filter(x => x.good === g);
    tr.push({type: 'scatter', mode: 'markers', x: s.map(x => x.res), y: s.map(x => x.stop_from_contact_mm), marker: mark(g),
      customdata: s.map(x => [who(x), x.position, x.height_mm, x.speed_m_s, g ? 'good' : 'not good', Math.abs(x.eq), tp(x.height_mm), tp(Math.abs(x.eq))]),
      hovertemplate: '%{customdata[0]}, position %{customdata[1]}<br>%{customdata[6]} (%{customdata[2]:.1f} mm) low, %{customdata[3]:.1f} m/s<br>rested %{y:.0f} mm from the hit (%{customdata[4]})<br>equals %{customdata[7]} (%{customdata[5]:.1f} mm) of height<extra></extra>'}); });
  const L = base({shapes: [{type: 'rect', xref: 'paper', x0: 0, x1: 1, y0: -57, y1: 57, fillcolor: hexA(css('--c3'), 0.14), line: {width: 0}, layer: 'below'}]});
  L.xaxis.title.text = 'height against the good stops at that position, tips (left = higher on the ball)'; L.xaxis.range = [-7, 7]; tipAxis(L.xaxis, -7, 7, 0.25);
  L.yaxis.title.text = 'resting point from the hit, mm (up = forward)'; L.yaxis.range = [-380, 280];
  Plotly.newPlot('c_stop', tr, L, cfg);
}

function setHit() {
  const tr = [], S = D.f2.filter(s => s.position === 4 && fin(s.set_height_mm));
  [true, false].forEach(g => { const s = S.filter(x => x.good === g);
    tr.push({type: 'scatter', mode: 'markers', x: s.map(x => x.set_height_mm), y: s.map(x => x.height_mm), marker: mark(g),
      customdata: s.map(x => [who(x), g ? 'good' : 'not good', fin(x.stop_from_contact_mm) ? x.stop_from_contact_mm.toFixed(0) + ' mm from the hit' : 'stop not read', tp(x.set_height_mm), tp(x.height_mm)]),
      hovertemplate: '%{customdata[0]}<br>set %{customdata[3]} (%{x:.1f} mm), hit %{customdata[4]} (%{y:.1f} mm) below centre<br>%{customdata[1]}, %{customdata[2]}<extra></extra>'}); });
  const L = base({shapes: [{type: 'rect', yref: 'paper', y0: 0, y1: 1, x0: 7, x1: 9.5, fillcolor: hexA(css('--c3'), 0.14), line: {width: 0}, layer: 'below'},
    {type: 'line', x0: 2, x1: 15, y0: 2, y1: 15, line: {color: css('--muted'), width: 1.5, dash: 'dash'}}]});
  L.xaxis.title.text = 'set height at address, tips below centre'; L.xaxis.range = [3.5, 13.5]; tipAxis(L.xaxis, 3.5, 13.5, 0.25);
  L.yaxis.title.text = 'height at the hit, tips below centre'; L.yaxis.range = [1.5, 15.5]; tipAxis(L.yaxis, 1.5, 15.5, 0.25);
  Plotly.newPlot('c_set', tr, L, cfg);
}

function bridge() {
  const tr = [], shapes = [];
  [[false, '--c1', 'circle', -0.16, 'runs 1 to 4'], [true, '--c4', 'square', 0.16, 'runs 5 to 7']].forEach(([late, c, sym, off, name]) => {
    const s = D.f2.filter(x => x.late === late);
    tr.push({type: 'scatter', mode: 'markers', x: s.map(x => x.position + off + jit(x) * 0.28), y: s.map(x => x.bridge_mm),
      marker: {symbol: sym, size: 9, color: css(c), line: {color: css('--surface'), width: 1.5}},
      customdata: s.map(x => [who(x), x.position, name]), hovertemplate: '%{customdata[0]}, position %{customdata[1]}<br>bridge %{y:.0f} mm<br>%{customdata[2]}<extra></extra>'});
    [1, 2, 3, 4, 5, 6].forEach(p => { const g = s.filter(x => x.position === p); if (g.length < 2) return; const m = mean(g.map(x => x.bridge_mm));
      shapes.push({type: 'line', x0: p + off - 0.14, x1: p + off + 0.14, y0: m, y1: m, line: {color: css('--ink'), width: 2.5}}); }); });
  const L = base({shapes}); L.xaxis.title.text = 'ladder position'; L.xaxis.dtick = 1; L.xaxis.range = [0.5, 6.5];
  L.yaxis.title.text = 'bridge length, mm'; L.yaxis.range = [190, 470];
  Plotly.newPlot('c_bridge', tr, L, cfg);
}

function draw() {
  const SYM = {1: 'circle', 2: 'diamond', 3: 'square', 4: 'triangle-up'};
  const tr = [], S = D.f4.filter(s => fin(s.back));
  [true, false].forEach(g => { const s = S.filter(x => x.good === g);
    tr.push({type: 'scatter', mode: 'markers', x: s.map(x => x.spin), y: s.map(x => x.back),
      marker: {symbol: s.map(x => SYM[x.position]), size: 12, color: css(g ? '--c3' : '--c2'), line: {color: css('--surface'), width: 1.5}},
      customdata: s.map(x => [who(x), x.position, x.height_mm, x.speed_m_s, g ? 'good' : 'not good', tp(x.height_mm)]),
      hovertemplate: '%{customdata[0]}, position %{customdata[1]}<br>%{customdata[5]} (%{customdata[2]:.1f} mm) low at %{customdata[3]:.1f} m/s<br>came back %{y:.0f} mm (%{customdata[4]})<extra></extra>'}); });
  const L = base({shapes: [{type: 'rect', xref: 'paper', x0: 0, x1: 1, y0: D.rectangle_mm[0], y1: D.rectangle_mm[1], fillcolor: hexA(css('--c3'), 0.14), line: {width: 0}, layer: 'below'}]});
  L.xaxis.title.text = 'height below centre × speed (mm · m/s)'; L.xaxis.range = [26, 53];
  L.yaxis.title.text = 'distance back from the object ball, mm'; L.yaxis.range = [-40, 1120];
  Plotly.newPlot('c_draw', tr, L, cfg);
}

function drawAll() { [rate, height, stop, setHit, bridge, draw].forEach(f => { try { f(); } catch (e) { console.error(f.name, e); } }); }
window.__drawAll = drawAll;
if (window.Plotly) drawAll(); else window.addEventListener('load', drawAll);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', drawAll);
