"""Per-block summary for a side-view block: contact frame, ball fit just before contact, scale, tip height at the set
position and at contact, the clicks in the sound, and the stroke metrics of analyze.py.

Usage: python block.py <block>        block is adraw, afollow, dstop, dfollow or ddraw
Reads out/<block>/<n>.npz (track.py), the clips and the shot log; writes out/<block>.json.
Contact frames set by hand (settings.CONTACT_BY_HAND) replace the search where the ball sits at the frame edge.
The tip height at contact is read as settings.CONTACT_READING says (the published reading unless a run sets another).
"""
import sys, os, json, csv, subprocess, numpy as np
import paths, settings, contact_height
from analyze import analyze, fit_ball, contact_frame
name = sys.argv[1]
npzdir, block, outp = f'out/{name}', paths.BLOCKS[name][1], f'out/{name}.json'
clips = paths.clips(name)
calls = {r['n']: r for r in csv.DictReader(open(paths.SHOT_LOG)) if r['block'] == block}
pre = []
OV = settings.CONTACT_BY_HAND.get(name, {})  # contact frames set by hand where the ball sits at the frame edge
for i, f in enumerate(clips, 1):
    d = np.load(f'{npzdir}/{i}.npz')
    try:
        if i in OV: c, cs, v = int(OV[i][0]), float(OV[i][1]), float(OV[i][2])
        else: c, cs, v = contact_frame(d['lead'], 240.0)
    except Exception as e:
        print('SKIP', i, os.path.basename(f), e, 'ball0', d['ball0'], 'lead med/max', np.nanmedian(d['lead']), np.nanmax(d['lead'])); continue
    bx, by, rm = d['ball0']
    try: dx, dy, rf = fit_ball(d['ball_s'], float(rm))
    except Exception: dx, dy, rf = 0, 0, float(rm)
    m = np.nanmedian(d['ball'][c - 200:c - 20], 0)
    pre.append(dict(i=i, f=f, c=c, cs=cs, v=v, bx=int(bx) + dx, by=int(by) + dy, rf=rf, moved=float(np.hypot(m[0] - bx, m[1] - by))))
rmed = float(np.median([p['rf'] for p in pre])); print('r_fit', [round(p['rf'], 2) for p in pre], 'moved', [round(p['moved'], 1) for p in pre])
import cv2
for p in pre:  # refit the ball on frames just before contact (zoom or ball position can change inside a clip)
    d = np.load(f"{npzdir}/{p['i']}.npz"); c = p['c']; m = np.nanmedian(d['ball'][c - 200:c - 20], 0); mx, my = int(round(m[0])), int(round(m[1]))
    cap = cv2.VideoCapture(p['f']); cap.set(1, c - 200); acc = []
    for k in range(c - 200, c - 20):
        ok, fr = cap.read()
        if ok and (k - c) % 10 == 0: acc.append(cv2.cvtColor(cv2.copyMakeBorder(fr, 60, 60, 60, 60, cv2.BORDER_REPLICATE)[my + 10:my + 110, mx + 10:mx + 110], cv2.COLOR_BGR2HSV)[..., 1].astype(float))
    dx, dy, rf = fit_ball(np.mean(acc, 0), float(m[2])); p.update(bx=mx + dx, by=my + dy, rf=rf)
print('refit r', [round(p['rf'], 2) for p in pre], 'bx', [round(p['bx']) for p in pre])
rows = []
for p in pre:
    i = p['i']; d = np.load(f'{npzdir}/{i}.npz'); L = d['line']; c, cs = p['c'], p['cs']
    rtrue = p['rf'] * 28.9 / 30.2; mm = 28.575 / rtrue
    o = {}
    try: o = analyze(f'{npzdir}/{i}.npz', False, (p['bx'], p['by'], p['rf']), (mm, rtrue), contact=(p['c'], p['cs'], p['v']) if i in OV else None)
    except Exception as e: o = {'err': str(e)[:60]}
    h = -((L[:, 0] * p['bx'] + L[:, 1]) - p['by']) / np.hypot(L[:, 0], 1) * mm
    kk = np.arange(c - 8, c); ok = np.isfinite(h[kk])
    contact = float(-np.polyval(np.polyfit(kk[ok], h[kk][ok], 1), cs)) if ok.sum() >= 4 else None
    rate = float(np.polyfit(kk[ok], h[kk][ok], 1)[0] * 240 / 1000) if ok.sum() >= 4 else None
    more = {}
    if settings.CONTACT_READING == 'before_hit':  # only frames taken before the hit, and a line that ignores outliers (contact_height.py)
        rd = contact_height.reading(h, c, cs); more = contact_height.saved_fields(rd, contact)
        rd = contact_height.for_the_run(rd, settings.CONTACT_UNTRUSTED)  # none for a line that cannot be trusted, unless the run keeps those
        contact, rate = (None, None) if rd is None else (-rd.height, rd.slope * 240 / 1000)
    # address: steady stretch 1.25-0.9 s before contact
    addr = float(-np.nanmedian(h[c - 300:c - 216])) if np.isfinite(h[c - 300:c - 216]).sum() > 20 else None
    # audio: tip click -> ball click
    tc = cs / 240
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{tc - 0.2:.4f}', '-t', '1.0', '-i', p['f'], '-map', '0:a:0', '-ac', '1', '-ar', '48000', '-f', 'f32le', '-'], capture_output=True).stdout
    x = np.diff(np.frombuffer(raw, np.float32), prepend=0); e = np.convolve(x ** 2, np.ones(48) / 48, 'same'); thr = np.median(e) * 50
    on = []; k = 0
    while k < len(e):
        if e[k] > thr and e[k] > 0.02 * e.max(): on.append(round((k / 48000 - 0.2) * 1000, 1)); k += int(0.03 * 48000)
        else: k += 1
    k_t = np.arange(c - 144, c, 2)
    cl = calls.get(str(i), {})
    rows.append(dict(n=i, clip=os.path.basename(p['f']), hit=cl.get('hit_on_2'), call=cl.get('cue_ball'), c=int(c), cs=float(cs), mm=mm, ball=[p['bx'], p['by'], rtrue], v=p['v'] * mm / 1000,
        addr=addr, contact=contact, rise_rate=rate, onsets=on[:5], band_frac=float(np.isfinite(d['band'][c - 20:c, 0]).mean()),
        t_ms=[round(float((j - cs) / 240 * 1000), 1) for j in k_t], h=[None if not np.isfinite(q) else round(float(q), 2) for q in [np.nanmedian(h[j - 2:j + 3]) if np.isfinite(h[j - 2:j + 3]).any() else np.nan for j in k_t]],
        an={k2: o.get(k2) for k2 in ('v_cue_impact', 'accel_at_impact', 'backswing_mm', 'stroke_len_mm', 'pause_s', 'follow_mm', 'cue_elev_deg', 'cb_over_cue', 'err')}, **more))
    r = rows[-1]; print(i, r['call'], 'v', round(r['v'], 2), 'addr', None if addr is None else round(addr, 1), 'contact', None if contact is None else round(contact, 1), 'onsets', r['onsets'], 'band', round(r['band_frac'], 2), r['an'])
json.dump(rows, open(outp, 'w'))
