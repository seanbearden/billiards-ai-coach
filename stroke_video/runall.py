"""Long stops (position A, 15 clips): contact frame, ball fit just before contact and the stroke metrics of analyze.py
for every clip. Reads out/stop-<n>.npz (track.py) and the clips; writes out/stop_results.json.

Usage: python runall.py
"""
import csv, json, cv2, numpy as np
import paths
from analyze import analyze, fit_ball, contact_frame
calls = {r['n']: r for r in csv.DictReader(open(paths.SHOT_LOG)) if r['block']=='stop_take2'}
rows=[]
for i in range(1,16):
    f=paths.clip('stop', i)
    d=np.load(f'out/stop-{i}.npz'); fps=float(d['fps'])
    c,cs,v=contact_frame(d['lead'],fps,'global')
    m=np.nanmedian(d['ball'][c-200:c-20],0); mx,my=int(round(m[0])),int(round(m[1]))
    cap=cv2.VideoCapture(f); acc=[]
    for k in range(c-200,c-20,10):
        cap.set(1,k); ok,fr=cap.read()
        acc.append(cv2.cvtColor(fr[my-50:my+50,mx-50:mx+50],cv2.COLOR_BGR2HSV)[...,1].astype(float))
    dx,dy,rf=fit_ball(np.mean(acc,0),float(m[2]))
    bf=(mx+dx,my+dy,rf)
    o=analyze(f'out/stop-{i}.npz', True, bf, rest='global') if np.isfinite(d['band'][:,0]).sum() > 500 else {}
    if not o:
        from analyze import MM_PER_PX_REF
        kz=(bf[0]-960)/794.3; L=d['line']; a=np.nanmedian(L[c-6:c,0]); b=np.nanmedian(L[c-6:c,1])
        o=dict(contact_frame=c, mm_per_px=round(MM_PER_PX_REF/kz,4), tip_offset_r=round(-(((a*bf[0]+b)-bf[1])/np.hypot(a,1))/(28.9*kz),3), v_cb=round(v*MM_PER_PX_REF/kz/1000,3), cue_elev_deg=round(float(np.degrees(np.arctan(a))),2))
    o['band_frac']=float(np.isfinite(d['band'][c-20:c,0]).mean())
    o['ball_fit']=[round(float(x),2) for x in bf]
    cl=calls.get(str(i),{}); o.update(n=i, hit=cl.get('hit_on_2'), cb=cl.get('cue_ball'))
    rows.append(o)
json.dump(rows, open('out/stop_results.json','w'), indent=1)
keys=['n','hit','cb','v_cue_impact','accel_at_impact','v_cb','cb_over_cue','tip_offset_r','tip_offset_addr_r','cue_elev_deg','backswing_mm','stroke_len_mm','t_back_s','pause_s','t_forward_s','follow_mm','warmups','d_stun_m','mm_per_px','band_frac','ball_fit']
print('\t'.join(keys))
for o in rows: print('\t'.join(str(o.get(k,'')) for k in keys))
