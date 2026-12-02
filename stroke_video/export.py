"""Starts the report's first data file, report/data.json, with the long stops: "shots" (one record per shot with the
tip-height and cue time courses) and "stats". Reads out/stop_results.json (runall.py), out/stop_side_results.csv
(stop_table.py), out/stop-<n>.npz and out/pose-<n>.npy. Run export_blocks.py next: it adds the other keys.

Usage: python export.py
"""
import json, csv, numpy as np
import paths
from analyze import contact_frame
R=json.load(open('out/stop_results.json'))
rows=list(csv.DictReader(open(paths.STOP_TABLE)))
grp={'forward':'forward','stun':'stopped','dead':'stopped','back':'back'}
num=lambda x: float(x) if x!='' else None   # an empty cell: the shot has no trusted contact height (stop_table.py)
shots=[]
for i in range(1,16):
    o=R[i-1]; r=rows[i-1]; d=np.load(f'out/stop-{i}.npz'); L=d['line']; bd=d['band']; c,cs,v=contact_frame(d['lead'],240.0,'global')
    mm=o['mm_per_px']; bx,by,rf=o['ball_fit']; rpx=28.9*0.989/mm
    h=-((L[:,0]*bx+L[:,1])-by)/np.hypot(L[:,0],1)/rpx*28.575
    k=np.arange(c-144,c,2); hs=[None if not np.isfinite(x) else round(float(x),2) for x in [np.nanmedian(h[j-2:j+3]) for j in k]]
    el=[round(float(np.degrees(np.arctan(np.nanmedian(L[j-2:j+3,0])))),2) for j in k]
    S=dict(n=i,call=o['cb'],group=grp[o['cb']],hit=o['hit'],v=float(r['cb_speed_mps']),v_audio=float(r['cb_speed_audio_avg_mps']),
        addr=float(r['tip_mm_below_centre_address']) if r['tip_mm_below_centre_address'] else None,contact=num(r['tip_mm_below_centre_contact']),
        rise_rate=num(r['rise_rate_mm_per_ms']),d_spin=num(r['pred_backspin_distance_m']),elev=o['cue_elev_deg'],
        t_ms=[round(float((j-cs)/240*1000),1) for j in k],h=hs,el=el,clean=o.get('band_frac',0)>=0.8 and i!=14)
    if S['clean']:
        a=np.nanmedian(L[c-40:c,0]); ux,uy=1/np.hypot(1,a),a/np.hypot(1,a)
        s=(bd[:,0]*ux+bd[:,1]*uy)*mm; idx=np.arange(len(s)); fin=np.isfinite(s); si=np.interp(idx,idx[fin],s[fin])
        ss=np.convolve(si,np.ones(5)/5,'same'); vel=np.gradient(ss)*240/1000
        kk=np.arange(c-360,c+60,2)
        S.update(cue_t=[round(float((j-cs)/240*1000),1) for j in kk],cue_s=[round(float(si[j]-si[c]),1) for j in kk],cue_v=[round(float(vel[j]),3) for j in kk],
            v_cue=float(r['cue_speed_mps']),acc=float(r['cue_accel_mps2']),backswing=float(r['backswing_mm']),follow=float(r['follow_mm']),pause=float(r['pause_s']))
    P=np.load(f'out/pose-{i}.npy'); body={}
    for nm,j in {'elbow':14,'head':0,'shoulder':12}.items():
        ref=np.nanmedian(P[0:200,j,1]); y=-(P[:,j,1]-ref)*mm  # + = up
        ys=np.convolve(y,np.ones(5)/5,'same')
        body[nm]=[round(float(x),1) for x in ys[4:548:4]]
    S['body']=body; S['body_t']=[round((j-480)/240*1000,1) for j in range(4,548,4)]
    S['c']=int(c); S['mm']=mm; S['ball']=[bx,by,rpx]
    if 'contact_ok' in r:   # a run with the reading of contact_height.py: how the line lay, and the height of a line that cannot be trusted
        S.update(contact_ok=r['contact_ok']=='True',contact_near=int(r['contact_near']),contact_frames=int(r['contact_frames']),contact_untrusted=num(r['contact_untrusted']))
    shots.append(S)
# stats
import itertools
# Every figure that uses the contact height is taken over the shots that have one (all 15 with the first reading,
# 13 with the published one). The test: is the tip lower on the shots that did not roll forward? It counts, over every way of choosing
# that many shots out of all, how often the chosen ones lie at least as much lower than the rest as the real ones do.
hc=[s for s in shots if s['contact'] is not None]
f=[s['contact'] for s in hc if s['group']=='forward']; nf=[s['contact'] for s in hc if s['group']!='forward']
obs=np.mean(nf)-np.mean(f); allv=np.array(f+nf); cnt=tot=0
for comb in itertools.combinations(range(len(allv)),len(nf)):
    m=np.zeros(len(allv),bool); m[list(comb)]=True; tot+=1; cnt+= (allv[m].mean()-allv[~m].mean())>=obs-1e-12
df=[s['d_spin'] for s in hc if s['group']=='forward']; dn=[s['d_spin'] for s in hc if s['group']!='forward']
auc=np.mean([ (b>a)+0.5*(b==a) for a in df for b in dn])
auc_h=np.mean([ (b>a)+0.5*(b==a) for a in f for b in nf])
vs=np.array([s['v'] for s in shots]); rise=np.array([s['addr']-s['contact'] for s in hc if s['addr'] is not None])
stats=dict(perm_p=cnt/tot,diff=obs,mean_f=np.mean(f),mean_nf=np.mean(nf),auc_d=auc,auc_h=auc_h,v_mean=vs.mean(),v_sd=vs.std(ddof=1),
  addr_mean=np.mean([s['addr'] for s in shots if s['addr'] is not None]),contact_mean=np.mean([s['contact'] for s in hc]),contact_sd=np.std([s['contact'] for s in hc],ddof=1),
  rise_mean=rise.mean(),rise_sd=rise.std(ddof=1),rate_mean=np.mean([s['rise_rate'] for s in hc]),
  aud_bias=np.mean([s['v_audio']-s['v'] for s in shots]),aud_sd=np.std([s['v_audio']-s['v'] for s in shots],ddof=1))
stats={k:round(float(v),4) for k,v in stats.items()}
if any('contact_ok' in s for s in shots):   # how many shots each figure rests on, and how many arrangements the test counted
    stats.update(n_contact=len(hc),n_forward=len(f),n_rest=len(nf),n_rise=len(rise),perm_n=tot)
json.dump(dict(shots=shots,stats=stats),open(paths.REPORT+'data.json','w'))
print(stats)
