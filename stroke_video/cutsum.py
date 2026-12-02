"""Cut shots (position C, 10 clips), first pass: where the cue ball met the object ball and the cue's line at the set
position and at contact. Reads out/cut/<n>.npz (cut.py) and the shot log; writes out/cut.json.

Usage: python cutsum.py
"""
import numpy as np, csv, json
import paths
calls=[r for r in csv.DictReader(open(paths.SHOT_LOG)) if r['block']=='cut']
CX=540.0; F=1500.0; out=[]
for i in range(1,11):
    d=np.load(f'out/cut/{i}.npz'); cb=d['cb']; ob=d['ob']; ln=d['ln']; f0=int(d['f0']); c=int(d['c'])-f0; coll=int(d['coll'])-f0; rest=d['rest']
    r0=rest[2]; mm=28.575/r0
    ob0=np.nanmedian(ob[:coll-5],0)
    # cue-ball flight: frames after contact, fully clear of the object ball
    J=np.array([j for j in range(c+3,coll) if np.isfinite(cb[j,0]) and np.hypot(*(cb[j,:2]-ob0[:2]))>cb[j,2]+ob0[2]+8 and cb[j,2]>r0*1.02])
    u=1/cb[J,2]; X=(cb[J,0]-CX)/cb[J,2]            # X in ball radii, depth ~ 1/r
    # 1/r is linear in time for constant speed; X linear in 1/r for a straight path
    pu=np.polyfit(J,u,1); pX=np.polyfit(u,X,1)
    # sub-frame collision time from the object ball's first motion
    K=np.arange(coll,coll+12); K=K[np.isfinite(ob[K,0])][:6]; dob=np.hypot(ob[K,0]-ob0[0],ob[K,1]-ob0[1]); pk=np.polyfit(K,dob,1); tcoll=-pk[1]/pk[0]
    u_c=np.polyval(pu,tcoll); X_c=np.polyval(pX,u_c); X_ob=(ob0[0]-CX)/ob0[2]
    lam=(X_c-X_ob)/2                               # lateral centre offset at impact / ball diameter (camera axis)
    alpha=np.degrees(np.arctan(-pX[0]/F))          # cue-ball direction vs camera axis (needs focal length, approx)
    # depth check: centre separation along depth in radii = F*(u_c - 1/r_ob)
    dz=F*(u_c-1/ob0[2])
    # object-ball direction after impact
    K2=np.arange(coll+2,min(coll+20,len(ob))); K2=K2[np.isfinite(ob[K2,0])]; uo=1/ob[K2,2]; Xo=(ob[K2,0]-CX)/ob[K2,2]
    po=np.polyfit(uo,Xo,1) if len(K2)>5 and np.ptp(uo)>0 else [np.nan]
    obdx=float(ob[K2[-1],0]-ob0[0])
    # cue line: lateral offset at the contact height and angle, at address / contact
    yc=rest[1]-0.2*r0; off=(ln[:,0]*yc+ln[:,1]-rest[0])*mm; ang=np.degrees(np.arctan(ln[:,0]))
    kk=np.arange(c-10,c-1); g=np.isfinite(off[kk])
    ext=lambda y: float(np.polyval(np.polyfit(kk[g],y[kk][g],1),c)) if g.sum()>=4 else np.nan
    a0,a1=c-360,c-72
    r=dict(n=i,call=calls[i-1]['cue_ball'],side=calls[i-1]['shot'],dt_ms=(tcoll-c)/240*1000,lam=float(lam),alpha=float(alpha),dz=float(dz),obdx=obdx,nJ=len(J),
        off_addr=float(np.nanmedian(off[a0:a1])),off_c=ext(off),ang_addr=float(np.nanmedian(ang[a0:a1])),ang_c=ext(ang),
        t=[round((j-c)/240*1000,1) for j in range(c-360,c,3)],off=[None if not np.isfinite(off[j]) else round(float(off[j]),2) for j in range(c-360,c,3)],ang=[None if not np.isfinite(ang[j]) else round(float(ang[j]),2) for j in range(c-360,c,3)],mm=mm)
    out.append(r); print({k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items() if k not in('t','off','ang')})
json.dump(out,open('out/cut.json','w'))
