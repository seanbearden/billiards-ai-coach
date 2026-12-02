"""Long stops: arm angles frame by frame from the per-frame pose (pose_img.py), for the 360 frames from 300 before
contact to 60 after. Reads the report's data.json (contact frame and scale of each shot), out/posei-<n>.npy and
out/stop-<n>.npz; writes out/angles.npy.

Usage: python angles.py
"""
import numpy as np, json
from scipy.ndimage import median_filter
import paths
D=json.load(open(paths.REPORT+'data.json'))['shots']
MM={o['n']:o['mm_per_px'] for o in json.load(open('out/stop_results.json'))}   # scale at 4 decimals (data.json keeps 3)
def ang(u,v): return np.degrees(np.arctan2(u[:,0]*v[:,1]-u[:,1]*v[:,0],(u*v).sum(1)))
OUT={}
for S in D:
    i=S['n']; c=S['c']; P=np.load(f'out/posei-{i}.npy')[:,:,:2].copy(); d=np.load(f'out/stop-{i}.npz')
    for j in (12,14,16,18,20): 
        for a in (0,1): P[:,j,a]=median_filter(np.nan_to_num(P[:,j,a],nan=np.nanmedian(P[:,j,a])),7,mode='nearest')
    sh,el,wr,ix,pk=P[:,12],P[:,14],P[:,16],P[:,20],P[:,18]
    kn=(ix+pk)/2
    U=sh-el; F=wr-el; H=kn-wr
    L=d['line'][c-300:c+60]; a=median_filter(np.nan_to_num(L[:,0],nan=np.nanmedian(L[:,0])),7,mode='nearest'); cue=np.c_[np.ones(len(a)),a]
    elbow=np.abs(ang(U,F)); fore_cue=np.abs(ang(F,cue)); wrist=ang(F,H)   # signed: change matters
    fore_vert=np.degrees(np.arctan2(F[:,0],F[:,1]))  # + = hand ahead of elbow
    flen=np.hypot(*F.T)*MM[i]; hlen=np.hypot(*H.T)*MM[i]
    OUT[i]=dict(elbow=elbow,fore_cue=fore_cue,wrist=wrist,fore_vert=fore_vert,flen=flen,hlen=hlen,pts=P)
np.save('out/angles.npy',OUT,allow_pickle=True)
T={'-1200':slice(8,20),'-600':slice(150,162),'-100(back)':slice(272,280),'-25':slice(292,296),'contact':slice(297,301),'+50':slice(310,314),'+100':slice(322,326)}
for k in ('elbow','fore_vert','fore_cue','wrist','flen','hlen'):
    M=np.array([[np.median(OUT[i][k][s]) for s in T.values()] for i in OUT])
    print(k,'median',np.round(np.median(M,0),1),' IQR@contact',np.round(np.percentile(M[:,4],[25,75]),1),' sd across shots@contact',round(M[:,4].std(),1))
    if k in('wrist','fore_cue','elbow'):
        dd=M[:,4]-M[:,0]; print('   contact minus -1200:',np.round(np.median(dd),1),np.round(np.percentile(dd,[25,75]),1),' contact minus back:',np.round(np.median(M[:,4]-M[:,2]),1))
print('times',list(T))
