"""Arm readings of a side-view block at the set position and at contact, from the per-frame pose of pose_img.py:
forearm angle from vertical, elbow angle, elbow and head movement. arm() is used by export_blocks.py for the long stops;
run as a script it prints the medians of the named blocks (a printout only, nothing in the report reads it).

Usage: python armblock.py <block> [<block> ...]       reads out/<block>.json and out/<block>/pose<n>.npy
"""
import numpy as np, json, sys
import paths  # noqa: F401  (importing it moves the working directory to this folder, where out/ is)
def ang(u,v): return np.degrees(np.arctan2(u[:,0]*v[:,1]-u[:,1]*v[:,0],(u*v).sum(1)))
def arm(P,L,mm):
    sh,el,wr=P[:,12],P[:,14],P[:,16]; F=wr-el; U=sh-el
    fv=np.degrees(np.arctan2(F[:,0],F[:,1])); ea=np.abs(ang(U,F)); ey=-(el[:,1]-np.nanmedian(el[0:60,1]))*mm; ex=(el[:,0]-np.nanmedian(el[0:60,0]))*mm
    hy=-(P[:,0,1]-np.nanmedian(P[0:60,0,1]))*mm; flen=np.hypot(*F.T)*mm
    kk=np.arange(292,300); ext=lambda y: float(np.polyval(np.polyfit(kk,y[kk],1),300)) if np.isfinite(y[kk]).all() else np.nan
    return dict(fv_addr=float(np.nanmedian(fv[0:60])),fv_back=float(np.nanmin(fv[200:300])),fv_c=ext(fv),ea_addr=float(np.nanmedian(ea[0:60])),ea_c=ext(ea),
        elbow_dy_c=float(np.nanmedian(ey[294:300])),elbow_dx_c=float(np.nanmedian(ex[294:300])),elbow_dy_100=float(np.nanmedian(ey[322:328])),head_dy_c=float(np.nanmedian(hy[294:300])),flen=float(np.nanmedian(flen[0:60])))
if __name__=='__main__':
    for name in sys.argv[1:]:
        B=json.load(open(f'out/{name}.json')); R=[]
        for s in B:
            P=np.load(f'out/{name}/pose{s["n"]}.npy')[:,:,:2]; a=arm(P,None,s['mm'])
            if abs(a['flen']-250)<50: R.append(a)
        print(name,len(R)); 
        for k in R[0]: 
            v=np.array([r[k] for r in R]); print(f"   {k:14s} median {np.nanmedian(v):7.1f}  IQR {np.nanpercentile(v,25):6.1f} {np.nanpercentile(v,75):6.1f}")
