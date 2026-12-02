"""First-pass pictures of the arm on one long stop: upper arm, forearm and hand drawn on the frame at address, at the top
of the backswing, at contact and 100 ms after it, with the elbow angle, the forearm's angle to the cue and to vertical.
Writes fig_arm_1.jpg .. fig_arm_4.jpg into the report folder.

Reads report/data.json (contact frame), out/stop_results.json (scale), out/posei-<n>.npy (pose_img.py), out/stop-<n>.npz.

Usage: python frames2.py [long stop number, default 5]
"""
import json, cv2, numpy as np, sys
from PIL import Image, ImageDraw, ImageFont
import paths
from palette import CUE
OUT=paths.REPORT
D=json.load(open(OUT+'data.json'))['shots']
FB=lambda s: ImageFont.truetype(paths.fonts()[0],s)
def label(dr,xy,txt,font,fill=(255,255,255),bg=(20,24,28,215),pad=6,anchor='la'):
    b=dr.textbbox(xy,txt,font=font,anchor=anchor); dr.rounded_rectangle((b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad),5,fill=bg); dr.text(xy,txt,font=font,fill=fill,anchor=anchor)
i=int(sys.argv[1]) if len(sys.argv)>1 else 5
S=D[i-1]; c=S['c']; mm={o['n']:o['mm_per_px'] for o in json.load(open('out/stop_results.json'))}[i]; P=np.load(f'out/posei-{i}.npy')[:,:,:2]; d=np.load(f'out/stop-{i}.npz'); L=d['line']
f=paths.clip('stop', i)
ks=[('Address',c-270),('Top of backswing',c-24),('Contact',c-1),('100 ms after contact',c+24)]
cap=cv2.VideoCapture(f); k0=min(k for _,k in ks); cap.set(1,k0-1); cur=k0-1; F={}
want={k for _,k in ks}
while cur<=max(want):
    ok,fr=cap.read()
    if cur in want: F[cur]=fr.copy()
    cur+=1
x0,x1,y0,y1=130,1130,170,790
BLU=(120,200,255,255); PNK=(255,130,170,255); WHT=(255,255,255,255)
def angle(u,v): return abs(np.degrees(np.arctan2(u[0]*v[1]-u[1]*v[0],u@v)))
for n,(name,k) in enumerate(ks,1):
    q=k-(c-300); pt=lambda j: np.nanmedian(P[max(0,q-1):q+2,j],0)
    sh,el,wr=pt(12),pt(14),pt(16); kn=(pt(20)+pt(18))/2
    a=float(np.nanmedian(L[k-2:k+3,0])); b=float(np.nanmedian(L[k-2:k+3,1]))
    im=Image.fromarray(cv2.cvtColor(F[k][y0:y1,x0:x1],cv2.COLOR_BGR2RGB)).convert('RGBA'); ov=Image.new('RGBA',im.size,(0,0,0,0)); dr=ImageDraw.Draw(ov)
    Q=lambda p:(p[0]-x0,p[1]-y0)
    # cue line
    dr.line((*Q((x0,a*x0+b)),*Q((x1,a*x1+b))),fill=CUE,width=3)
    # vertical reference through elbow
    for yy in np.arange(el[1],el[1]+290,16): dr.line((*Q((el[0],yy)),*Q((el[0],yy+8))),fill=(255,255,255,170),width=2)
    dr.line((*Q(sh),*Q(el)),fill=BLU,width=5); dr.line((*Q(el),*Q(wr)),fill=WHT,width=5); dr.line((*Q(wr),*Q(kn)),fill=PNK,width=5)
    for p_,col in ((sh,BLU),(el,WHT),(wr,WHT),(kn,PNK)):
        x,y=Q(p_); dr.ellipse((x-8,y-8,x+8,y+8),fill=col,outline=(20,24,28,255),width=2)
    U=sh-el; Fv=wr-el; cue=np.array([1,a]); H=kn-wr
    ea=angle(U,Fv); fc=angle(Fv,cue); fvert=np.degrees(np.arctan2(Fv[0],Fv[1]))
    ex,ey=Q(el); label(dr,(ex-16,ey-30),f"elbow {ea:.0f}°",FB(30),anchor='rs' if ex>260 else 'ls')
    wx,wy=Q(wr); label(dr,(wx+28,wy-6),f"forearm to cue {fc:.0f}°",FB(30),anchor='lm')
    label(dr,(16,16),name,FB(40))
    label(dr,(16,y1-y0-18),f"forearm {abs(fvert):.0f}° {'behind' if fvert<0 else 'ahead of'} vertical",FB(30),anchor='ls')
    Image.alpha_composite(im,ov).convert('RGB').save(OUT+f'fig_arm_{n}.jpg',quality=86)
    print(name,round(ea,1),round(fc,1),round(fvert,1))
