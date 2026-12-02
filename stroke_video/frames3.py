"""First-pass pictures of the other camera positions. Writes into the report folder:

  fig_draw_1.jpg .. fig_draw_3.jpg   long draw 5 at address, at the lowest point of the stroke and in the last frame before contact
  fig_rear_1.jpg .. fig_rear_3.jpg   fast follow 4 from behind at address, at the top of the backswing and at contact
  fig_cut_1.jpg .. fig_cut_3.jpg     cut shots 3 (thick), 5 (made) and 1 (thin) three frames before the balls meet
                                     (the page no longer uses these three)

Reads out/adraw.json and out/adraw/5.npz, out/rear.json and out/rear/4.npy, out/cut.json and out/cut/<n>.npz, and the clips.

Usage: python frames3.py
"""
import json, cv2, numpy as np, sys
from PIL import Image, ImageDraw, ImageFont
import paths, settings, contact_height
from palette import CUE
OUT=paths.REPORT
_FB,_FR=paths.fonts()
FB=lambda s: ImageFont.truetype(_FB,s); FR=lambda s: ImageFont.truetype(_FR,s)
def label(dr,xy,txt,font,fill=(255,255,255),bg=(20,24,28,215),pad=6,anchor='la'):
    b=dr.textbbox(xy,txt,font=font,anchor=anchor); dr.rounded_rectangle((b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad),5,fill=bg); dr.text(xy,txt,font=font,fill=fill,anchor=anchor)
def grab(path,ks):
    cap=cv2.VideoCapture(path); out={}
    for k in sorted(ks): cap.set(1,k); ok,fr=cap.read(); out[k]=fr
    return out
Y=CUE      # cue line, forearm line from behind, the cut pictures' offset
# ---- long draw shot 5: address / deepest dip / contact
A=json.load(open('out/adraw.json')); S=[x for x in A if x['n']==5][0]; d=np.load('out/adraw/5.npz'); L=d['line']; c=S['c']; bx,by,rpx=S['ball']; mm=S['mm']
h=-((L[:,0]*bx+L[:,1])-by)/np.hypot(L[:,0],1)*mm; kd=c-60+int(np.nanargmin(h[c-60:c-6]))
klast=c-1; AT=None; tref=c     # in a run with the reading of contact_height.py: the last frame taken before the contact time, the cue's line as that
BEFORE_HIT=settings.CONTACT_READING=='before_hit'
if BEFORE_HIT:                                 # reading gives it at the contact time (the height printed is then the shot's contact height), times from the contact time
    q=[x for x in contact_height.saved_shots(paths.OUT) if (x.block,x.n)==('adraw',5)][0]; klast=contact_height.last_frame_before(q.cs); tref=q.cs
    if S['contact'] is None: raise SystemExit('long draw 5, the example of these pictures, has no trusted contact height: choose another shot')
    AT=contact_height.line_at_contact(L,q.h,c,q.cs,(bx,by),1/mm,S['contact'])
ks={'Address':c-260,'Lowest point of the stroke':kd,'Last frame before contact':klast}; F=grab(paths.find(S['clip']),set(ks.values())); Z=4; W,H=300,150
for j,(name,k) in enumerate(ks.items(),1):
    a,b=np.nanmedian(L[k-2:k+3,0]),np.nanmedian(L[k-2:k+3,1])
    if name.startswith('Last'):
        kk=np.arange(c-8,c); g=np.isfinite(L[kk,0]); a=np.polyval(np.polyfit(kk[g],L[kk,0][g],1),k); b=np.polyval(np.polyfit(kk[g],L[kk,1][g],1),k)
        if AT: a,b=AT
    x0,y0=int(bx-200),int(by-75)
    im=Image.fromarray(cv2.cvtColor(cv2.resize(F[k][y0:y0+H,x0:x0+W],None,fx=Z,fy=Z,interpolation=cv2.INTER_LANCZOS4),cv2.COLOR_BGR2RGB)).convert('RGBA')
    ov=Image.new('RGBA',im.size,(0,0,0,0)); dr=ImageDraw.Draw(ov); P=lambda x,y:((x-x0)*Z,(y-y0)*Z); cx,cy=P(bx,by); r=rpx*Z
    dr.ellipse((cx-r,cy-r,cx+r,cy+r),outline=(255,255,255,230),width=2); dr.line((cx-r-14,cy,cx+r+14,cy),fill=(255,255,255,200),width=1)
    xe=bx-rpx-2; dr.line((*P(x0,a*x0+b),*P(xe,a*xe+b)),fill=Y,width=3)
    for t in np.arange(xe,bx+rpx+10,6): dr.line((*P(t,a*t+b),*P(t+3,a*(t+3)+b)),fill=Y,width=3)
    yh=a*bx+b; px,py=P(bx,yh); dr.ellipse((px-7,py-7,px+7,py+7),fill=Y,outline=(20,24,28,255),width=2); hmm=((yh-by)/np.hypot(a,1))/rpx*28.575
    label(dr,(18,H*Z-22),f"Cue line meets the ball {abs(hmm):.1f} mm {'below' if hmm>0 else 'above'} centre",FB(42),anchor="ls")
    tms=f"{(k-tref)/240*1000:+.1f}" if BEFORE_HIT and name.startswith('Last') else f"{(k-tref)/240*1000:+.0f}"   # the last frame can lie a fraction of a millisecond before the contact time
    label(dr,(18,18),name,FB(44)); label(dr,(18,84),f"{tms} ms",FR(32))
    Image.alpha_composite(im,ov).convert('RGB').save(OUT+f'fig_draw_{j}.jpg',quality=88); print('draw',name,k-c,round(hmm,1))
# ---- rear view: shot 4, address / top of backswing / contact
sys.argv=['x']; import rear
R=json.load(open('out/rear.json')); tc=settings.REAR_TIP_CLICK_S["IMG_1097.MOV"]; path=paths.find("IMG_1097.MOV"); c=int(round(tc*cv2.VideoCapture(path).get(5)))
T=np.load('out/rear/4.npy'); kb=c-360+150+int(np.nanargmin(T[150:356,6]))
ks={'Address':c-320,'Top of backswing':kb,'Contact':c}; F=grab(path,set(ks.values()))
for j,(name,k) in enumerate(ks.items(),1):
    fr=F[k]; o=rear.measure(fr); x0,y0,x1,y1=230,330,790,1230; Z=1.6
    im=Image.fromarray(cv2.cvtColor(cv2.resize(fr[y0:y1,x0:x1],None,fx=Z,fy=Z,interpolation=cv2.INTER_LANCZOS4),cv2.COLOR_BGR2RGB)).convert('RGBA')
    ov=Image.new('RGBA',im.size,(0,0,0,0)); dr=ImageDraw.Draw(ov); P=lambda x,y:((x-x0)*Z,(y-y0)*Z)
    ya,yb=o['topy']+10,o['wy']; xa=o['p0']*(ya-rear.Y0)+o['p1']+rear.X0; xb=o['p0']*(yb-rear.Y0)+o['p1']+rear.X0
    for t in np.arange(ya,yb,22): dr.line((*P(xa,t),*P(xa,t+11)),fill=(255,255,255,235),width=3)   # plumb line from the elbow end
    dr.line((*P(xa,ya),*P(xb,yb)),fill=Y,width=5); dr.ellipse((P(xa,ya)[0]-9,P(xa,ya)[1]-9,P(xa,ya)[0]+9,P(xa,ya)[1]+9),fill=Y,outline=(20,24,28,255),width=2)
    hx,hy=P(o['hx'],o['hy']); dr.ellipse((hx-11,hy-11,hx+11,hy+11),outline=(255,255,255,255),width=4)
    label(dr,(16,16),name,FB(40)); label(dr,(16,76),f"{(k-c)/240*1000:+.0f} ms",FR(30))
    label(dr,(16,im.size[1]-20),f"Forearm {o['tilt']:.0f}° off plumb, hand outside the elbow",FB(30),anchor='ls')
    Image.alpha_composite(im,ov).convert('RGB').save(OUT+f'fig_rear_{j}.jpg',quality=86); print('rear',name,k-c,round(o['tilt'],1))
# ---- cut: thick / made / thin on the left cut, frame before impact
C=json.load(open('out/cut.json')); clips=paths.clips('cut')
for j,(n,name) in enumerate(((3,'Thick'),(5,'Made'),(1,'Thin')),1):
    d=np.load(f'out/cut/{n}.npz'); coll=int(d['coll']); f0=int(d['f0']); ob=np.nanmedian(d['ob'][:coll-f0-5],0); r=[x for x in C if x['n']==n][0]
    fr=grab(clips[n-1],{coll-3})[coll-3]; lam=r['lam']
    # cue-ball circle at impact from the fitted path: lateral offset lam*2R from the object ball, scaled to the object ball's size
    x0,y0,x1,y1=int(ob[0]-330),int(ob[1]-260),int(ob[0]+250),int(ob[1]+150); Z=1.8
    im=Image.fromarray(cv2.cvtColor(cv2.resize(fr[y0:y1,x0:x1],None,fx=Z,fy=Z,interpolation=cv2.INTER_LANCZOS4),cv2.COLOR_BGR2RGB)).convert('RGBA')
    ov=Image.new('RGBA',im.size,(0,0,0,0)); dr=ImageDraw.Draw(ov); P=lambda x,y:((x-x0)*Z,(y-y0)*Z)
    cx,cy=P(ob[0],ob[1]); rr=ob[2]*Z*1.04; dr.ellipse((cx-rr,cy-rr,cx+rr,cy+rr),outline=(255,255,255,240),width=3)
    xc=ob[0]+lam*2*ob[2]*1.04; px,_=P(xc,0)
    dr.line((cx,cy-rr-150,cx,cy+rr+20),fill=(255,255,255,235),width=3); dr.line((px,cy-rr-150,px,cy+rr+20),fill=Y,width=4)
    yb=cy-rr-120; dr.line((px,yb,cx,yb),fill=Y,width=4)
    label(dr,((px+cx)/2,yb-18),f"{abs(lam)*57.15:.0f} mm",FB(34),anchor='ms')
    label(dr,(16,16),f"{name} (shot {n})",FB(40)); label(dr,(16,im.size[1]-20),f"Centres {abs(lam):.2f} ball widths apart at impact",FB(30),anchor='ls')
    Image.alpha_composite(im,ov).convert('RGB').save(OUT+f'fig_cut_{j}.jpg',quality=86); print('cut',name,lam)
