"""First-pass pictures of the long stops, drawn on the clips' own frames. Writes into the report folder:

  fig_tip_1.jpg .. fig_tip_3.jpg   long stop 3 at address, at the top of the backswing and in the last frame before contact:
                                   the cue's line carried to the ball, and how far from the ball's centre it meets it
  fig_pivot.jpg                    long stop 3: the cue's line at address and at contact on one frame, and where they cross
  fig_tip_triptych.jpg, fig_body_1.jpg .. fig_body_3.jpg, fig_body.jpg     first-draft pictures the page no longer uses

Reads report/data.json (key "shots", from export.py), out/stop_results.json (scale and ball fit), out/stop-3.npz,
out/pose-5.npy and the clips of long stops 3 and 5.

Usage: python frames.py
"""
import json, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import paths, settings, contact_height
from palette import CUE
OUT=paths.REPORT
# In a run with the reading of contact_height.py the pictures "at contact" show the last frame taken before the contact
# time and the cue's line as that reading gives it at the contact time, and the height printed is the shot's contact height.
BEFORE_HIT=settings.CONTACT_READING=='before_hit'
D=json.load(open(OUT+'data.json'))['shots']
SR={o['n']:o for o in json.load(open('out/stop_results.json'))}   # scale and ball fit at full precision (data.json keeps 3 decimals)
_FB,_FR=paths.fonts()
FB=lambda s: ImageFont.truetype(_FB,s); FR=lambda s: ImageFont.truetype(_FR,s)
def clip(i): return paths.clip('stop', i)
def frames(i,ks):
    cap=cv2.VideoCapture(clip(i)); out={}
    k0=min(ks); cap.set(1,k0-1); cur=k0-1
    while cur<=max(ks):
        ok,fr=cap.read()
        if cur in ks: out[cur]=fr.copy()
        cur+=1
    return out
def med_line(L,k,w=3):
    return float(np.nanmedian(L[k-w:k+w+1,0])),float(np.nanmedian(L[k-w:k+w+1,1]))
OR=(48,114,244)[::-1]; 
def label(dr,xy,txt,font,fill=(255,255,255),bg=(20,24,28,215),pad=6,anchor='la'):
    b=dr.textbbox(xy,txt,font=font,anchor=anchor); dr.rounded_rectangle((b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad),5,fill=bg); dr.text(xy,txt,font=font,fill=fill,anchor=anchor)

# ---------- Figure 1: tip triptych (shot 3)
i=3; S=D[i-1]; d=np.load(f'out/stop-{i}.npz'); L=d['line']; c=S['c']; mm=SR[i]['mm_per_px']; bx,by=SR[i]['ball_fit'][:2]; rpx=28.9*0.989/mm
klast=c-1; AT=None; tref=c             # the frame "at contact"; in a run with the reading of contact_height.py also the line at the contact time; times count from tref
if BEFORE_HIT:
    q=[x for x in contact_height.saved_shots(paths.OUT) if (x.block,x.n)==('stop',i)][0]; klast=contact_height.last_frame_before(q.cs); tref=q.cs
    if S['contact'] is None: raise SystemExit(f'long stop {i}, the example of these pictures, has no trusted contact height: choose another shot')
    AT=contact_height.line_at_contact(L,q.h,c,q.cs,(bx,by),rpx/28.575,S['contact'])
ks={'Address':c-241,'Top of backswing':c-22,'Last frame before contact':klast}
F=frames(i,set(ks.values())|{c-1}); Z=4; W,H=300,150; tiles=[]
for name,k in ks.items():
    a,b=med_line(L,k,3 if name!='Last frame before contact' else 1)
    if name.startswith('Last'):
        kk=np.arange(c-8,c); pa=np.polyfit(kk,L[kk,0],1); pb=np.polyfit(kk,L[kk,1],1); a,b=np.polyval(pa,k),np.polyval(pb,k)
        if AT: a,b=AT
    x0,y0=int(bx-200),int(by-75)
    im=Image.fromarray(cv2.cvtColor(cv2.resize(F[k][y0:y0+H,x0:x0+W],None,fx=Z,fy=Z,interpolation=cv2.INTER_LANCZOS4),cv2.COLOR_BGR2RGB)).convert('RGBA')
    ov=Image.new('RGBA',im.size,(0,0,0,0)); dr=ImageDraw.Draw(ov)
    P=lambda x,y:((x-x0)*Z,(y-y0)*Z)
    cx,cy=P(bx,by); r=rpx*Z
    dr.ellipse((cx-r,cy-r,cx+r,cy+r),outline=(255,255,255,230),width=2)
    dr.line((cx-r-14,cy,cx+r+14,cy),fill=(255,255,255,200),width=1); dr.line((cx,cy-r-14,cx,cy+r+14),fill=(255,255,255,200),width=1)
    # cue line: solid over shaft, dashed projection into ball
    xe=bx-rpx-2
    dr.line((*P(x0,a*x0+b),*P(xe,a*xe+b)),fill=CUE,width=3)
    for t in np.arange(xe,bx+rpx+10,6): dr.line((*P(t,a*t+b),*P(t+3,a*(t+3)+b)),fill=CUE,width=3)
    yh=a*bx+b; px,py=P(bx,yh); dr.ellipse((px-7,py-7,px+7,py+7),fill=CUE,outline=(20,24,28,255),width=2)
    hmm=((yh-by)/np.hypot(a,1))/rpx*28.575
    # bracket
    xb=cx+r+30; dr.line((xb,cy,xb,py),fill=(255,255,255,255),width=3); dr.line((xb-8,cy,xb+8,cy),fill=(255,255,255,255),width=3); dr.line((xb-8,py,xb+8,py),fill=(255,255,255,255),width=3)
    label(dr,(18,H*Z-22),f"Cue line meets the ball {abs(hmm):.1f} mm {'below' if hmm>0 else 'above'} centre",FB(42),anchor="ls")
    tms=f"{(k-tref)/240*1000:+.1f}" if BEFORE_HIT and name.startswith('Last') else f"{(k-tref)/240*1000:+.0f}"   # the last frame can lie a fraction of a millisecond before the contact time
    label(dr,(18,18),name,FB(44)); label(dr,(18,84),f"{tms} ms   cue angle {np.degrees(np.arctan(a)):.1f}°",FR(32))
    tiles.append(Image.alpha_composite(im,ov).convert('RGB')); tiles[-1].save(OUT+f'fig_tip_{len(tiles)}.jpg',quality=88)
    print(name,k-c,round(hmm,2))
g=12; canvas=Image.new('RGB',(tiles[0].width*3+2*g,tiles[0].height),(255,255,255))
for j,t in enumerate(tiles): canvas.paste(t,(j*(t.width+g),0))
canvas.save(OUT+'fig_tip_triptych.jpg',quality=88)

# ---------- Figure 2: pivot (shot 3) : address line vs contact line on the contact frame, full cue
fr=F[klast]; a1,b1=med_line(L,c-241,5); kk=np.arange(c-8,c); a2=np.polyval(np.polyfit(kk,L[kk,0],1),c-1); b2=np.polyval(np.polyfit(kk,L[kk,1],1),c-1)
if AT: a2,b2=AT
bd=d['band']; gx=float(np.nanmedian(bd[c-3:c,0])); 
x0,x1=int(max(0,gx-140)),int(min(1920,bx+70)); ymid=(a2*(x0+x1)/2+b2); y0,y1=int(ymid-200),int(ymid+170)
Zp=1.5
im=Image.fromarray(cv2.cvtColor(cv2.resize(fr[y0:y1,x0:x1],None,fx=Zp,fy=Zp,interpolation=cv2.INTER_LANCZOS4),cv2.COLOR_BGR2RGB)).convert('RGBA')
ov=Image.new('RGBA',im.size,(0,0,0,0)); dr=ImageDraw.Draw(ov); P=lambda x,y:((x-x0)*Zp,(y-y0)*Zp)
xs=gx-110; xe=bx+rpx+15
for t in np.arange(xs,xe,14): dr.line((*P(t,a1*t+b1),*P(t+8,a1*(t+8)+b1)),fill=(120,200,255,255),width=3)
dr.line((*P(xs,a2*xs+b2),*P(xe,a2*xe+b2)),fill=CUE,width=3)
xpiv=(b2-b1)/(a1-a2); pp=P(xpiv,a1*xpiv+b1); dr.ellipse((pp[0]-9,pp[1]-9,pp[0]+9,pp[1]+9),outline=(255,255,255,255),width=3)
dt=((a1*bx+b1)-(a2*bx+b2))*mm; pb_=P(bx,a2*bx+b2)
txt=f"lines cross here, {(bx-xpiv)*mm:.0f} mm behind the ball (the bridge)"; xl=pp[0]
if BEFORE_HIT:                         # keep this label clear of the one at the tip (in the first version the two overlapped)
    over=dr.textbbox((xl,pp[1]-52),txt,font=FB(26),anchor='ma')[2]+6-(dr.textbbox((pb_[0]+40,pb_[1]-70),f"tip line {dt:.0f} mm higher",font=FB(26),anchor='ra')[0]-6-10)
    xl-=max(0,over)
label(dr,(xl,pp[1]-52),txt,FB(26),anchor='ma')
dg=((a2*gx+b2)-(a1*gx+b1))*mm; pg=P(gx,a2*gx+b2)
label(dr,(pg[0]-60,pg[1]+46),f"grip end {dg:.0f} mm lower at contact",FB(26),anchor='la')
label(dr,(pb_[0]+40,pb_[1]-70),f"tip line {dt:.0f} mm higher",FB(26),anchor='ra')
label(dr,(18,18),"Dashed blue: cue line at address   Solid violet: cue line at contact",FB(26))
Image.alpha_composite(im,ov).convert('RGB').save(OUT+'fig_pivot.jpg',quality=88)
print('pivot',(bx-xpiv)*mm,dg,dt)

# ---------- Figure 3: body (shot 5): address, contact, +100 ms
i=5; S=D[i-1]; c=S['c']; mm=SR[i]['mm_per_px']; Pz=np.load(f'out/pose-{i}.npy')  # index 0 = c-480
ks=[('Before the final stroke',c-380),('Contact',c-1),('100 ms after contact',c+24)]
F=frames(i,set(k for _,k in ks)); tiles=[]
ref={j:np.nanmedian(Pz[0:200,j,:2],0) for j in (14,12,0)}
x0,x1,y0,y1=150,1150,150,800
for name,k in ks:
    im=Image.fromarray(cv2.cvtColor(F[k][y0:y1,x0:x1],cv2.COLOR_BGR2RGB)).convert('RGBA'); ov=Image.new('RGBA',im.size,(0,0,0,0)); dr=ImageDraw.Draw(ov)
    idx=k-(c-480); P=lambda x,y:(x-x0,y-y0)
    def pt(j): return np.nanmedian(Pz[max(0,idx-2):idx+3,j,:2],0)
    e,s_,n=pt(14),pt(12),pt(0)
    dr.line((*P(*s_),*P(*e)),fill=(255,255,255,230),width=4)
    for j,nm,colr in ((14,'elbow',(255,196,0,255)),(12,'shoulder',(120,200,255,255)),(0,'head',(255,130,170,255))):
        rx,ry=ref[j]; x,y=pt(j)
        dr.line((*P(rx-70,ry),*P(rx+70,ry)),fill=(255,255,255,235),width=2)
        q=P(x,y); dr.ellipse((q[0]-9,q[1]-9,q[0]+9,q[1]+9),fill=colr,outline=(20,24,28,255),width=2)
        dy=-(y-ry)*mm
        label(dr,(q[0]+18,q[1]-4) if nm!='head' else (q[0]-10,q[1]+44),f"{nm} {'down' if dy<-0.5 else 'up' if dy>0.5 else ''} {abs(dy):.0f} mm".replace('  ',' '),FB(34),anchor="lm" if nm!="head" else "rm")
    label(dr,(16,16),name,FB(42))
    tiles.append(Image.alpha_composite(im,ov).convert('RGB')); tiles[-1].save(OUT+f'fig_body_{len(tiles)}.jpg',quality=85)
g=10; canvas=Image.new('RGB',(tiles[0].width*3+2*g,tiles[0].height),(255,255,255))
for j,t in enumerate(tiles): canvas.paste(t,(j*(t.width+g),0))
canvas.save(OUT+'fig_body.jpg',quality=85); print(canvas.size)
