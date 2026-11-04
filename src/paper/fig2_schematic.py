"""Fig 2: synthetic schematic of the input variants (no dataset images). Usage: python fig2_schematic.py OUT_DIR"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rng=np.random.default_rng(7); S=680
def spiral(turns=3, a=12, b=None, n=4000, cx=340, cy=340):
    th=np.linspace(0, 2*np.pi*turns, n); b=b or (290-a)/(2*np.pi*turns); r=a+b*th
    return cx+r*np.cos(th), cy+r*np.sin(th), th
def paper(tint=(232,236,250)):
    im=np.ones((S,S,3))*np.array(tint); im+=rng.normal(0,3,im.shape); return Image.fromarray(np.clip(im,0,255).astype(np.uint8))
def draw_line(im, x, y, col, w):
    d=ImageDraw.Draw(im); d.line(list(zip(x,y)), fill=col, width=w, joint="curve"); return im
# São Paulo-like: printed black guide + blue drawn trace with tremor
gx,gy,th=spiral()
sp=paper(); sp=draw_line(sp,gx,gy,(25,25,25),4)
trem=2.5*np.sin(th*23)+np.cumsum(rng.normal(0,0.35,len(th))); trem-=np.convolve(trem,np.ones(400)/400,'same')*0.6
dx=gx+ (trem+3)*np.cos(th); dy=gy+(trem+3)*np.sin(th)
sp=draw_line(sp,dx,dy,(40,55,170),4).filter(ImageFilter.GaussianBlur(0.7))
# ParkD-like: grey pencil on paper, no printed guide, lower resolution
hx,hy,th2=spiral(turns=3.2)
t2=1.8*np.sin(th2*17)+np.cumsum(rng.normal(0,0.3,len(th2))); t2-=np.convolve(t2,np.ones(400)/400,'same')*0.6
pk=paper((236,236,236)); pk=draw_line(pk,hx+t2*np.cos(th2),hy+t2*np.sin(th2),(120,120,120),3).filter(ImageFilter.GaussianBlur(0.8)).resize((256,256),Image.BICUBIC)
def masks(im):
    a=np.asarray(im.convert("RGB")).astype(float); lum=0.299*a[...,0]+0.587*a[...,1]+0.114*a[...,2]; blu=a[...,2]-(a[...,0]+a[...,1])/2; dark=lum<150
    def bw(m): o=np.full(a.shape,255,np.uint8); o[m]=0; return o
    return bw(dark&(blu>25)), bw(dark&(np.abs(blu)<=15)), bw(dark)
d,t,b=masks(sp); _,_,pb=masks(pk)
panels=[(sp,"A  São Paulo-type scan"),(d,"B  Drawing-only mask"),(t,"C  Template-only mask"),(b,"D  Binarised (all dark pixels)"),(pk,"E  ParkD-type scan"),(pb,"F  ParkD-type, binarised")]
fig,ax=plt.subplots(2,3,figsize=(7.5,5.4))
for a_,(im,lab) in zip(ax.ravel(),panels):
    a_.imshow(np.asarray(im),cmap="gray",vmin=0,vmax=255,interpolation="nearest"); a_.set_xticks([]); a_.set_yticks([])
    a_.set_title(lab,fontsize=9,loc="left")
    for s in a_.spines.values(): s.set_linewidth(0.6)
plt.tight_layout()
import os, sys
OUT=sys.argv[1] if len(sys.argv)>1 else "."
os.makedirs(OUT,exist_ok=True)
plt.savefig(os.path.join(OUT,"Fig2.png"),dpi=200); plt.savefig(os.path.join(OUT,"Fig2.tif"),dpi=400,pil_kwargs={"compression":"tiff_lzw"})
print("ok")

