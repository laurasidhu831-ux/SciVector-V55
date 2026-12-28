from pathlib import Path
import sys,re,json,xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,cv2
from clean import render,col,diff,lost
from skimage.metrics import structural_similarity

def norm(v):return np.linalg.norm(v)
def bez(p,t):
 u=1-t
 return u**3*p[0]+3*u*u*t*p[1]+3*u*t*t*p[2]+t**3*p[3]
def readcurves(s):
 curves=[]
 for m in re.finditer(r'<path id="(Stroke_\d+)" d="(M[^"]+C[^"]+L[^"]+C[^"]+Z)" fill="#(......)"/>',s):
  a=np.asarray(re.findall(r'-?\d+(?:\.\d+)?',m[2]),float)
  if len(a)!=16:continue
  x,y=a.reshape(2,4,2);q=(x+y[::-1])/2
  curves.append((m[1],q,np.array(list(bytes.fromhex(m[3]))),m[0]))
 return curves

def findpairs(s):
 curves=readcurves(s)
 for k,a,c,tag in curves:
  L=norm(a[3]-a[0])
  if L<10:continue
  for j,b,e,tag2 in curves:
   l=norm(b[3]-b[0])
   if l>L or l<L*.32 or norm(c-e)>65:continue
   t=(a[3]-a[0])/L;n=np.array([-t[1],t[0]])
   if (b[3]-b[0])@t<0:b=b[::-1]
   if (b[3]-b[0])@t<.77*l:continue
   d=(b-a[0])@n;z=(b-a[0])@t
   if d[0]*d[-1]<0 or min(abs(d[0]),abs(d[-1]))<.3:continue
   if abs(d[0])<abs(d[-1]):a1=a[::-1];b1=b[::-1]
   else:a1=a;b1=b
   t=(a1[3]-a1[0])/L;n=np.array([-t[1],t[0]])
   if (b1[0]-a1[0])@n<0:n=-n
   end=(b1[0]-a1[0])@t;w=(b1[0]-a1[0])@n
   if abs(end)>.35*L or not .065*L<w<.42*L or (b1[3]-a1[0])@t>L*1.1:continue
   yield k,j,a1,b1,t,n,L,w,c,e,tag,tag2
def xy(p):return '%.2f %.2f'%tuple(p)
def cubic(q):return 'C'+' '.join(map(xy,q[1:]))
def sub(p,f):
 a,b,c,d=p
 return np.array([a,a+(b-a)*f,(1-f)**2*a+2*f*(1-f)*b+f*f*c,bez(p,f)])
def sample(src,q):
 x,y=q.astype(int).T
 return src[np.clip(y,0,len(src)-1),np.clip(x,0,src.shape[1]-1)].astype(float)
def channel(pair,src,idx):
 k,j,a,b,t,n,L,w,c,e,tag,tag2=pair
 ts=np.linspace(.04,.94,25)
 A=np.array([bez(a,x) for x in ts]);B=np.array([bez(b,x) for x in ts])
 # Parallel alternating dark and bright bands indicate a partitioned rim.
 bands=np.array([sample(src,A+z*w*n).mean(1) for z in (1,1.55,2.1)])
 if np.mean((bands[0]+bands[2])*.5-bands[1]>19)>.32:return
 proj=(B-a[0])@t
 gap=(B-a[0])@n-np.interp(proj,(A-a[0])@t,(A-a[0])@n)
 if min(gap)<.55 or gap[-1]>.78*gap[0]:return
 light=sample(src,B-.48*gap[:,None]*n)
 outlines=sample(src,B)
 if np.median(light.mean(1)-outlines.mean(1))<9 or light.mean(1).min()<light.mean()-49:return
 # A long edge and short edge ending in a wedge with one open mouth.
 f=np.interp((b[3]-a[0])@t,(A-a[0])@t,ts)
 # Snap the opening to its locally darkest endpoint, constrained to the taper width.
 a=a.copy();b=b.copy()
 axial=np.linspace(-.32,.1,12)
 cap=a[0]+w*(axial[:,None]*t+np.linspace(-.10,.03,12)[:,None]*n)
 ycap=sample(src,cap).mean(1)+np.abs(axial)*28
 if ycap.min()<sample(src,a[0][None]).mean()+4:a[0]=cap[ycap.argmin()]
 b[0]=b[0]+n*.08*w
 p=sub(a,f)
 shoulder=sample(src,A-n*np.clip(w*.42,1.5,4))
 outer=sample(src,A-n*np.clip(w*1.08,3,12))
 contrast=outer.mean(1)-shoulder.mean(1)
 if np.median(contrast)<4:return
 shade=np.median(shoulder,axis=0)
 shade=shade+(shade-shade.mean())*.60-np.array([9,13,9])
 face=np.percentile(light,74,axis=0)
 wall=.55*e+.45*np.median(outlines,axis=0)+[0,-9,-8]
 deep=.52*c+.48*wall+[6,-3,-7]
 parts=[]
 def path(label,color,d):parts.append(f'<path id="relief_{idx}_{label}" fill="{col(color)}" d="{d}Z"/>')
 # Outer bank runs along the long cubic. Its extent is measured from the cross-sections.
 radii=[]
 for u in np.arange(1,1.35*w,.5):
  radii.append(sample(src,A-u*n).mean(1))
 widths=np.argmax(np.vstack([np.array(radii)>outer.mean(1)-7,np.ones(len(ts))]),axis=0)*.5+1
 h=np.clip(np.median(widths),.42*w,.96*w)
 a0,a1,a2,a3=a
 crest=bez(a,.46)
 peak=crest-n*.75*h
 # Merge the small old end fragments into the adjacent bank, leaving one uninterrupted side wall.
 lateral=sample(src,np.array([a0-.31*w*t+.55*w*n,b[0]-.52*w*t+n*.36*w,b[0]+n*.42*w]))
 side=np.median(lateral,axis=0)
 capguide=b[0]-.48*w*t+n*.36*w
 path('cap',side,'M'+xy(a0-t*.31*w-n*.098*w)+'Q'+xy(a0-.48*w*t+.54*w*n)+' '+xy(capguide)+'Q'+xy(b[0]+n*.57*w)+' '+xy(bez(b,.52)+.24*w*n)+'L'+xy(bez(b,.54)-.34*w*n)+'L'+xy(a0+t*.25*w-.24*w*n))
 path('bank',shade,'M'+xy(a0)+cubic(a)+'Q'+xy(a3-t*.10*L-n*1.26*h)+' '+xy(peak)+'Q'+xy(crest-t*.22*L-n*1.28*h)+' '+xy(a0))
 # Single flat inside face, bounded by the original curves.
 path('bed',face,'M'+xy(p[0])+cubic(p)+'L'+xy(b[3])+cubic(b[::-1])+'L'+xy(p[0]))
 aa=a+np.array([.16,.23,.10,.02])[:,None]*w*n
 path('overhang',deep,'M'+xy(a0)+cubic(a)+'L'+xy(aa[-1])+cubic(aa[::-1]))
 bb=b-n*np.array([.055,.18,.11,0])[:,None]*w
 path('rim',wall,'M'+xy(b[0])+cubic(b)+'L'+xy(bb[-1])+cubic(bb[::-1])+'L'+xy(a0)+ 'L'+xy(a0+n*.02*w-t*.06*w))
 if sample(src,a0[None]).mean()<106:
  ink=sample(src,a0[None])[0]*.65+deep*.35
  path('corner',ink,'M'+xy(a0+.28*w*t)+'L'+xy(a0-.19*w*t-.055*w*n)+'L'+xy(a0+.18*w*n)+'L'+xy(a0+.10*w*n+.13*w*t))
 mid=bez(b,.30)
 path('recess',.59*face+.41*wall,'M'+xy(bez(b,.60)-n*.19*w)+'Q'+xy(mid-n*.47*w)+' '+xy(bez(b,.16)-n*.46*w)+'Q'+xy(bez(b,.02)-n*.24*w)+' '+xy(mid-n*.24*w))
 # A short occlusion accent follows the existing dark ridge in the bank.
 ds=np.array(radii)

 loc=np.argmax((np.median(ds[:max(2,len(ds)//2)],axis=0)-ds.min(0))[12:21])+12
 q=A[loc];u=(A[loc+1]-A[loc-1]);u/=norm(u)
 if ds[:,loc].min()<shade.mean()-12:
  path('fold',.6*wall+.4*shade,'M'+xy(q-u*w*.38)+'Q'+xy(q-n*.48*h)+' '+xy(q+u*w*.4-n*.74*h)+'Q'+xy(q+u*.2*w-n*.15*h)+' '+xy(q))
 return '<g id="relief_'+str(idx)+'">'+''.join(parts)+'</g>'

def planes(s,src,before,pairs):
 # Identify only visible region interiors; no bounding-box approximation at occlusions.
 paths=re.findall(r'<path id="Reg_\d+" [^>]+/>',s)
 if not paths:return s,0
 def recolor(p,c):
  return re.sub(r' (fill|stroke)="(?!none)[^"]+"',lambda m:' '+m[1]+'="'+c+'"',p)
 pat=r'<path id="Reg_\d+" [^>]+/>'
 tags=iter(range(len(paths)))
 coded=re.sub(pat,lambda m:recolor(m[0],'#%06x'%(((next(tags)+1)*125779)%16777216)),s)
 rgb=render(coded,src).astype(np.int64)
 ids=(((rgb[:,:,0]*256+rgb[:,:,1])*256+rgb[:,:,2])*pow(125779,-1,16777216))%16777216-1
 ok=(ids>=0)&(ids<len(paths));yy,xx=np.where(ok);idx=ids[yy,xx]
 order=idx.argsort();idx=idx[order];yy=yy[order];xx=xx[order]
 Y=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY).astype('f')
 avg=cv2.GaussianBlur(Y,(0,0),7)
 change={};anchors=[];cuts=[]
 for _,_,a,b,t,n,L,w,*_ in pairs:
  # Trace the turning point of the opposite surface from bright to dark.
  ls=np.linspace(.08,.98,24);Q=np.array([bez(a,u) for u in ls])
  offsets=np.linspace(w*1.18,w*2.85,30)
  levels=np.stack([sample(src,Q+n*h).mean(1) for h in offsets],axis=1)
  threshold=np.percentile(levels,80,axis=1)-18
  crossed=(levels<threshold[:,None])&(np.arange(len(offsets))>3)
  boundary=Q+n*offsets[crossed.argmax(1)][:,None]
  valid=crossed.any(1)
  if valid.sum()<14:cuts.append(None)
  else:
   u=ls[valid,None];M=np.hstack([(1-u)**2,2*u*(1-u),u**2])
   P=np.linalg.lstsq(M,boundary[valid],rcond=None)[0]
   P-=n*w*.39;P[0]-=t*w*.42;P[2]+=t*w*1.25
   cuts.append('M'+xy(P[0])+'Q'+xy(P[1])+' '+xy(P[2])+'L'+xy(P[2]+n*w*2)+'L'+xy(P[0]+n*w*2)+'Z')
  anchors.append((a,t,n,L,w))
 for sl in np.split(np.arange(len(idx)),np.flatnonzero(np.diff(idx))+1):
  if len(sl)<4 or len(sl)>3800:continue
  x,y=xx[sl],yy[sl];r=idx[sl[0]]
  srcpix=src[y,x];old=before[y,x].astype(float)
  tone=np.median(old,axis=0)
  avgdiff=np.median(avg[y,x]-Y[y,x])
  if np.ptp(tone)>89 or tone.mean()<122 or tone.mean()>245 or np.percentile(abs(old-tone),85)>19:continue
  if np.percentile(Y[y,x],90)-np.percentile(Y[y,x],10)>49:continue
  color=None
  cut=None
  for ci,(a,t,n,L,w) in enumerate(anchors):
   rel=np.stack((x,y),1)+.5-a[0]
   z=rel@t;d=rel@n
   if np.mean((z>-L*.45)&(z<L*1.26)&(d>-w*2.3)&(d<w*2.86))<.78:continue
   z,d=np.median(z),np.median(d)
   if d>w*.75 and len(sl)>40 and tone.mean()>189 and np.ptp(tone)<49:
    cut=cuts[ci]
   if abs(z)<w*.38 and abs(d)<w*.45 and len(sl)<32:
    color=np.median(sample(src,np.array([a[0]-n*.42*w,a[0]-n*.55*w])),axis=0)
   elif len(sl)<16:continue
   elif -w*2.1<d<0 and 170<tone.mean()<222:
    color=tone+(tone-tone.mean())*.32-[0,9,0]
   elif d<0 and tone.mean()>222:
    color=tone+[1,4,4]
   elif d>w and tone.mean()<202:
    color=tone*.56+tone.mean()*.44-[4,2,0]
   elif d>0 and tone.mean()>=218:color=tone+[3,4,4]
  if color is None:
   # Strengthen only soft midtone planes darker than their wider surroundings.
   if len(sl)>15 and 148<tone.mean()<222 and avgdiff>4 and np.ptp(tone)>10 and np.std(Y[y,x])<11:
    color=tone+np.clip((tone-tone.mean())*.17,-4,4)-np.clip(avgdiff*.45,2,6)
   else:continue
  if (Y[y,x]<100).any():continue
  orig=paths[r]
  change[orig]=recolor(orig,col(color))
  if cut:
   ref='relief_clip_'+str(r)
   change[orig]+=f'<defs><clipPath id="{ref}"><path d="{cut}"/></clipPath></defs>'
   # Use an independent path because the original owns its fill.
   change[orig]=change[orig]+recolor(orig,col(np.clip(tone*.26+np.array([145,141,145]),0,tone-8))).replace('<path id="','<path clip-path="url(#'+ref+')" id="facet_')
 return re.sub(pat,lambda m:change.get(m[0],m[0]),s),len(change)

def run(f,prev,d):
 d.mkdir(exist_ok=True,parents=True)
 src=cv2.imread(str(f/'original.png'))[:,:,::-1].copy()
 s=prev.read_text();before=render(s,src)
 pairs=[];groups=[]
 for pair in findpairs(s):
  group=channel(pair,src,len(groups))
  if group:
   pairs.append(pair);groups.append(group)
 base,count=planes(s,src,before,pairs)
 def add(base):
  for pair in pairs:
   for tag in pair[-2:]:base=base.replace(tag,'')
  return base.replace('</svg>',''.join(groups)+'</svg>')
 out=add(base);after=render(out,src)
 if lost(src,before,after).any():
  out=add(s);after=render(out,src);count=0
 if lost(src,before,after).any():
  out=s;after=before;groups=[];count=0
 root=ET.fromstring(out);ids=[e.get('id') for e in root.iter() if e.get('id')]
 assert len(set(ids))==len(ids) and '<image' not in out
 stats=dict(mae=float(diff(src,after).mean()),ssim=structural_similarity(src,after,channel_axis=2),size=len(out.encode()),paths=out.count('<path'),channels=len(groups),planes=count,changed=int(np.any(before!=after,2).sum()),thin_loss=int(lost(src,before,after).sum()))
 (d/'depth.svg').write_text(out);(d/'stats.json').write_text(json.dumps(stats,indent=1));print(d,stats,flush=True)
