import cv2,numpy as np,re
import v53_redraw as v
from line_guard import lost
def render(svg,src):return v.si.render_svg_same_scale(svg,w=src.shape[1],h=src.shape[0])
def col(c):return '#%02x%02x%02x'%tuple(np.clip(np.rint(c),0,255).astype(int))
def diff(a,b):return abs(a.astype('f')-b).mean(2)
def clean(s,src,before):
 # Identify visible pixels using an independent ID pass. Leave referenced paths untouched.
 paths=re.findall(r'<path\b[^>]+/>',s)
 refs=set(re.findall(r'href="#([^"]+)"',s));eligible=[]
 for i,p in enumerate(paths):
  idm=re.search(' id="([^"]+)"',p)
  if idm and idm[1] not in refs and 'fill="' in p and 'fill="none"' not in p:eligible.append(i)
 def merge(changes):
  it=iter(range(len(paths)))
  return re.sub(r'<path\b[^>]+/>',lambda m:changes.get(next(it),m[0]),s)
 def paint(p,fill):
  return re.sub(r'(fill|stroke)="(?!none)[^"]+"',lambda m:m[1]+'="'+fill+'"',p)
 def code(i):return ((i+1)*1234577)%16777216
 coded=merge({i:paint(paths[i],f'#{code(i):06x}') for i in eligible})
 rgb=render(coded,src).astype(np.int64);ids=(((rgb[:,:,0]*256+rgb[:,:,1])*256+rgb[:,:,2])*pow(1234577,-1,16777216))%16777216-1
 yy,xx=np.where((ids>=0)&(ids<len(paths)));indices=ids[yy,xx];idx=np.argsort(indices)
 buckets={int(indices[g[0]]):(yy[g],xx[g]) for g in np.split(idx,np.flatnonzero(np.diff(indices[idx]))+1) if len(g)}
 defs={};changes={};small=set();rois={}
 for i in eligible:
  if i not in buckets:continue
  y,x=buckets[i];n=len(y);w=np.ptp(x)+1;h=np.ptp(y)+1
  if w*h>120000 or n<2:continue
  rois[i]=np.s_[max(0,y.min()-2):y.max()+3,max(0,x.min()-2):x.max()+3]
  if n<16 and max(w,h)<11:
   changes[i]='';small.add(i);continue
  if n<16 or n>18000 or min(w,h)<3 or "url(#V50_R" in paths[i] or "url(#SciGrad_R" in paths[i]:continue
  # Replace flat facets by a continuous colour ramp estimated from the uncovered interior.
  pix=src[y,x].astype('f');p0=np.median(pix,0);xy=np.stack([x-x.mean(),y-y.mean()],1)
  axis=np.linalg.lstsq(xy,(pix-p0).mean(1),rcond=None)[0]
  if np.linalg.norm(axis)<.22:continue
  axis/=np.linalg.norm(axis);t=xy@axis;lo,hi=np.percentile(t,[4,96])
  if hi-lo<2:continue
  c0=np.median(pix[t<=lo+.23*(hi-lo)],0);c1=np.median(pix[t>=hi-.23*(hi-lo)],0)
  if abs(c1-c0).mean()<6:continue
  z=np.clip((t-lo)/(hi-lo),0,1)[:,None];pred=c0+(c1-c0)*z
  if abs(pix-pred).mean()>abs(pix-before[y,x]).mean()-.3:continue
  start=np.array([x.mean()+.5,y.mean()+.5])+lo*axis;end=start+(hi-lo)*axis
  defs[i]=f'<linearGradient id="shape3_{i}" gradientUnits="userSpaceOnUse" x1="{start[0]:.1f}" y1="{start[1]:.1f}" x2="{end[0]:.1f}" y2="{end[1]:.1f}"><stop stop-color="{col(c0)}"/><stop offset="1" stop-color="{col(c1)}"/></linearGradient>'
  changes[i]=paint(paths[i],f'url(#shape3_{i})')
 def svg():
  return merge(changes).replace('<defs>','<defs>'+''.join(defs.get(i,'') for i in changes),1)
 for _ in range(3):
  out=render(svg(),src);delta=diff(src,out)-diff(src,before);bad=lost(src,before,out)
  reject=[]
  for i in changes:
   y,x=buckets[i];r=rois[i]
   if bad[r].any() or delta[y,x].mean()>(2.5 if i in small else -.2) or delta[r].sum()>(32 if i in small else 0) or (i in small and delta[r].max()>22):reject.append(i)
  if not reject:break
  for i in reject:del changes[i]
 return svg(),dict(dropped=len(small.intersection(changes)),ramps=len(set(defs).intersection(changes)),small=len(small))
