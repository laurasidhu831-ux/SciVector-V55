from net import *
from pathlib import Path
import sys, json,hashlib,time
import v53_redraw as v
from skimage.metrics import structural_similarity
def read(p):return cv2.imread(str(p))[:,:,::-1].copy()
def hexcol(x):return '#%02x%02x%02x'%tuple(np.clip(np.rint(x),0,255).astype(int))
def grad(index,x,y,rx,ry,angle,colors,opacities,offsets,fx=0,fy=0):
 name=f"rTwo{index}"
 stops=''.join(f'<stop offset="{t}" stop-color="{hexcol(c)}" stop-opacity="{o}"/>' for t,c,o in zip(offsets,colors,opacities))
 focus=f' fx="{.5+fx*.5}" fy="{.5+fy*.5}"' if fx else ''
 return (f'<radialGradient id="{name}"{focus}>{stops}</radialGradient>',f'<ellipse transform="translate({x:.2f} {y:.2f}) rotate({angle:.1f})" rx="{rx:.2f}" ry="{ry:.2f}" fill="url(#{name})"/>')
def propose(src,base,maps):
 p,gap,edge=maps;H,W=p.shape
 gray=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY).astype('f');bgray=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY).astype('f')
 from spheres import fit
 points=fit(src,base,maps)
 # Identify missing dark gaps and lost light ridges. Fit one soft ellipse to each short residual component.
 residual=bgray-gray
 for sign in [1,-1]:
  prob=np.maximum(gap,edge*.81) if sign==1 else edge
  mask=((prob>.36)&(residual*sign>10)).astype('uint8')
  count,lab,stats,_=cv2.connectedComponentsWithStats(mask)
  for j,(x,y,w,h,n) in enumerate(stats[1:],1):
   if n<5 or n>250 or max(w,h)>32:continue
   sl=np.s_[y:y+h,x:x+w];f=lab[sl]==j
   if n<w*h*.24:continue
   amp=(residual[sl][f]*sign).mean()
   if amp<14:continue
   pts=np.column_stack(np.where(f)[::-1]);mu=pts.mean(0)
   vals,V=np.linalg.eigh(np.cov(pts.T));rx,ry=2.55*np.sqrt(np.maximum(vals[::-1],.15))
   if rx>16:continue
   col=np.median(src[sl][f],0)
   if np.abs(src[sl][f].astype(float)-col).mean()>amp*.97:continue
   angle=np.degrees(np.arctan2(V[1,1],V[0,1]))
   item=(mu[0]+x+.5,mu[1]+y+.5,rx,ry,angle,[col]*3,[.86,.68,0],[0,.58,1])
   points.append((float(amp*n*prob[sl][f].mean()),'valley' if sign==1 else 'light',item))
 return points
def apply(base,points):
 defs=[];shapes=[];types={}
 for i,(_,kind,item) in enumerate(points):
  a,b=grad(i,*item);defs.append(a);shapes.append(b);types[kind]=types.get(kind,0)+1
 if not shapes:return base,types
 return base.rsplit('</svg>',1)[0]+'<defs>'+''.join(defs)+'</defs><g id="round2-neural-detail">'+''.join(shapes)+'</g></svg>',types
def run(folder):
 t=time.time();src=read(folder/'original.png');h,w=src.shape[:2];base=(folder/'old.svg').read_text();old=v.si.render_svg_same_scale(folder/'old.svg',w=w,h=h)
 assert np.array_equal(old,read(folder/'old.png'))
 maps=detect(src);points=propose(src,old,maps)
 cap=max(24,min(1300,round(base.count('<path')*.25)))
 centers=sorted([e for e in points if e[1]=='center'],key=lambda x:-x[0])[:cap//2]
 points=centers+sorted([e for e in points if e[1]!='center'],key=lambda x:-x[0])[:cap-len(centers)]
 def render(points):
  s,k=apply(base,points);return s,k,v.si.render_svg_same_scale(s,w=w,h=h)
 s,k,out=render(points)
 # Reject edits whose entire local footprint fails to improve the actual SVG rendering.
 delta=(np.abs(src.astype('f')-old)-np.abs(src.astype('f')-out)).mean(2)
 keep=[]
 for entry in points:
  x,y,rx,ry,ang,*_=entry[2];r=int(np.ceil(max(rx,ry)));x=int(x);y=int(y)
  crop=delta[max(y-r,0):y+r+1,max(x-r,0):x+r+1]
  if crop.sum()>max(8,rx*ry*.6):keep.append(entry)
 s,k,out=render(keep)
 from line_guard import guard
 keep,removed=guard(src,old,out,keep,render)
 if removed:s,k,out=render(keep)
 gray=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY);edges=cv2.Canny(src,40,100)>0
 bh=lambda im:cv2.morphologyEx(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),cv2.MORPH_BLACKHAT,np.ones((7,7),'uint8')).astype(float)
 orig_gap=bh(src);mask=orig_gap>17
 def metrics(im):
  err=abs(im.astype('f')-src).mean(2)
  return dict(mae=float(err.mean()),edge=float(err[edges].mean()),gap=float(abs(bh(im)-orig_gap)[mask].mean()),ssim=structural_similarity(src,im,channel_axis=2))
 before=metrics(old);after=metrics(out)
 if after['mae']>=before['mae'] or after['edge']>before['edge']*1.002 or after['ssim']<before['ssim']-.0001:
  s,k,out=base,{},old;after=before
 assert '<image' not in s and 'data:image' not in s
 (folder/'new.svg').write_text(s);cv2.imwrite(str(folder/'new.png'),out[:,:,::-1])
 meta=dict(line_guard_removed=removed,old=before,new=after,objects=k,proposed=len(points),paths=base.count('<path'),changed=float((old!=out).any(2).mean()),seconds=time.time()-t,checkpoint=hashlib.sha256(Path('detail.pt').read_bytes()).hexdigest())
 (folder/'metrics.json').write_text(json.dumps(meta,indent=2));print(folder,k,before,after,flush=True)
