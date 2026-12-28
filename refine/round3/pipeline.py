from model import infer
from clean import *
from pathlib import Path
from skimage.metrics import structural_similarity
import json,sys,shutil,time,hashlib
def read(p):return cv2.imread(str(p))[:,:,::-1].copy()
from optimized import fit
def add(s,items):
 if not items:return s
 defs=[];objects=[]
 for i,(x,y,r,fx,fy,cs) in enumerate(items):
  stops=''.join(f'<stop offset="{t}" stop-color="{col(z)}" stop-opacity="{op}"/>' for t,z,op in zip([.09,.49,.75,.92,1],[*cs,cs[-1]],[.99,.99,.98,.84,0]))
  defs.append(f'<radialGradient id="p3_{i}" fx="{.5+fx*.5:.3f}" fy="{.5+fy*.5:.3f}">{stops}</radialGradient>')
  objects.append(f'<circle cx="{x+.5}" cy="{y+.5}" r="{r:.2f}" fill="url(#p3_{i})"/>')
 return s.rsplit('</svg>',1)[0]+'<defs>'+''.join(defs)+'</defs><g id="particle-instances">'+''.join(objects)+'</g></svg>'
def prune(s,items,src):
 mask=np.zeros(src.shape[:2],'uint8')
 for x,y,r,*_ in items:cv2.circle(mask,(x,y),round(.85*r),1,-1)
 removed=set()
 def drop(m):
  x,y=map(float,m.group(1,2))
  if mask[int(y),int(x)] and max(float(m[3]),float(m[4]))<14:removed.add(m[5]);return ''
  return m[0]
 s=re.sub(r'<ellipse transform="translate\(([\d.]+) ([\d.]+)\) rotate\([^)]+\)" rx="([\d.]+)" ry="([\d.]+)" fill="url\(#(rTwo\d+)\)"/>',drop,s)
 s=re.sub(r'<radialGradient id="(rTwo\d+)"[^>]*>.*?</radialGradient>',lambda m:'' if m[1] in removed else m[0],s)
 return s,len(removed)
def run(key):
 t=time.time();f=Path('results')/key;f.mkdir(parents=True,exist_ok=True)
 root=Path('../round2/results')/key
 for name in ['original.png','new.svg','new.png']:
  shutil.copyfile(root/name,f/name.replace('new','old'))
 src=read(f/'original.png');old=read(f/'old.png');s=(f/'old.svg').read_text()
 assert np.array_equal(render(s,src),old)
 base,stats=clean(s,src,old);b=render(base,src);items=fit(src,b);stats['candidates']=len(items)
 for j in range(4):
  pruned,n=prune(base,items,src);final=add(pruned,items);out=render(final,src)
  delta=diff(src,b)-diff(src,out);bad=lost(src,b,out)
  keep=[]
  for it in items:
   x,y,r=it[:3];z=int(np.ceil(r))+1;sl=np.s_[y-z:y+z+1,x-z:x+z+1]
   if delta[sl].sum()>0 and not bad[sl].any():keep.append(it)
  if len(keep)==len(items) or j==3:break
  items=keep
 stats.update(centers=len(items),pruned=n,thin=int(lost(src,old,out).sum()))
 edges=cv2.Canny(src,40,100)>0
 def metrics(im):
  err=diff(src,im);return dict(mae=float(err.mean()),edge=float(err[edges].mean()),ssim=structural_similarity(src,im,channel_axis=2))
 stats.update(old=metrics(old),new=metrics(out),elapsed=time.time()-t,model=hashlib.sha256(Path('r3.pt').read_bytes()).hexdigest())
 print(key,stats,flush=True)
 (f/'new.svg').write_text(final);cv2.imwrite(str(f/'new.png'),out[:,:,::-1]);(f/'metrics.json').write_text(json.dumps(stats,indent=1))
