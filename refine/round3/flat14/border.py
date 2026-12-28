from flat14.scene import *
from flat11.engine import path as spline
from clean import v
def border(src,base,dst):
 g=json.load(open(dst/'scene.json'))
 if not g['woven']:return
 svg=(dst/'v14.svg').read_text();overlay=(dst/'overlay.svg').read_text()
 H,W=src.shape[:2];old=render(svg,src)
 for j,z in enumerate(g['woven']):
  p=np.array(z['above']);x,y=map(int,z['at']);w=z['width']
  if w<3 or min(x,y,W-x,H-y)<29:continue
  normals=np.array([perp(norm(d)) for d in np.gradient(p,axis=0)])
  shade=np.median(sample(old,p),0)
  if np.linalg.norm(shade-np.array(list(bytes.fromhex(z['color'][1:]))))>32:continue
  roi=(x-25,y-25,x+25,y+25)
  def raster(s):return v.si.render_svg_same_scale(s,w=W,h=H,roi=roi)
  cur=raster(svg);ref=src[y-25:y+25,x-25:x+25];best=None
  bare=re.sub('<g id="trace11_.*?</g>','',svg)
  if bare!=svg and (raster(bare)!=cur).any():continue
  offsets=np.arange(w*.5-.65,w*.5+2.8,.2)
  for sign in [1,-1]:
   grid=p[:,None]+normals[:,None]*offsets[:,None]*sign
   pix=sample(src,grid.reshape(-1,2)).reshape(len(p),-1,3).astype(float)
   dist=offsets[np.argmin(pix.mean(2),axis=1)]
   if np.std(dist)>.6 or np.median(pix.mean(2).min(1))>shade.mean()-25:continue
   line=p+normals*np.median(dist)*sign;paint=sample(old,line)
   tone=np.median(paint[paint.mean(1).argsort()[:5]],0)
   if np.linalg.norm(tone-shade)<36:continue
   curve=spline(line)
   for size in [.6,1.,1.45]:
    chunk=f'<g id="rim14_{j}_{int(sign>0)}"><path d="{curve}" fill="none" stroke="{col(tone)}" stroke-width="{size}" stroke-linecap="round"/></g>'
    after=raster(svg.replace('</svg>',chunk+'</svg>'));d=diff(after,ref)-diff(cur,ref)
    if d.sum()<-75 and d.max()<30 and (best is None or d.sum()<best[0]):best=(float(d.sum()),chunk)
  if best:
   svg=svg.replace('</svg>',best[1]+'</svg>');overlay=overlay.replace('</svg>',best[1]+'</svg>');z['rim']=True
 final=render(svg,src)
 if diff(final,src).mean()<diff(old,src).mean():
  g.update(changed=int((render(base,src)!=final).any(2).sum()),after=float(diff(final,src).mean()))
  (dst/'scene.json').write_text(json.dumps(g,indent=1));(dst/'v14.svg').write_text(svg);(dst/'overlay.svg').write_text(overlay)
