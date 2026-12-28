from flat14.scene import *
from flat14.routes import ports
from flat14.weave import weave
from flat11.engine import path as spline
from clean import v
def post(src,dst):
 report=json.load(open(dst/'scene.json'));svg=(dst/'v14.svg').read_text();overlay=(dst/'overlay.svg').read_text()
 objects,routes=ports(src);woven=weave(src)
 H,W=src.shape[:2];draw='';tested=0
 for i,z in enumerate(routes):
  if not z['confirmed']:continue
  p=np.array(z['path'],float)+.5
  draw+=f'<path d="M{" L".join(xy(q) for q in p)}" stroke="#077c70" stroke-width="3" fill="none"/>'
  for q,color in [(p[0],"#1c67db" if z['direction']=='forward' else "#ef5511"),(p[-1],"#ef5511")]:
   draw+=f'<circle cx="{q[0]}" cy="{q[1]}" r="4.5" fill="{color}" stroke="white"/>'
 for i,z in enumerate(woven):
  x,y=z['at'];p=np.array(z['above'])
  draw+=f'<circle cx="{x}" cy="{y}" r="15" fill="none" stroke="#ff8d08" stroke-width="2"/><path d="{spline(p)}" fill="none" stroke="#ff8d08" stroke-width="2"/>'
  roi=(int(x)-26,int(y)-26,int(x)+26,int(y)+26)
  def raster(s):return v.si.render_svg_same_scale(s,w=W,h=H,roi=roi)
  original=raster(svg);ref=src[roi[1]:roi[3],roi[0]:roi[2]]
  bare=re.sub('<g id="trace11_.*?</g>','',svg);protect=(raster(bare)!=original).any(2) if bare!=svg else np.zeros(ref.shape[:2],bool)
  best=None
  for scale in [.58,.86,1.]:
   chunk=f'<g id="weave14_{i}"><path d="{spline(p)}" fill="none" stroke="{z["color"]}" stroke-width="{z["width"]*scale:.2f}"/></g>'
   trial=svg.replace('</svg>',chunk+'</svg>');res=raster(trial);mask=(res!=original).any(2)
   if not mask.any() or protect[mask].any():continue
   delta=(diff(res,ref)-diff(original,ref))[mask]
   if delta.mean()<-.2 and delta.max()<30 and (best==None or delta.sum()<best[0]):best=(float(delta.sum()),trial,chunk)
  if best:
   svg=best[1];overlay=overlay.replace('</svg>',best[2]+'</svg>');z['accepted']=True;tested+=1
 report.update(route_boxes=objects,routes=routes,woven=woven)
 (dst/'overlay.svg').write_text(overlay.replace('</svg>',draw+'</svg>'))
 (dst/'scene.json').write_text(json.dumps(report,indent=1))
 (dst/'v14.svg').write_text(svg)
 print(dst.name,'routes',len(routes),sum(t['confirmed'] for t in routes),'layers',len(woven),tested,flush=True)
