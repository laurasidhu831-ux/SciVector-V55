from flat15.style import *
from flat15.occlusion import bridge
import json
def run15(f,prev,dst):
 dst.mkdir(exist_ok=True,parents=True)
 src=cv2.imread(str(f))[:,:,::-1].copy();H,W=src.shape[:2]
 s=(prev/'v14.svg').read_text();old=render(s,src);g=json.load(open(prev/'scene.json'))
 guard=protect(src,old,g,s);labels=np.zeros((H,W),'int32');nodes=[];candidates=[];draw=''
 for rec,mask,score,hidden,full in regions(src):
  x,y,w,h,q=rec;slot=labels[y:y+h,x:x+w];i=len(nodes)+1
  if np.mean(slot[mask>0]>0)>.78:continue
  overlap=[int(j) for j in np.unique(slot[mask>0]) if j]
  slot[mask>0]=i
  pred=cv2.resize(full.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)
  def outline(m):
   return ''.join(polygon(cv2.approxPolyDP(c,1.15,True).reshape(-1,2)+[x+.5,y+.5]) for c in cv2.findContours(m,cv2.RETR_EXTERNAL,2)[0] if cv2.contourArea(c)>12)
  nodes.append(dict(id=i,box=[x,y,w,h],visible=outline(mask),extent=outline(pred),mirror_consistency=score,estimated_hidden=hidden,overlap=overlap))
  if guard[y:y+h,x:x+w].any() or overlap:continue
  t=ellipse(src,old,rec,mask)
  if t is None:continue
  outer,core,shades=t
  if len(shades)==0:continue
  cid=f'instance15_{i}'
  chunk=f'<defs><clipPath id="{cid}">{outer}</clipPath></defs><g clip-path="url(#{cid})">'+outer.replace('/>',f' fill="{col(core)}"/>')+''.join(shades)+'</g>'
  candidates.append((i,chunk,(x,y,w,h)))
 out,after,paint=planes(src,s,old,guard,labels)
 def add(s,arr):return s.replace('</svg>',''.join(t[1] for t in arr)+'</svg>')
 if candidates:
  trial=render(add(out,candidates),src);good=[];delta=diff(trial,src)-diff(after,src)
  for i,c,(x,y,w,h) in candidates:
   roi=np.s_[y:y+h,x:x+w];change=(trial[roi]!=after[roi]).any(2)
   if not change.any():continue
   d=delta[roi][change]
   if d.mean()>1.25 or d.max()>25 or diff(trial[roi],after[roi]).max()>34:continue
   good.append((i,c,(x,y,w,h)))
  if good:
   trial=render(add(out,good),src)
   if not (trial[guard]!=old[guard]).any():out=add(out,good);after=trial
   else:good=[]
 else:good=[]
 from flat15.light import light
 out,after,shadows=light(src,after,out,guard,labels)
 from flat15.surface import apply
 out,after,surfaces=apply(src,after,out,guard,labels)
 links=[]
 for z in g['woven']:
  route=bridge(src,z)
  if route:
   j=len(links);links.append(route)
   defs=f'<defs><path id="under15_{j}" d="{route["path"]}" stroke="{route["color"]}" stroke-width="{route["width"]}" fill="none"/></defs>'
   out=out.replace('</svg>',defs+'</svg>')
   draw+=f'<path d="{route["path"]}" stroke="#007967" stroke-width="2" stroke-dasharray="3 2" fill="none"/><path d="{route["front"]}" stroke="#ff7414" stroke-width="3" fill="none"/>'
 for t in nodes:
  color='#158578' if not t['overlap'] else '#673bce'
  draw+=f'<path d="{t["visible"]}" fill="{color}" fill-opacity=".14" stroke="{color}" stroke-width="1"/>'
  if t['estimated_hidden']>.2:draw+=f'<path d="{t["extent"]}" fill="none" stroke="#d8830c" stroke-dasharray="3 3"/>'
 final=render(out,src);assert not (final[guard]!=old[guard]).any()
 meta=dict(surfaces=surfaces,shadows=shadows,instances=nodes,bridges=links,planes=paint,shapes=[x[2] for x in good],protected=int(guard.sum()),changed=int((old!=final).any(2).sum()),before=float(diff(old,src).mean()),after=float(diff(final,src).mean()))
 (dst/'scene.json').write_text(json.dumps(meta,indent=1));(dst/'v15.svg').write_text(out);(dst/'overlay.svg').write_text(out.replace('</svg>',draw+'</svg>'))
 print(dst.name,len(surfaces),len(shadows),len(nodes),len(links),len(paint),len(good),meta['changed'],round(meta['after']-meta['before'],4),flush=True)
