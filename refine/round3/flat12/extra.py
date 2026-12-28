from flat12.graph import *
def curves(src,prev,boxes,depth):
 from flat11.trace import heads,follow
 stats=prev.parent/'stats.json'
 if not stats.exists():return []
 items=[x for x in json.load(open(stats))['objects'] if x['accepted']]
 if not items:return []
 out=[]
 for p in heads(src):
  item=next((x for x in items if np.linalg.norm(p[0]-x['tip'])<1),None)
  if not item:continue
  r=follow(src,p)
  if not r:continue
  pts=r['pts'];a=pts[-1];b=r['tip'];L=np.clip(np.linalg.norm(a-b),50,155)
  i,s=match(boxes,a,norm(a-pts[-3]),L);j,t=match(boxes,b,-r['direction'],L)
  orders=[]
  if item['holes']:
   core=np.median(r['colors'],0)
   for hole in re.findall('clip-rule="evenodd" d="[^"]*?Z(M[^"]+)Z"',prev.read_text()):
    for path in hole.split('Z'):
     poly=np.array(re.findall(r'-?[0-9.]+',path),float).reshape(-1,2)
     center=poly.mean(0);k=np.linalg.norm(pts-center,axis=1).argmin()
     if k<2 or k>=len(pts)-2 or np.linalg.norm(pts[k]-center)>30:continue
     u=norm(pts[k+2]-pts[k-2]);radius=abs((poly-center)@norm(poly[1]-poly[2])).max()/max(.35,abs(u@norm(poly[1]-poly[2])))
     rgb=sample(src,center+np.linspace(-2.1,2.1,13)[:,None]*radius*u)
     orders.append([depth(rgb,core,np.median(rgb[5:8],0)),center.round(1).tolist()])
  out.append(dict(kind=item['kind'],start=a.round(2).tolist(),tip=b.round(2).tolist(),source=i,target=j,scores=[s,t],cross=orders))
 return out
def gaps(src,old,e,cross):
 a,b,w,h,L,c=e;u=norm(b-a);v=perp(u);out=''
 for order,center in cross:
  if order!=0:continue
  center=np.array(center)
  for sign in [-1,1]:
   y=np.arange(int(w*.5)+2,int(h*.5)+16)
   x=np.arange(-3,3.1,.25)
   grid=center+sign*y[:,None,None]*v+x[None,:,None]*u
   if (grid.min((0,1))<1).any() or (grid.max((0,1))>np.array(src.shape[1::-1])-1).any():continue
   def profile(im):return sample(im,grid.reshape(-1,2)).astype(float).reshape(*grid.shape[:2],3)
   ref=profile(src);before=profile(old)
   paper=np.percentile(ref,90,axis=1)
   d=(paper[:,None,:]-ref).max(2);pos=d.argmax(1);peak=d.max(1)
   good=(peak>23)&(abs(x[pos])<1.1)
   if good.sum()<len(y)*.7:continue
   missing=good&((paper[:,None,:]-before).max((1,2))<peak*.61)
   for part in np.split(y[missing],np.where(np.diff(y[missing])>1)[0]+1):
    if not len(part):continue
    pigment=np.median(ref[np.arange(len(y)),pos][good],0)
    off=np.average(x,weights=d.clip(0).sum(0));size=np.clip(np.median(d[good].clip(0).sum(1)*.25/peak[good]),.8,2)
    if good.mean()<.85 or np.max(np.std(paper,axis=0))>6:continue
    size=1.2
    bg=np.median(paper,0)
    pigment=bg-np.median((paper[:,None,:]-ref).sum(1)*.25,axis=0)/size
    line=[center+sign*z*v+off*u for z in [y[0]-.48,y[-1]+.5]]
    out+=f'<path d="M{xy(line[0])} L{xy(line[1])}" fill="none" stroke="{col(bg)}" stroke-width="3.6"/>'
    out+=f'<path d="M{xy(line[0])} L{xy(line[1])}" fill="none" stroke="{col(pigment)}" stroke-width="{size:.2f}"/>'
 return out
