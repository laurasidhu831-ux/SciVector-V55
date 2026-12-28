from flat13.scene import *
from flat12.engine import depth
def single(src):
 # Test uninterrupted colour on the four banks of each finite segment intersection.
 H,W=src.shape[:2];gray=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY)
 raw=cv2.HoughLinesP(cv2.Canny(gray,45,115),1,np.pi/180,25,minLineLength=23,maxLineGap=22)
 if raw is None:return []
 lines=raw.reshape(-1,2,2).astype(float);lens=np.linalg.norm(lines[:,0]-lines[:,1],axis=1)
 lines=lines[np.argsort(-lens)[:220]];vec=lines[:,1]-lines[:,0];lens=np.linalg.norm(vec,axis=1);u=vec/lens[:,None];out=[]
 for i,(a,b) in enumerate(lines):
  v=perp(u[i]);t=u@v;delta=lines[:,0]-a
  s=-(delta@v)/np.where(abs(t)<.6,1,t);r=(delta+s[:,None]*u)@u[i]
  for j in np.where((np.arange(len(t))>i)&(abs(t)>.66)&(r>9)&(r<lens[i]-9)&(s>9)&(s<lens-9))[0]:
   p=a+r[j]*u[i]
   if min(*p,W-p[0],H-p[1])<22 or any(np.linalg.norm(p-z['at'])<10 for z in out):continue
   axes=[u[i],u[j]];ink=[];centers=[];widths=[]
   for axis in axes:
    across=perp(axis);d=np.arange(-13,14);grid=p+axis*np.array([-18,-15,-12,12,15,18])[:,None,None]+across*d[:,None]
    rgb=sample(src,grid.reshape(-1,2)).reshape(6,-1,3).astype(float)
    bg=(rgb[:,0]+rgb[:,-1])*.5
    energy=np.linalg.norm(rgb-bg[:,None],axis=2)
    valid=(energy.min(0)>43)&(np.std(rgb,axis=0).mean(1)<15)
    ids=np.where(valid)[0]
    if not 1<=len(ids)<=11 or np.ptp(ids)>=len(ids) or np.max(abs(rgb[:,0]-rgb[:,-1]))>40:break
    ink.append(np.median(rgb[:,ids],(0,1)));centers.append(d[ids].mean());widths.append(len(ids))
   if len(ink)<2 or np.linalg.norm(ink[0]-ink[1])<68:continue
   point=p+np.linalg.solve(np.stack([perp(x) for x in axes]),centers)
   orders=[]
   for k,axis in enumerate(axes):
    rgb=sample(src,point+axis*np.arange(-6,7)[:,None]*max(.65,widths[1-k]/(4*abs(t[j]))))
    orders.append(depth(rgb,ink[k],ink[1-k]))
   if sorted(orders)!=[0,1]:continue
   order=orders.index(0)
   out.append(dict(at=point.round(2).tolist(),axes=np.array(axes).round(4).tolist(),width=widths,colors=np.array(ink).round().tolist(),top=order))
 return out
def crossing_paths(l):
 p=np.array(l['at']);res=''
 for k in (1-l['top'],l['top']):
  v=np.array(l['axes'][k]);w=l['width'][k];c=col(l['colors'][k]);r=v*9
  res+=f'<path d="M{xy(p-r)}L{xy(p+r)}" fill="none" stroke="{c}" stroke-width="{w}"/>'
 return res
def underpasses(src,old,g):
 from flat11.trace import heads,follow
 from flat11.engine import candidate
 out=[]
 for h in list(heads(src))[:55]:
  if h[-1]<.96 or h[3]<12 or any(np.linalg.norm(h[0]-z['tip'])<5 for z in g['curves']):continue
  r=follow(src,h)
  if not r or len(r['pts'])<15 or r['route']<.8 or r['power'][-1]<.62 or len(r['gaps'])>4:continue
  key='oc13_'+str(len(out));proposal=candidate(src,old,r,key)
  if not proposal or proposal[1]!='underpass':continue
  chunk=proposal[0];pts=r['pts'];core=np.median(r['colors'],0)
  for path in re.findall(r'ZM([^Z]+)(?=Z)',chunk):
   box=np.array(re.findall(r'-?[0-9.]+',path),float).reshape(-1,2)
   if len(box)!=4:continue
   p=box.mean(0);i=np.linalg.norm(pts-p,axis=1).argmin()
   if i<2 or i>=len(pts)-2:continue
   axis=norm(pts[i+2]-pts[i-2]);front=norm(box[0]-box[1]);n=perp(front)
   radius=np.max(abs((box-p)@n))/max(.25,abs(n@axis))
   rgb=sample(src,p+np.linspace(-2.1,2.1,13)[:,None]*axis*radius);other=np.median(rgb[5:8],0)
   if np.linalg.norm(other-core)<65 or depth(rgb,core,other)!=1:continue
   out.append((dict(at=p.round(2).tolist(),axes=np.array([axis,front]).round(3).tolist(),top=1,kind='curve',chain=pts.round(1).tolist(),tip=r['tip'].tolist(),clip=box.round(2).tolist()),key,chunk))
   break
 return out
def layers(src):
 res=single(src)
 if min(src.shape[:2])>=200:
  for z in single(cv2.resize(src,None,fx=.62,fy=.62,interpolation=cv2.INTER_AREA)):
   p=np.array(z['at'])/.62
   if any(np.linalg.norm(p-t['at'])<13 for t in res):continue
   z['at']=p.round(2).tolist();z['width']=[round(w/.62,2) for w in z['width']];res.append(z)
 return res
