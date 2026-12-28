from flat14.scene import *
from flat13.layers import depth
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
def weave(src):
 hsv=cv2.cvtColor(src,cv2.COLOR_RGB2HSV);h,s,v=cv2.split(hsv);H,W=h.shape;found=[]
 for hue in range(0,180,15):
  mask=(((h.astype('int16')-hue+13)%180<26)&(s>74)&(v>65)).astype('uint8')
  _,labs,stats,_=cv2.connectedComponentsWithStats(mask)
  parts=[]
  for i in np.flatnonzero((stats[:,4]>85)&(stats[:,4]<45000)&(stats[:,2:4].max(1)>40)):
   if i==0:continue
   x,y,w,b,area=map(int,stats[i]);m=(labs[y:y+b,x:x+w]==i)
   if area>17*max(w,b):continue
   sk=skeletonize(m).astype('uint8');pts=np.argwhere(sk)[:,::-1]
   if len(pts)<30:continue
   ends=np.argwhere((sk>0)&(cv2.filter2D(sk,-1,np.ones((3,3),'uint8'))==2))[:,::-1]
   for p in ends[:8]:
    r=np.linalg.norm(pts-p,axis=1);near=pts[(r>6)&(r<17)]
    if len(near)<5:continue
    u=norm(p-near.mean(0))
    if np.linalg.norm(u)<.9:continue
    parts.append((i,p+[x+.5,y+.5],u))
  if not parts:continue
  for i,j in cKDTree([q[1] for q in parts]).query_pairs(36):
   a,p,u=parts[i];b,q,d=parts[j];L=np.linalg.norm(p-q);t=norm(q-p)
   if a==b or L<5 or u@t<.51 or d@t>-.51 or u@d>-.82:continue
   c=(p+q)/2;t=norm(u-d)
   if min(*c,W-c[0],H-c[1])<30 or any(np.linalg.norm(c-r['at'])<15 for r in found):continue
   rgb=sample(src,c+np.linspace(-1.3,1.3,41)[:,None]*L*t).astype(float)
   core=np.median(rgb[np.r_[4:11,30:37]],0);top=np.median(rgb[19:22],0)
   if np.linalg.norm(core-top)<70 or np.linalg.norm(np.median(rgb[4:11],0)-np.median(rgb[30:37],0))>40:continue
   if depth(rgb[2:39:3],core,top)!=1:continue
   # Require a continuous foreground strip on both sides of the gap.
   angles=np.linspace(0,np.pi,90,endpoint=False);dirs=np.stack([np.cos(angles),np.sin(angles)],1)
   dist=np.r_[-14:-4,5:15];bank=sample(src,(c+dirs[:,None,:]*dist[:,None]).reshape(-1,2)).reshape(len(dirs),-1,3)
   dev=np.linalg.norm(bank-top,axis=2).mean(1);dev[abs(dirs@t)>.87]=500
   if dev.min()>36:continue
   axis=dirs[dev.argmin()];n=perp(axis)
   across=np.arange(-13,13.1,.5);steps=np.arange(-16,17)
   grid=c+axis*steps[:,None,None]+n*across[:,None]
   profile=sample(src,grid.reshape(-1,2)).reshape(len(steps),-1,3).astype(float)
   inside=np.linalg.norm(profile-top,axis=2)<38
   width=inside.sum(1)*.5
   if np.median(width)<2 or np.median(width)>13 or np.std(width)>1.45:continue
   offset=(inside@across)/np.maximum(inside.sum(1),1)
   fit=np.polyfit(steps,offset,2);off=np.polyval(fit,steps)
   if np.std(off-offset)>.73:continue
   pts=c+steps[:,None]*axis+off[:,None]*n
   found.append(dict(at=c.round(2).tolist(),under=[p.tolist(),q.tolist()],above=pts[::4].round(2).tolist(),color=col(top),width=float(np.median(width)),axis=t.tolist()))
 return found
