import numpy as np,cv2
def fit(src,base,maps):
 p,gap,edge=maps;H,W=p.shape
 gray=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY).astype('f')
 def density(b):return cv2.boxFilter(b.astype('f'),-1,(47,47))
 dense=(density(p>.12)>.075)&(density(gap>.42)>.19)&(density(edge>.60)>.18)&(density(np.ptp(src,axis=2)<18)>.47)
 g=cv2.GaussianBlur(gray,(0,0),1.35)
 score=g-cv2.GaussianBlur(g,(0,0),5)+cv2.GaussianBlur(p,(0,0),1.8)*14
 peaks=(score==cv2.dilate(score,np.ones((7,7),'uint8')))&(score>6)&dense
 Y,X=np.mgrid[-16:17,-16:17];points=[];occupied=np.zeros_like(g,'uint8')
 coords=np.argwhere(peaks)
 angles=np.arange(24)*np.pi/12
 for y,x in coords[np.argsort(-score[peaks])]:
  if min(x,y,W-x,H-y)<18 or occupied[y,x]:continue
  sl=np.s_[y-16:y+17,x-16:x+17];a=src[sl].astype('f');b=base[sl].astype('f');local=gray[sl]
  if local[16,16]>244 and np.mean(local>241)>.24:continue
  best=0
  for u,v in [(0,0),(1,2),(2,3),(1,4)]:
   d=np.hypot(X-u,Y-v)
   for r in [4,5,6,7.5,9,11,12]:
    core=d<.48*r;rim=(d>.86*r)&(d<1.08*r)
    mid=local[core].mean();contrast=mid-local[rim].mean()
    if contrast<7 or np.mean(local[rim]<mid-3)<.60 or local[core].std()>contrast*1.05:continue
    ring=local[np.rint(16+v+r*np.sin(angles)).astype(int),np.rint(16+u+r*np.cos(angles)).astype(int)]
    if min((np.roll(ring,q).reshape(4,6).mean(1)<mid-2).sum() for q in [0,3])<3:continue
    # SVG radial gradients with an off-axis focal point. Estimate the exact ray intersection.
    dx=(X-u)/(r*1.09);dy=(Y-v)/(r*1.09);fx=-.26;fy=-.34
    if u==0:fx=fy=0.
    xx=dx-fx;yy=dy-fy;dot=fx*xx+fy*yy;aa=1-fx*fx-fy*fy
    t=(dot+np.sqrt(dot*dot+aa*(xx*xx+yy*yy)))/aa
    stops=[.05,.39,.69,.90,1.];op=[.97,.97,.95,.88,0]
    col=np.array([np.median(a[q],0) for q in (t<.23,(t>=.23)&(t<.54),(t>=.54)&(t<.795),(t>=.795)&(t<.98))])
    if not np.isfinite(col).all():continue
    col[3]=np.maximum(col[3],col[2]-65)
    cols=np.stack([np.interp(t,stops[:4],z) for z in col.T],2)
    opacity=np.interp(t,stops,op)[...,None];pred=b*(1-opacity)+cols*opacity
    gain=(abs(a-b)-abs(a-pred)).mean(2).sum()
    if gain>r*r*2.0 and gain>best:
     best=gain;item=(x+u+.5,y+v+.5,r*1.09,r*1.09,0,[*col,col[-1]],op,stops,fx,fy)
  if best:
   cv2.circle(occupied,(x,y),int(item[2]*.95),1,-1)
   points.append((best,'center',item))
 return points
