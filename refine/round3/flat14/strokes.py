from flat14.scene import *
def strokes(src,old):
 # Follow a constant pigment ridge across background changes, never across a missing run.
 H,W=src.shape[:2];seen=[];candidates=[]
 lsd=cv2.createLineSegmentDetector()
 for plane in [cv2.cvtColor(src,cv2.COLOR_RGB2GRAY),src.min(2)]:
  lines=lsd.detect(plane)[0]
  if lines is None:continue
  lines=lines.reshape(-1,2,2);length=np.linalg.norm(lines[:,0]-lines[:,1],axis=1)
  for j in np.argsort(-length)[:210]:
   if length[j]<37:break
   a,b=lines[j].astype(float);u=norm(b-a);v=perp(u);L=length[j]
   if min(*a,*b,W-a[0],W-b[0],H-a[1],H-b[1])<8:continue
   if any(abs(u@d)>.999 and abs((p-(a+b)/2)@v)<3 and abs((p-(a+b)/2)@u)<.38*(L+size) for p,d,size in seen):continue
   t=np.arange(2,L-2,1.);x=np.arange(-6,6.1,.5)
   grid=a+t[:,None,None]*u+x[:,None]*v
   rgb=sample(src,grid.reshape(-1,2)).astype(float).reshape(len(t),len(x),3)
   base=(rgb[:,0]+rgb[:,-1])*.5
   energy=np.linalg.norm(rgb-base[:,None],axis=2)
   center=np.median(energy,0).argmax()
   if not 5<=center<=19 or np.percentile(energy[:,center],12)<60:continue
   if np.percentile(np.linalg.norm(rgb[:,0]-rgb[:,-1],axis=1),75)>46:continue
   pigment=np.median(rgb[:,center],0)
   if np.percentile(np.linalg.norm(rgb[:,center]-pigment,axis=1),90)>47:continue
   vec=pigment-base
   proj=np.clip(((rgb-base[:,None])*vec[:,None]).sum(2)/np.maximum(1,(vec*vec).sum(1)[:,None]),0,1)
   proj[:,abs(x-x[center])>3]=0
   width=np.median(proj.sum(1))*.5
   if not 1.05<width<4.9 or np.std(proj.sum(1)*.5)>width*.23:continue
   offset=proj@x/np.maximum(proj.sum(1),.01)
   slope,intercept=np.polyfit(t,offset,1)
   if abs(slope)>.026 or np.percentile(abs(offset-slope*t-intercept),95)>.39:continue
   p=a+intercept*v;d=norm(u+slope*v)
   # Extend a proposed line only through continuously supported image pixels.
   points=np.arange(-min(700,int(L*4)),L+min(700,int(L*4)))
   coords=p+points[:,None]*d;pixels=sample(src,coords).astype(float)
   valid=(np.linalg.norm(pixels-pigment,axis=1)<48)&(coords.min(1)>3)&(coords[:,0]<W-3)&(coords[:,1]<H-3)
   split=np.where(~valid)[0];mid=np.argmin(abs(points-L*.5))
   lo=max([i+1 for i in split if i<mid],default=0);hi=min([i for i in split if i>=mid],default=len(points))
   if hi-lo<L*.86:continue
   coords=coords[lo:hi];p=coords[1];q=coords[-2]
   banks=sample(src,np.vstack([coords+6*v,coords-6*v])).astype(float).reshape(2,len(coords),3)
   # A filled object of similar hue beyond the end must not become part of the line.
   thin=(np.linalg.norm(banks-pigment,axis=2)>43).all(0)
   if thin.mean()<.94:continue
   err=np.linalg.norm(sample(old,coords).astype(float)-pixels[lo:hi],axis=1)
   if np.percentile(err,90)<14:continue
   breaks=np.linalg.norm(banks[:,4:]-banks[:,:-4],axis=2).min(0)>42
   runs=np.where(np.diff(np.r_[0,breaks.astype(int)])==1)[0]+2
   seen.append(((p+q)/2,d,len(coords)))
   rec=dict(start=p.round(2).tolist(),end=q.round(2).tolist(),banks=coords[runs].round(2).tolist(),width=round(width,2))
   # Estimate core ink from the most saturated samples instead of antialiased edges.
   tone=np.median(pixels[lo:hi],0)
   sw=width*.87
   chunk=f'<path d="M{xy(p)} L{xy(q)}" fill="none" stroke="{col(tone)}" stroke-width="{sw:.2f}"/>'
   candidates.append((float(err.mean()*len(coords)),rec,chunk))
 return sorted(candidates,key=lambda a:-a[0])[:28]
