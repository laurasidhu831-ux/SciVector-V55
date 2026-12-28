from flat15.net import *
from flat10.network import sample,polygon,xy
from clean import render,col,diff
from scipy.optimize import least_squares
import re
model=Separate();model.load_state_dict(torch.load(D/'separate.pt',weights_only=True,map_location='cpu'));model.eval()
def regions(a):
 H,W=a.shape[:2];proposals=[]
 gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
 for edge in [cv2.Canny(gray,23,54),cv2.Canny(a,38,88)]:
  for q in cv2.findContours(cv2.morphologyEx(edge,cv2.MORPH_CLOSE,np.ones((3,3),'uint8')),cv2.RETR_LIST,1)[0]:
   x,y,w,h=map(int,cv2.boundingRect(q));area=cv2.contourArea(q)
   if min(w,h)<12 or max(w,h)>280 or max(w,h)>3.7*min(w,h) or min(x,y,W-x-w,H-y-h)<3 or area<.38*w*h:continue
   if len(q)**2>52*area:continue
   proposals.append((area,x,y,w,h,q))
 # Split partly touching disks using independent arc hypotheses.
 for r,R in [(7,19),(19,46)]:
  cs=cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),1),cv2.HOUGH_GRADIENT,1.2,r*1.55,param1=90,param2=23 if r==7 else 34,minRadius=r,maxRadius=R)
  if cs is None:continue
  for X,Y,t in np.rint(cs.reshape(-1,3)[:180]).astype(int):
   if min(X,Y,W-X,H-Y)<t+3:continue
   proposals.append((float(t*t*2.6),int(X-t),int(Y-t),int(t*2),int(t*2),None))
 result=[];xs=[]
 for _,x,y,w,h,q in sorted(proposals,key=lambda t:-t[0]):
  if any(abs(x-X)+abs(y-Y)+abs(w-U)+abs(h-V)<.14*(w+h)+2 for X,Y,U,V,_ in result):continue
  result.append((x,y,w,h,q));crop=cv2.getRectSubPix(a,(round(w*4/3),round(h*4/3)),(x+w/2-.5,y+h/2-.5));im=np.zeros((40,40,4),'f')
  im[:,:,:3]=cv2.resize(crop,(40,40),interpolation=cv2.INTER_AREA)/255.;im[5:35,5:35,3]=1;xs.append(im)
  if len(xs)>=410:break
 if not xs:return
 with torch.no_grad():
  X=torch.from_numpy(np.stack(xs)).permute(0,3,1,2)
  for start in range(0,len(xs),48):
   ix=X[start:start+48];p=model(ix).sigmoid();q2=model(ix.flip(3)).sigmoid().flip(3)
   for rec,m,delta in zip(result[start:],((p+q2)*.5).numpy(),abs(p-q2).mean((1,2,3)).numpy()):
    x,y,w,h,q=rec;vis,whole=m[:,5:35,5:35];fg=vis>.58;full=whole>.52
    if delta>.085 or fg.mean()<.28 or full.mean()<.52 or (fg&full).sum()<fg.sum()*.83:continue
    mask=cv2.resize(fg.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)
    yield rec,mask,round(float(1-delta),4),round(float((full&~fg).mean()),4),full
def ellipse(src,base,rec,mask):
 x,y,w,h,q=rec
 if min(w,h)<12 or max(w,h)>min(w,h)*1.65 or max(w,h)>126:return
 a=src[y:y+h,x:x+w];p=np.array([x+w/2,y+h/2])
 if q is not None:
  if len(q)<10 or cv2.contourArea(q)<.58*w*h or cv2.contourArea(q)>.87*w*h:return
  (cx,cy),(u,v),angle=cv2.fitEllipse(q)
  if u<9 or v>u*1.65:return
  p=np.array([cx,cy])+.5;ang=np.deg2rad(angle)
 else:u,v,ang=w,h,0.
 R=np.array([[np.cos(ang),np.sin(ang)],[-np.sin(ang),np.cos(ang)]])
 T=np.linspace(0,2*np.pi,88,endpoint=False);d=np.c_[np.cos(T),np.sin(T)]
 rays=d@[ [u*.5,0],[0,v*.5] ]@R;direc=rays/np.linalg.norm(rays,axis=1,keepdims=True)
 grid=p+rays[:,None]+direc[:,None]*np.arange(-3.5,3.51,.5)[:,None]
 rgb=sample(src,grid.reshape(-1,2)).astype(float).reshape(len(T),-1,3)
 grad=np.linalg.norm(rgb[:,2:]-rgb[:,:-2],axis=2);off=np.argmax(grad,axis=1)*.5-3
 ok=(grad.max(1)>15)&(abs(off)<2.6)
 if ok.mean()<.76:return
 fit=least_squares(lambda b:((d[ok]@b[:2])+(d[ok]**2@b[2:])-off[ok]),np.zeros(4),loss='soft_l1',f_scale=.45).x
 if abs(fit).max()>2.1:return
 p+=fit[:2]@R;u,v=np.array([u,v])+fit[2:]*2
 if np.mean(abs(off-d@fit[:2]-d**2@fit[2:])<1.35)<.76:return
 y0,x0=np.indices((h,w));U=(np.stack([x0+x+.5,y0+y+.5],2)-p)@R.T/[u/2,v/2]
 dist=np.linalg.norm(U,axis=2);inner=dist<.84
 if mask[inner].mean()<.81 or inner.sum()<42:return
 data=a[inner].astype(float);X=U[inner];V=np.c_[np.ones(len(X)),X,(X*X).sum(1)]
 beta=np.linalg.lstsq(V,data,rcond=None)[0];pred=V@beta
 if np.percentile(abs(data-pred).mean(1),94)>10 or np.max(np.ptp(data,axis=0))>95:return
 if np.std(data,axis=0).mean()<1.1 and np.std(base[y:y+h,x:x+w][inner],axis=0).mean()<2:return
 if np.linalg.norm(np.median(data,0)-np.median(rgb[:,0],0))>45:return
 # Preserve a measured outline or limit the operation to the interior.
 inside=rgb[:,2];outline=np.median(rgb[:,5:9],axis=0)
 shift=np.linalg.norm(inside-np.median(data,0),axis=1)
 band=1.8 if np.percentile(shift,75)>22 else 1.2
 if (dist<.8).sum()<36:return
 # Hand-cut highlight, midtone and shadow using the fitted light direction.
 Y=pred.mean(1);A=np.ptp(Y);core=np.median(data,0);planes=[]
 if A>9:
  full=np.c_[np.ones(w*h),U.reshape(-1,2),dist.ravel()**2]@beta
  field=full.mean(1).reshape(h,w)
  cuts=np.percentile(Y,[24,72] if A<36 else [16,45,77])
  for idx in range(len(cuts)+1):
   chosen=np.searchsorted(cuts,Y)==idx
   if not chosen.any():continue
   tone=np.median(data[chosen],0)
   if idx==0:core=tone;continue
   region=((field>=cuts[idx-1])&(dist<1.06)).astype('uint8')
   for c in cv2.findContours(region,cv2.RETR_EXTERNAL,1)[0]:
    if cv2.contourArea(c)<10:continue
    pts=cv2.approxPolyDP(c,.78,True).reshape(-1,2)+[x+.5,y+.5]
    if len(pts)<3:continue
    mids=(pts+np.roll(pts,1,axis=0))/2
    path='M'+xy(mids[0])+''.join('Q'+xy(pt)+' '+xy(m) for pt,m in zip(pts,np.roll(mids,-1,axis=0)))+'Z'
    planes.append(f'<path d="{path}" fill="{col(tone)}"/>')
 if not planes and np.mean(abs(data-core))>4:return
 outer=f'<ellipse cx="{p[0]:.3f}" cy="{p[1]:.3f}" rx="{u*.5-band:.3f}" ry="{v*.5-band:.3f}" transform="rotate({np.rad2deg(ang):.2f} {xy(p)})"/>'
 return outer,core,planes
