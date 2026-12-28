from flat15.instances import *
from flat15.light import contour
from scipy.spatial import cKDTree
def bands(a,m,xy0,sigma,n,cut=.018):
 # Smooth only over the same surface, then vectorize nested tonal levels.
 g=a.mean(2).astype('f');valid=m.astype('f')
 blur=lambda t:cv2.GaussianBlur(t,(0,0),sigma)
 field=blur(g*valid)/np.maximum(.001,blur(valid));vals=field[m];lo,hi=np.percentile(vals,[2,98])
 if hi-lo<15:return
 levels=np.linspace(lo,hi,n+1)[1:-1]
 palette=[]
 idx=np.searchsorted(levels,vals)
 for j in range(n):
  if (idx==j).sum()<.012*len(vals):return
  palette.append(col(np.median(a[m][idx==j],0)))
 layers=''
 for t,c in zip(levels,palette[1:]):
  mask=((field>=t)&(blur(valid)>.12)).astype('uint8')
  parts=[]
  for q in cv2.findContours(mask,cv2.RETR_EXTERNAL,2)[0]:
   if cv2.contourArea(q)<cut*len(vals):continue
   pts=cv2.approxPolyDP(q,max(.66,.004*cv2.arcLength(q,True)),True).reshape(-1,2)+xy0+.5
   if len(pts)<4:continue
   mid=(pts+np.roll(pts,-1,0))*.5
   path="M"+xy(mid[-1])+"".join("Q"+xy(a0)+" "+xy(b0) for a0,b0 in zip(pts,mid))+"Z"
   if path:parts.append(path)
  if parts:layers+=f'<path fill="{c}" d="{" ".join(parts)}"/>'
 if layers:return palette[0],layers
def islands(src,old,guard,labels):
 hsv=cv2.cvtColor(src,cv2.COLOR_RGB2HSV);H,W=hsv.shape[:2]
 # Consider fully bounded silhouettes on a light background.
 cc=cv2.morphologyEx((src.min(2)<221).astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
 for q in cv2.findContours(cc,cv2.RETR_EXTERNAL,2)[0]:
  x,y,w,h=map(int,cv2.boundingRect(q));area=cv2.contourArea(q)
  if min(w,h)<45 or max(w,h)>580 or min(x,y,W-x-w,H-y-h)<4 or area<.39*w*h or cv2.arcLength(q,True)**2>39*area:continue
  x-=3;y-=3;w+=6;h+=6;region=np.s_[y:y+h,x:x+w]
  m=cv2.drawContours(np.zeros((h,w),'uint8'),[(q-[x,y]).astype('int32')],-1,1,-1)
  inner=cv2.erode(m,np.ones((5,5),'uint8')).astype(bool);a=src[region]
  if guard[region][inner].any() or (labels[region][inner]>0).mean()<.42:continue
  if np.median(hsv[region][inner,1])<42 or (cv2.Canny(a,25,55)[inner]>0).mean()>.024:continue
  pixels=a[inner].astype(float);ch=pixels-pixels.mean(1,keepdims=True)
  if np.std(ch,0).mean()>24 or np.percentile(pixels.mean(1),99)-np.percentile(pixels.mean(1),1)<26:continue
  levels=bands(a,inner,[x,y],max(2.6,.024*min(w,h)),4)
  if not levels:continue
  # Preserve silhouette and dark internal seams instead of tracing over them.
  dark=(a.mean(2)-cv2.GaussianBlur(a.mean(2),(0,0),3.1))<-5
  seams=np.zeros_like(m);dark&=cv2.erode(m,np.ones((11,11),"uint8")).astype(bool)
  for k in cv2.findContours(dark.astype('uint8'),cv2.RETR_EXTERNAL,2)[0]:
   if max(cv2.boundingRect(k)[2:])>.18*min(w,h):cv2.drawContours(seams,[k],-1,1,-1)
  visible=inner&~(seams>0)
  paths=[]
  for q2 in cv2.findContours(visible.astype('uint8'),cv2.RETR_LIST,1)[0]:
   if cv2.contourArea(q2)<45:continue
   pts=cv2.approxPolyDP(q2,1.15,True).reshape(-1,2)+[x+.5,y+.5]
   if len(pts)<4:continue
   mid=(pts+np.roll(pts,-1,0))/2
   paths.append(polygon(cv2.approxPolyDP(q2,.52,True).reshape(-1,2)+[x+.5,y+.5]))
  if paths:yield (x,y,w,h),f'<path clip-rule="evenodd" d="{" ".join(paths)}"/>',levels,'surface'
def beads(src,old,guard,labels):
 gray=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY);H,W=gray.shape;todo=[];direct=np.linspace(0,2*np.pi,80,endpoint=False);rays=np.c_[np.cos(direct),np.sin(direct)]
 for low,high,p in [(11,25,21),(25,48,30)]:
  circles=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1.2,low*1.35,param1=45,param2=p,minRadius=low,maxRadius=high)
  if circles is None:continue
  for x,y,r in circles.reshape(-1,3)[:280]:
   if min(x,y,W-x,H-y)<r+5:continue
   c=np.array([x,y],float)
   axis=np.arange(-4,4.1,.5);grid=c+rays[:,None]*(r+axis[:,None])
   rgb=sample(src,grid.reshape(-1,2)).reshape(len(rays),-1,3).astype(float);grad=np.linalg.norm(rgb[:,2:]-rgb[:,:-2],axis=2)
   peak=grad.argmax(1);off=axis[1:-1][peak];ok=grad.max(1)>16
   if ok.mean()<.44:continue
   A=np.c_[rays,np.ones(len(rays))]
   fit=least_squares(lambda t:A[ok]@t-off[ok],np.zeros(3),loss='soft_l1',f_scale=.65).x
   evidence=(abs(A@fit-off)<1.4)&ok
   if evidence.mean()<.42 or abs(fit).max()>3.4:continue
   c+=fit[:2];r=float(r+fit[2])
   if any(np.linalg.norm(c-e[0])<r*.78 for e in todo):continue
   X,Y=np.floor(c-r-2).astype(int);w=int(np.ceil(2*r+5));region=np.s_[Y:Y+w,X:X+w]
   if min(X,Y,W-X-w,H-Y-w)<1 or guard[region].any():continue
   a=src[region];v,u=np.indices((w,w));U=(u+X+.5-c[0])/r;V=(v+Y+.5-c[1])/r;R=U*U+V*V;inside=R<.67
   t=a[inside].astype(float);Q=np.c_[np.ones(len(t)),U[inside],V[inside],R[inside],U[inside]*V[inside]]
   err=np.abs(Q@np.linalg.lstsq(Q,t,rcond=None)[0]-t).mean(1)
   if np.percentile(err,92)>26 or np.mean(err)>11 or np.std(t.mean(1))<6:continue
   spec=bands(a,R<.90,[X,Y],max(1.2,r*.063),5,.012)
   if not spec:continue
   clip=f'<circle cx="{c[0]:.2f}" cy="{c[1]:.2f}" r="{r-2.9:.2f}"/>'
   todo.append((c,r,evidence.mean(),(int(X),int(Y),w,w),clip,spec))
 for c,r,score,box,clip,spec in sorted(todo,key=lambda t:t[2]):
  near=[t for t in todo if .6*(r+t[1])<np.linalg.norm(c-t[0])<1.35*(r+t[1]) and .63<r/t[1]<1.6]
  if near:yield box,clip,spec,'cluster'
def apply(src,base,s,guard,labels):
 items=[]
 for gen in [islands,beads]:
  for box,clip,(color,planes),tag in gen(src,base,guard,labels):
   k='surface15_'+str(len(items));x,y,w,h=box
   chunk=f'<defs><clipPath id="{k}">{clip}</clipPath></defs><g clip-path="url(#{k})"><rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>{planes}</g>'
   items.append((box,chunk,tag))
 def build(arr):return s.replace('</svg>',''.join(z[1] for z in arr)+'</svg>')
 if not items:return s,base,[]
 test=render(build(items),src);delta=diff(test,src)-diff(base,src);keep=[]
 for box,c,t in items:
  x,y,w,h=box;roi=np.s_[y:y+h,x:x+w];mask=(test[roi]!=base[roi]).any(2);q=delta[roi][mask]
  if not len(q) or guard[roi][mask].any() or q.mean()>(.85 if t=="cluster" else .32) or np.percentile(q,99)>23 or q.max()>58:continue
  keep.append((box,c,t))
 if not keep:return s,base,[]
 out=build(keep);after=render(out,src)
 if (after[guard]!=base[guard]).any():return s,base,[]
 return out,after,[[t,*b] for b,c,t in keep]
