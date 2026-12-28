from pathlib import Path
import sys,re,json,torch,numpy as np,cv2
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from flat12.net import Relation
from flat10.network import sample,xy,polygon
from clean import render,col,diff
torch.set_num_threads(2)
net=Relation();net.load_state_dict(torch.load(D/'relations.pt',map_location='cpu',weights_only=True));net.eval()
def norm(u):return u/max(np.linalg.norm(u),1e-6)
def perp(u):return u[::-1]*[-1,1]
def detect(src):
 h,s,v=cv2.split(cv2.cvtColor(src,cv2.COLOR_RGB2HSV));g=src.min(2);H,W=g.shape
 masks=[v<128,(s>119)&(v>72)&(g<120),(g<114)]
 seen=[]
 for mask in masks:
  n,lab,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
  for i in np.flatnonzero((stats[:,4]>=32)&(stats[:,4]<9000)&(stats[:,2:4].max(1)>=17)&(stats[:,2:4].max(1)<450)):
   x,y,w,h,m=stats[i]
   if not i or min(x,y,W-x-w,H-y-h)<1:continue
   Y,X=np.where(lab[y:y+h,x:x+w]==i);P=np.c_[x+X,y+Y]+.5
   eig,R=np.linalg.eigh(np.cov(P.T));u=R[:,1]
   if eig[1]<eig[0]*3.2:continue
   t=P@u;q=P@perp(u);L=np.ptp(t)+1;mid=(t.min()+t.max())*.5
   if np.ptp(q[t<mid])>np.ptp(q[t>=mid]):u=-u
   t=P@u;q=P@perp(u);a=t.min()-.5;b=t.max()+.5
   stem=t<a+.5*L;w0=stem.sum()/(L*.5)
   if w0<.8 or w0>20:continue
   if np.ptp(q[stem])>w0*1.45+.9:continue
   r=np.median(q[stem]);q-=r;span=np.ptp(q)+1
   if not 5.3<span<min(64,L*.64) or not 1.9<span/w0<10:continue
   l=t[q>span*.29];z=t[q<-span*.29]
   if not len(l) or not len(z) or abs(min(l)-min(z))>max(2,span*.14):continue
   neck=(min(l)+min(z))*.5-.55
   if not .48<(b-neck)/span<2.05 or neck<a+.48*L:continue
   if abs(q.max()+q.min())>max(1.5,.16*span) or abs(np.median(q[t>b-1.6]))>span*.21:continue
   start=a*u+r*perp(u);tip=b*u+r*perp(u)
   if any(np.linalg.norm(tip-pt)<4 for pt in seen):continue
   pigment=np.percentile(src[y+Y,x+X],25,0)
   if np.std(src[y+Y,x+X],0).mean()>59:continue
   seen.append(tip);yield start,tip,w0,span,b-neck,pigment
def forks(src):
 # Find two arrowheads with one shared shaft origin in a chromatic component.
 hsv=cv2.cvtColor(src,cv2.COLOR_RGB2HSV)
 seen=[]
 for lo in range(-10,170,20):
  m=((hsv[:,:,0].astype(int)-lo)%180<24)&(hsv[:,:,1]>138)&(hsv[:,:,2]>103)
  for q in cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,2)[0]:
   x,y,w,h=cv2.boundingRect(q)
   if min(w,h)<24 or max(w,h)>330 or not .035<cv2.contourArea(q)/(w*h)<.34:continue
   pts=cv2.approxPolyDP(q,1.35,True).reshape(-1,2)+.5
   if not 7<=len(pts)<=29:continue
   tips=[]
   for j,t in enumerate(pts):
    l=pts[j-1];r=pts[(j+1)%len(pts)]
    u=(l+r)/2-t;W=np.linalg.norm(l-r);L=np.linalg.norm(u)
    if not 5<W<29 or not .78<L/W<2.2 or abs(u@(l-r))>.39*W*L:continue
    tips.append((t,norm(u),W,L))
   if len(tips)==1:
    t,u,W,L=tips[0];root=pts[np.argmax((pts-t)@u-abs((pts-t)@perp(u)))]
    for other in pts:
     r=norm(root-other);dist=np.linalg.norm(other-root)
     if dist<3*L or abs(r@u)>.89:continue
     # Confirm both flanks of the smaller or partially occluded head.
     v=perp(r);grid=other+np.arange(.2,2.1,.1)[:,None,None]*L*r+np.linspace(-.85,.85,31)[None,:,None]*W*v
     rgb=sample(src,grid.reshape(-1,2)).reshape(len(grid),-1,3)
     sat=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
     rows=(((sat[:,:,0].astype(int)-lo)%180<24)&(sat[:,:,1]>116)).sum(1)
     if rows[3]<14 and rows[4:12].max()>15 and np.median(rows[-4:])<13:
      base=(rows[3:14].argmax()+5)*.1*L
      tips.append((other,r,W,base));break
   if len(tips)!=2:continue
   ends=[]
   for t,u,W,L in tips:
    dot=(pts-t)@u;dist=abs((pts-t)@perp(u))
    score=dot-1.3*dist;tail=pts[score.argmax()]
    if np.linalg.norm(tail-t)<2.6*L:break
    ends.append(tail)
   if len(ends)!=2 or np.linalg.norm(ends[0]-ends[1])>6:continue
   root=np.mean(ends,0);edges=[]
   if any(np.linalg.norm(root-a)<6 for a in seen):continue
   for t,u,W,L in tips:
    u=norm(t-root);n=perp(u);z=np.linspace(0.12,.92-L/np.linalg.norm(root-t),30)
    grid=root+(t-root)*z[:,None,None]+np.arange(-6,6.1,.5)[None,:,None]*n
    colors=sample(src,grid.reshape(-1,2)).reshape(len(z),-1,3)
    mm=cv2.cvtColor(colors,cv2.COLOR_RGB2HSV)
    steel=((mm[:,:,0].astype(int)-lo)%180<24)&(mm[:,:,1]>128)
    if steel.any(1).mean()<.92 or np.median(steel.sum(1))>13:break
    edges.append((root,t,np.median(steel.sum(1))*.5,W,L,np.median(colors[steel],0)))
   if len(edges)==2:
    seen.append(root);yield from edges

def objects(src,edges):
 g=src.min(2);H,W=g.shape
 # Separate long thin arrows from object contours before joining adjacent subparts.
 maps=[]
 for channel in (g,cv2.cvtColor(src,cv2.COLOR_RGB2GRAY)):
  m=cv2.Canny(channel,21,49)
  for a,b,w,h,L,c in edges:
   cv2.line(m,np.rint(a).astype(int),np.rint(b).astype(int),0,max(2,round(w+2)))
   cv2.fillPoly(m,[np.rint(head(a,b,w,h,L)).astype('int32')],0)
  maps.append(m)
 boundary=np.maximum(*maps)
 boxes=[]
 for radius in (1,5,12):
  m=cv2.morphologyEx(boundary,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(radius*2+1,)*2))
  for q in cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
   x,y,w,h=cv2.boundingRect(q)
   if min(w,h)<17 or (x==0 and y==0) or (h>=H*.98)  or w*h<620 or w*h>H*W*.60 or max(w,h)>min(w,h)*8 or cv2.contourArea(q)<w*h*.32:continue
   if any(abs(x-X)+abs(y-Y)+abs(w-U)+abs(h-V)<max(10,.1*(w+h)) for X,Y,U,V in boxes):continue
   boxes.append((x,y,w,h))
 return boxes
def head(a,b,w,h,L):
 u=norm(b-a);v=perp(u);p=b-L*u
 return np.array([a-v*w/2,p-v*w/2,p-v*h/2,b,p+v*h/2,p+v*w/2,a+v*w/2])
def match(boxes,p,u,L):
 rows=[];v=perp(u)
 for i,(x,y,w,h) in enumerate(boxes):
  center=np.array([x+w/2,y+h/2])-p
  # Exact ray entry for axis-aligned bounding boxes.
  den=np.where(abs(u)<1e-6,1e-6,u)
  A=(center-[w/2,h/2])/den;B=(center+[w/2,h/2])/den
  enter=min(max(np.minimum(A,B)),L*10);leave=min(np.maximum(A,B))
  if leave<0 or (enter< -min(.22*min(w,h),.13*L,11) and leave>.12*L):continue
  d=abs(center@v);W,H=abs(u)@[w,h],abs(v)@[w,h]
  t=center@u-W/2 if enter>leave else enter
  gap=max(0,d-H*.5)
  if t<-.2*L or t>2*L:continue
  if t>max(56,.68*L):continue
  if abs(t)<10 and gap<2 and max(w,h)<L and abs(center@v)<H*.32:t=max(t,0)
  rows.append((np.hypot(max(t,0),gap)+.02*abs(center@v)-.04*min(H,2.5*L)-(18-9*min(1,max(w,h)/L) if abs(t)<10 and gap<2 and max(w,h)<L and abs(center@v)<H*.32 else 0),i,[t/L,gap/L,d/H,W/L,H/L,np.hypot(max(t,0),gap)/L,float(t<-.16*L)]))
 if not rows:return None,0.
 choices=[]
 for row in sorted(rows):
  x,y,w,h=boxes[row[1]]
  if any(min(x+w,X+U)-max(x,X)>.64*min(w,U) and min(y+h,Y+V)-max(y,Y)>.64*min(h,V) for X,Y,U,V in (boxes[e[1]] for e in choices)):continue
  choices.append(row)
 rows=choices[:12];features=[a[2] for a in rows]+[[3,2,2,1,1,3,0]]*(12-len(rows))
 with torch.no_grad():prob=net(torch.tensor(features,dtype=torch.float32).clamp(-3,4)[None]).softmax(-1)[0].numpy()
 j=prob.argmax()
 if j>=len(rows) or prob[j]<.48:return None,0.
 return rows[j][1],round(float(prob[j]),4)
def relation(src):
 edges=list(detect(src))+list(forks(src));boxes=objects(src,edges);pairs=[]
 for e in edges:
  a,b,w,h,L,c=e;u=norm(b-a);scale=np.clip(1.4*np.linalg.norm(a-b),48,156)
  i,s=match(boxes,a,-u,scale);j,t=match(boxes,b,u,scale)
  pairs.append((e,i,j,s,t))
 return boxes,pairs
