from flat14.scene import *
from skimage.morphology import skeletonize
from scipy.spatial import cKDTree
def ports(src):
 hsv=cv2.cvtColor(src,cv2.COLOR_RGB2HSV)
 m=cv2.morphologyEx(((hsv[:,:,1]>33)&(hsv[:,:,2]>120)).astype('uint8'),cv2.MORPH_OPEN,np.ones((5,5),'uint8'))
 boxes=[];H,W=m.shape
 for c in cv2.findContours(m,cv2.RETR_EXTERNAL,2)[0]:
  x,y,w,h=map(int,cv2.boundingRect(c))
  if min(w,h)<23 or max(w,h)>min(w,h)*8 or w*h>H*W*.15 or cv2.contourArea(c)<.72*w*h:continue
  boxes.append([x,y,w,h])
 if len(boxes)<3:return [],[]
 ink=(src.max(2)<154).astype('uint8');mark=np.zeros_like(ink,dtype='int32')
 for i,(x,y,w,h) in enumerate(boxes):
  cv2.rectangle(ink,(x-3,y-3),(x+w+2,y+h+2),0,-1)
  cv2.rectangle(mark,(x-9,y-9),(x+w+8,y+h+8),i+1,-1)
 sk=skeletonize(ink>0).astype('uint8');deg=cv2.filter2D(sk,-1,np.ones((3,3),'uint8'))-1
 dist=cv2.distanceTransform(ink,cv2.DIST_L2,5)
 tips=np.argwhere((sk>0)&(mark>0)&(deg==1))[:,::-1]
 results=[]
 for pt in tips:
  x,y=pt;first=mark[y,x]-1;path=[pt];seen={tuple(pt)}
  for _ in range(600):
   if min(x,y,W-x,H-y)<2:break
   opts=np.argwhere(sk[y-1:y+2,x-1:x+2])[:,::-1]+[x-1,y-1]
   opts=[q for q in opts if tuple(q) not in seen]
   if not opts:break
   if len(path)>3:
    u=norm(pt-path[-min(len(path),7)])
    opts.sort(key=lambda q:-(norm(q-pt)@u))
    if norm(opts[0]-pt)@u<-.05:break
   pt=opts[0];seen.add(tuple(pt));path.append(pt);x,y=pt
   if mark[y,x] and mark[y,x]!=first+1 and len(path)>13:
    last=mark[y,x]-1
    if any({first,last}=={t['source'],t['target']} and np.linalg.norm(np.mean(path,0)-np.mean(t['path'],0))<13 for t in results):break
    P=np.array(path);width=dist[P[:,1],P[:,0]]
    if np.median(width)>3.2 or np.linalg.norm(P[-1]-P[0])<len(P)*.49:break
    # Compare the filled wedge evidence near both ends. Leave uncertain direction open.
    def evidence(Q):
     u=norm(Q[min(11,len(Q)-1)]-Q[0]);v=perp(u)
     rgb=sample(src,Q[0]+.5+(u*np.arange(-6,12)[:,None,None]+v*np.arange(-7,8)[:,None]).reshape(-1,2))
     counts=(rgb.max(1)<140).reshape(18,-1).sum(1)
     counts[counts>=14]=0;return float(np.max(np.convolve(counts,[.15,.2,.3,.2,.15],"valid")))
    left,right=evidence(P),evidence(P[::-1])
    if max(left,right)<5:break
    if left>right:P=P[::-1];first,last=last,first
    results.append(dict(source=int(first),target=int(last),path=P[::3].tolist()+[P[-1].tolist()],direction='both' if min(left,right)>=5 and abs(left-right)<3 else 'forward',evidence=sorted([left,right])))
    break
 if not results:return boxes,[]
 # Rank candidate ports using the learned scene graph with independent tangents at each end.
 a=[];u=[];length=[]
 for z in results:
  p=np.array(z['path']);a.extend([p[0],p[-1]]);u.extend([norm(p[0]-p[3]),norm(p[-1]-p[-4])]);length.extend([np.clip(len(p)*3,48,155)]*2)
 b=np.array(boxes,float);b[:,:2]+=b[:,2:]*.5
 f=features(np.array(a)[:,None],np.array(u)[:,None],b[None],np.array(length)[:,None])
 with torch.no_grad():prob=model(torch.tensor(f[None]))[0].softmax(-1).numpy()
 for i,z in enumerate(results):
  z['p']=[round(float(prob[i*2+j,z[role]]),4) for j,role in enumerate(['source','target'])]
  z['confirmed']=bool(min(z['p'])>.4 and max(z['evidence'])>=7.5 and all(boxes[z[role]][2]>max(50,boxes[z[role]][3]*1.15) for role in ['source','target']) and not (z['direction']=='both' and len(z['path'])<8))
 return boxes,results
