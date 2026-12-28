from flat13.model import Scene,features,D as BASE
from pathlib import Path
D=Path(__file__).resolve().parent
from flat12.graph import norm,perp,head,polygon,sample,col,xy,render,diff
import json,torch,cv2,numpy as np,re
torch.set_num_threads(3)
model=Scene();model.load_state_dict(torch.load(D/'scene14.pt',map_location='cpu',weights_only=True));model.eval()
def proposals(src):
 g=src.min(2)
 for cutoff in (198,151,94,224):
  n,lab,stats,_=cv2.connectedComponentsWithStats((g<cutoff).astype('uint8'))
  for z in np.flatnonzero((stats[:,4]>37)&(stats[:,4]<18000)):
   x,y,w,h,_=map(int,stats[z])
   if not z or min(w,h)<6 or max(w,h)<18 or max(w,h)>460 or max(w,h)<1.01*min(w,h):continue
   m=lab[y:y+h,x:x+w]==z
   u=np.array([1.,0.]) if w>=h else np.array([0.,1.])
   if h>w:m=m.T
   mid=np.array([x+w*.5,y+h*.5]);H,L=m.shape
   prof=m.sum(0);tip=np.argmax(prof)
   if prof[:3].mean()<prof[-3:].mean():u=-u;m=m[:,::-1];prof=prof[::-1]
   tip=np.argmax(prof);shaft=prof[:int(.39*L)];W=np.median(shaft)
   if not (1<=W<=.62*H and .42*L<tip<L-2 and .36*H<L-tip<1.8*H and prof[tip]>=.72*H and prof[-1]<.53*H):continue
   if np.std(shaft)>max(.85,W*.12) or np.ptp(np.where(m[:,:int(.39*L)])[0])>W+1.7:continue
   if np.corrcoef(prof[tip:],np.arange(L-tip))[0,1]>-.83:continue
   a=mid-u*L*.5;b=mid+u*L*.5;v=perp(u)
   if min(x,y,src.shape[1]-x-w,src.shape[0]-y-h)<4:continue
   yield (a,b,W,H,L-tip,np.median(sample(src,b-u*(L-tip)*.68+v*np.linspace(-H*.17,H*.17,9)[:,None]),0))
def masks(src,boxes):
 H,W=src.shape[:2];batch=[];coords=[]
 for x,y,w,h in boxes:
  X=int(round(x-w*5/23));Y=int(round(y-h*5/23));U=int(round(w*32/23));V=int(round(h*32/23))
  crop=cv2.getRectSubPix(src,(U,V),(X+(U-1)/2,Y+(V-1)/2))
  a=np.zeros((32,32,4),'f');a[:,:,:3]=cv2.resize(crop,(32,32),interpolation=cv2.INTER_AREA)/255.;a[5:28,5:28,3]=1
  batch.append(a);coords.append((X,Y,U,V))
 if not batch:return []
 with torch.no_grad():p=torch.cat([model.mask(x) for x in torch.tensor(np.stack(batch)).permute(0,3,1,2).split(96)]).sigmoid().numpy()[:,0]
 out=[]
 for (x,y,w,h),(X,Y,U,V),m in zip(boxes,coords,p):
  mask=cv2.resize(m,(U,V))[y-Y:y-Y+h,x-X:x-X+w]>.5
  # Align coarse masks to strong local boundaries, suppress background at corners.
  a=src[y:y+h,x:x+w].astype('f');bg=np.median(np.vstack([a[0],a[-1],a[:,0],a[:,-1]]),0)
  ink=(np.linalg.norm(a-bg,axis=2)>26).astype('uint8')
  contours=cv2.findContours(cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((3,3),'uint8')),cv2.RETR_EXTERNAL,2)[0]
  filled=cv2.drawContours(np.zeros_like(ink),contours,-1,1,-1)
  if .26<filled.mean()<.95:mask=mask&cv2.dilate(filled,np.ones((3,3),'uint8')).astype(bool)
  out.append(mask.astype('uint8'))
 return out
def analyze(src,g):
 boxes=g['boxes'].copy();edges=[];line={}
 for e in proposals(src):
  a,b,w,h,L,c=e
  if any(np.linalg.norm(b-z['tip'])<5 for z in edges):continue
  line[len(edges)]=e;edges.append(dict(start=a.tolist(),tip=b.tolist(),kind='axis'))
 for z in g['edges']+g['curves']:
  if any(np.linalg.norm(np.subtract(z['tip'],q['tip']))<5 for q in edges):continue
  edges.append(dict(start=z['start'],tip=z['tip'],kind=z.get('kind','legacy'),cross=z.get('cross',[])))
 H,W=src.shape[:2]
 for cutoff in (215,241):
  m=(src.min(2)<cutoff).astype('uint8')
  for a,b,w,h,L,c in line.values():cv2.fillPoly(m,[head(a,b,w,h,L).round().astype('int32')],0)
  for q in cv2.findContours(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),'uint8')),cv2.RETR_EXTERNAL,2)[0]:
   x,y,w,h=cv2.boundingRect(q)
   if min(w,h)<20 or w*h>H*W*.38 or cv2.contourArea(q)<.24*w*h or max(w,h)>min(w,h)*6:continue
   if not any(abs(x-X)+abs(y-Y)+abs(w-U)+abs(h-V)<.08*(w+h) for X,Y,U,V in boxes):boxes.append([x,y,w,h])
 if not edges or not boxes:return [],[],[],{}
 a=np.array([[z['start'],z['tip']] for z in edges],float);d=a-a[:,::-1];l=np.linalg.norm(d,axis=2);u=d/np.maximum(l[:,:,None],1)
 a=a.reshape(-1,2);u=u.reshape(-1,2);L=l.flatten().clip(48,155)
 b=np.array(boxes,float);b[:,:2]+=b[:,2:]*.5
 f=features(a[:,None],u[:,None],b[None],L[:,None])
 sel=np.where(((f[:,:,0]<1.25)&(f[:,:,1]>-.25)).any(0))[0]
 if not len(sel):return [],[],[],{}
 boxes=[boxes[j] for j in sel];f=f[:,sel];ms=masks(src,boxes)
 for j,((x,y,w,h),m) in enumerate(zip(boxes,ms)):
  q=np.argwhere(cv2.subtract(m,cv2.erode(m,np.ones((3,3),'uint8'),borderType=0,borderValue=0)))[:,::-1]+[x,y]
  for i in np.where(f[:,j,0]<1.25)[0]:
   if not len(q):f[i,j,0]=3;continue
   pts=q-a[i];t=pts@u[i];off=abs(pts@perp(u[i]))
   f[i,j,0]=min(3,np.hypot(t,off).min()/L[i])
   if (off<3).any():f[i,j,5]=t[off<3].min()/L[i]
 with torch.no_grad():logits=model(torch.from_numpy(f[None]))[0].numpy()
 for i,v in enumerate(logits):
  z=edges[i//2];role=['source','target'][i%2];X=f[i]
  v[:-1][(X[:,0]>.79)|(X[:,1]<-.05)|(X[:,5]<-.32)|(X[:,7]>.18)]=-100
  v[:-1]-=X[:,0]*4+np.maximum(X[:,2]-.35,0)*2
  p=torch.tensor(v).softmax(0).numpy();j=int(p.argmax());z[role]=j if j<len(boxes) and p[j]>.33 else None
  z[role+'_p']=round(float(p[j]),3)
 for z in edges:
  if z['source']==z['target']:z['source']=z['target']=None
 return boxes,ms,edges,line
def reconcile(g,boxes,edges):
 # Preserve reliable local assignments when a global hypothesis swallows a smaller instance.
 for z in edges:
  for r in g['edges']+g['curves']:
   if np.linalg.norm(np.subtract(z['tip'],r['tip']))>5:continue
   if r.get('cross'):z['cross']=r['cross']
   for k,role in enumerate(['source','target']):
    if r[role]==None or (k==0 and np.linalg.norm(np.subtract(z['start'],r['start']))>6):continue
    old=g['boxes'][r[role]];j=z[role]
    if old in boxes and (j==None or boxes[j][2]*boxes[j][3]>old[2]*old[3]*1.35 or (r['scores'][k]>.92 and z[role+'_p']<.75)):
     z[role]=boxes.index(old);z[role+'_fallback']=True
   break
 for i,z in enumerate(edges):
  for t in edges[:i]:
   for a,b in [('target','source'),('source','target')]:
    j,k=z[a],t[b]
    if j==None or k==None or j==k:continue
    x,y,w,h=boxes[j];X,Y,U,V=boxes[k]
    if (min(x+w,X+U)-max(x,X))>.82*min(w,U) and (min(y+h,Y+V)-max(y,Y))>.82*min(h,V) and min(w*h,U*V)>.48*max(w*h,U*V):
     shared=j if w*h>U*V else k
     if z['source' if a=='target' else 'target']!=shared and t['source' if b=='target' else 'target']!=shared:z[a]=t[b]=shared
