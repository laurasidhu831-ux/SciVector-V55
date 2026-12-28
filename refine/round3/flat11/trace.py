from pathlib import Path
import sys,json,cv2,numpy as np,torch,re
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent),str(D)]
from flat11.model import model
from flat10.network import sample,xy
from clean import render,col,diff
torch.set_num_threads(2)
net=model();net.load_state_dict(torch.load(D/'trace.pt',weights_only=True,map_location='cpu'));net.eval()
Y,X=np.mgrid[:32,:32].astype('f')
def ortho(u):return np.array([-u[1],u[0]])
def affinity(rgb,color):
 color=np.array(color,dtype=float)
 c=color-color.mean()
 if np.linalg.norm(c)<25:return np.clip((230-rgb.astype(float).mean(-1))/max(50,230-color.mean()),0,1)
 c=c/np.linalg.norm(c);v=rgb.astype(float)-rgb.mean(-1,keepdims=True)
 return np.clip((v@c-.72*np.linalg.norm(v,axis=-1))/.28/max(30,np.linalg.norm(color-color.mean())),0,1)
def patch(src,org,d,scale,tone,head=False):
 grid=org+scale*((X[:,:,None]-(25 if head else 16))*d+(Y[:,:,None]-15.5)*ortho(d))
 rgb=sample(src,grid.reshape(-1,2)).reshape(32,32,3)
 return affinity(rgb,tone).astype('f')
def predict(batch):
 with torch.no_grad():
  z=net(torch.from_numpy(np.array(batch,dtype='f'))[:,None]);z[:,:2]=z[:,:2].sigmoid();return z.numpy()
def heads(src):
 h,s,v=cv2.split(cv2.cvtColor(src,cv2.COLOR_RGB2HSV))
 seen=[];props=[];batch=[]
 for low in list(range(-10,170,15))+[200,201]:
  if low==201:mask=(s>191)
  elif low==200:mask=(v<135)&(s<85)
  else:mask=((h.astype(int)-low)%180<23)&(s>72)&(v>55)
  contours=cv2.findContours(mask.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
  for c in contours:
   if len(c)<5 or cv2.contourArea(c)<25:continue
   for eps in [1.1,2.3,4]:
    q=cv2.approxPolyDP(c,eps,True).reshape(-1,2).astype(float)+.5
    if len(q)<5:continue
    for i in range(len(q)):
     tip=q[i];l=q[i-1];r=q[(i+1)%len(q)];a=(l+r)*.5-tip
     L=np.linalg.norm(a);W=np.linalg.norm(l-r)
     if not 6<W<102 or not .5*W<L<1.6*W or abs(a@(l-r))>.3*W*L:continue
     d=a/L;n=ortho(d)
     if any(np.linalg.norm(tip-t)<1 and abs(W-w)<2 and d@u>.98 for t,w,u in seen[-30:]):continue
     z=tip+d*.63*L
     tone=np.median(sample(src,z+np.linspace(-.11,.11,7)[:,None]*W*n),0)
     if tone.min()>195:continue
     grid=tip+np.arange(.27,2.25,.1)[:,None,None]*L*d+np.linspace(-.76,.76,31)[None,:,None]*W*n
     ink=affinity(sample(src,grid.reshape(-1,2)),tone).reshape(-1,31)
     if low==201:ink=np.clip((ink-.55)*2.3,0,1)
     widths=(ink>.5).sum(1)
     if np.median(widths[4:7])<9 or np.median(widths[10:14])>14 or np.median(widths[9:13])<2:continue
     if ink[:,[0,1,-2,-1]].mean()>.34:continue
     scale=(L/11+W/13)*.5
     image=patch(src,tip,-d,scale,tone,True)
     if low==201:image=np.clip((image-.55)*2.3,0,1)
     batch.append(image);props.append((tip,d,L,W,tone));seen.append((tip,W,d))
     if len(props)>550:break
 if not props:return
 preds=predict(batch);seen=[]
 for j in np.argsort(-preds[:,0]):
  if preds[j,0]<.86:break
  t,d,L,W,tone=props[j]
  if any(np.linalg.norm(t-a)<W*.4 for a in seen):continue
  seen.append(t);yield t,d,L,W,tone,float(preds[j,0])
def get(k):
 p=Path('flat11')/k
 if (p/'r3').exists():return p/'input.png',p/'r3/flat10/v10.svg'
 case=next(c for c in json.load(open('flat10/cases.json')) if c['k']==k)
 return Path('flat10')/case['src'][0],Path('flat10')/case['src'][2]
def unit(d):return d/max(1e-6,np.linalg.norm(d))
def follow(src,proposal):
 tip,d,L,W,tone,confidence=proposal
 width=W*.32;step=max(2.2,width*.94);p=tip+d*(L+step*.73);init=d.copy()
 nodes=[];gap=0;probs=[];misses=[];centers=[]
 for i in range(145):
  if (p<2).any() or (p>np.array(src.shape[1::-1])-2).any():break
  n=ortho(d);bank=np.linspace(-1.48,1.48,45)*width
  vals=sample(src,p+bank[:,None]*n).astype(float)
  bg=np.median(np.r_[vals[:5],vals[-5:]],0)
  contrast=tone-bg;den=np.linalg.norm(contrast)
  if den<40:break
  strength=np.clip((vals-bg)@contrast/den**2,0,1.1)
  if np.ptp(tone)>40:
   strength*=np.clip(1.55-np.linalg.norm(vals-tone,axis=1)/max(den,85),0,1) if i>1 and nodes and nodes[-1][-1]>.8 else 1
  profile=np.maximum(0,strength-.07)
  profile[abs(bank)>width*1.13]=0
  h=np.argmax(profile);peak=np.median(np.sort(profile)[-5:])
  ok=peak>.077 and abs(bank[h])<width*1.07
  if ok:
   use=profile>peak*.44
   q=np.average(bank,weights=profile**2)
   sub=vals[abs(bank-q)<width*.17]
   actual=np.median(sub,0)
   residual=np.linalg.norm((actual-bg)-contrast*((actual-bg)@contrast/den**2))
   size=use.sum()*np.diff(bank)[0]
   ok=abs(q)<width*.73 and .18*width<size<2.12*width and residual<max(42,den*.56)
  if not ok:
   if len(nodes)<3 or gap>=2 or nodes[-1][-1]<.32:break
   misses.append(len(nodes));gap+=1;p+=step*d;continue
  gap=0
  qpos=p+n*q
  image=patch(src,qpos,d,width/3.6,tone)
  low=np.median(image[[0,1,-1,-2],:])
  image=np.clip((image-low)/max(.3,1-low),0,1)
  score=predict([image])[0];probs.append(float(score[1]))
  if nodes:
   observed=unit(qpos-nodes[-1][0])
   if d@observed<.61:break
   d=unit(.47*d+.53*observed)
  # Learned offset steers the next cross-section, including on short occlusions.
  if score[1]>.36:
   offset=np.clip(float(score[2])*(4/6),-.32,.32)
   d=unit(d+.57*offset*n)
  nodes.append((qpos,size,actual,bg,float(peak)))
  if i==0:width=np.clip(size,.68*width,1.8*width);step=max(2.2,width*.85)
  if len(nodes)>4 and np.linalg.norm(qpos-tip)<L:break
  if np.median([z[1] for z in nodes[-3:]])>1.9*width:break
  p=qpos+step*d
 if len(nodes)<3:return
 pts,sizes,colors,bgs,power=map(np.array,zip(*nodes))
 span=np.linalg.norm(pts[-1]-tip)
 curve=np.max(abs((pts-tip)@ortho(unit(pts[-1]-tip))))
 return dict(tip=tip,direction=init,L=L,W=W,tone=tone,pts=pts,sizes=sizes,colors=colors,bgs=bgs,power=power,prob=confidence,route=np.mean(probs),curve=curve,span=span,gaps=[i for i in set(misses) if i<len(nodes)])
