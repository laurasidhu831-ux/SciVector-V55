from pathlib import Path
import sys,cv2,json,numpy as np,xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from clean import col,render,diff
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
cv2.setNumThreads(2)
def candidates(src):
 h,s,v=cv2.split(cv2.cvtColor(src,cv2.COLOR_RGB2HSV))
 for low in range(-10,170,20):
  m=((h.astype(int)-low)%180<20)&(s>44)&(src.min(2)<202)
  if m.sum()<36:continue
  n,l,stats,c=cv2.connectedComponentsWithStats(m.astype('uint8'))
  ok=np.where((stats[:,4]>=3)&(stats[:,4]<145)&(stats[:,2:4].max(1)<32))[0];ok=ok[ok>0]
  if len(ok)<6:continue
  small=np.isin(l,ok).astype('uint8')
  for r in (4,7,11):
   _,lab,st,_=cv2.connectedComponentsWithStats(cv2.dilate(small,cv2.getStructuringElement(2,(2*r+1,)*2)))
   for j,(x,y,w,t,area) in enumerate(st[1:],1):
    if min(w,t)<2*r+11 or max(w,t)>2*r+170:continue
    a=np.s_[y:y+t,x:x+w];Y,X=np.where((lab[a]==j)&(small[a]>0));X+=x;Y+=y
    count=len(np.unique(l[Y,X]))
    if count<6 or len(X)<42:continue
    pts=np.c_[X,Y].astype(float)+.5
    yield low,r,pts,count
def basis(theta):
 return np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
def ellipse(pts):
 (x,y),(b,a),angle=cv2.fitEllipse(pts.astype('f'))
 if b<8 or a>200:return
 def err(p):
  x,y,a,b,t=p
  q=(pts-[x,y])@basis(t)
  return (np.linalg.norm(q/[a,b],axis=1)-1)*max(b,4)
 p=np.array([x,y,a/2,b/2,np.deg2rad(angle-90)])
 fit=least_squares(err,p,loss='cauchy',f_scale=1.0,bounds=(p-[6,6,a*.16,b*.2,.24],p+[6,6,a*.16,b*.2,.24]))
 x,y,a,b,t=fit.x
 q=(pts-[x,y])@basis(t)
 keep=abs(err(fit.x))<1.8
 return fit.x,keep
def xy(a):return ' '.join('%.3f'%v for v in a)
def sample(im,p):
 return cv2.remap(im,(p[:,0]-.5).astype('f'),(p[:,1]-.5).astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3)
def curve(q):
 a=np.roll(q,1,0);b=np.roll(q,-1,0);v=(b-a)/6
 return 'M'+xy(q[0])+''.join('C'+xy(q[i]+v[i])+' '+xy(b[i]-v[(i+1)%len(q)])+' '+xy(b[i]) for i in range(len(q)))+'Z'
def cross(src,o,B,a,b,before):
 u=np.arange(-a-10,a+10,.5);ts=np.arange(-b*1.6,b*1.61,.5)
 grid=np.stack(np.meshgrid(u,ts),-1)
 dark=240-sample(src,o+grid.reshape(-1,2)@B.T).astype(float).min(1).reshape(grid.shape[:2])
 mid=abs(u)<a*.68
 central=dark[:,mid]*(abs(ts[:,None])<b*.55);ix=np.argmax(central,0);active=central.max(0)>62
 if active.mean()<.52:return
 fit=np.r_[0,np.polyfit(u[mid][active],ts[ix][active],1)]
 for i in range(4):
  dist=abs(np.polyval(fit,u)[None,:]-ts[:,None])
  pick=(dist<(5 if i==0 else 2.4))&(dark>48)&((abs(u)<a*.72)|(abs(u)>a+2))
  if pick.sum()<20:return
  fit=np.polyfit(grid[pick,0],grid[pick,1],2,w=np.sqrt(dark[pick]))
 val=np.polyval(fit,u)
 if abs(val).max()>b*1.45 or abs(fit[0])>.018:return
 points=o+np.c_[u,val]@B.T
 pixels=sample(src,points)
 hits=pixels.min(1)<184
 if any(hits[m].mean()<.64 for m in [mid,u<-a-2,u>a+2]):return
 widths=((dark>58)&(abs(ts[:,None]-val)<3)).sum(0)*.5
 if np.median(widths[mid])>3.6:return
 solid=col(np.percentile(pixels[abs(u)>a+2],27,axis=0))
 limit=a+4.1
 def at(z):return o+B@np.array([z,np.polyval(fit,z)])
 # Match the two existing ink endpoints and retain their average weight.
 ends=[];tones=[];sizes=[]
 for sign in (-1,1):
  probe=at(sign*limit)
  t=np.arange(-2.4,2.5,.2)
  colors=sample(before,probe+t[:,None]*B[:,1])
  mass=np.maximum(0,230-colors.min(1).astype(float))
  if mass.max()<85:return
  shift=np.average(t,weights=mass)
  if abs(shift)>1.4:return
  ends.append(probe+shift*B[:,1]);tones.append(colors[mass.argmax()]);sizes.append(mass.sum()*.2/mass.max())
 left,right=ends;solid=col(np.min(tones,0)*.38+np.mean(tones,0)*.62)
 c=2*at(0)-(left+right)/2
 # Avoid a step at the boundary of the cleanup stroke.
 for j,sign in enumerate((-1,1)):
  pt=ends[j];direction=pt-c;direction/=np.linalg.norm(direction)
  t=np.arange(-2.5,2.51,.15);nrm=np.array([-direction[1],direction[0]])
  pts=pt+0.45*direction+t[:,None]*nrm
  pix=sample(before,pts);mass=np.maximum(0,238-pix.min(1).astype(float))
  if mass.max()>95 and abs(np.average(t,weights=mass))<.9:ends[j]=pt+np.average(t,weights=mass)*nrm
 left,right=ends
 return f'<path data-role="through" d="M{xy(left)} Q{xy(c)} {xy(right)}" stroke="{solid}" stroke-width="{np.clip(np.mean(sizes)*.94,1.25,2.35):.2f}" fill="none" stroke-linecap="round"/>'
def rings(src,before):
 found=[]
 for low,r,pts,n in candidates(src):
  z=ellipse(pts)
  if z is None:continue
  (x,y,a,b,t),keep=z;o=np.array([x,y]);B=basis(t)
  if keep.mean()<.70 or b<5 or a/b>5 or a<10:continue
  angles=np.linspace(0,2*np.pi,721)
  q=o+np.c_[a*np.cos(angles),b*np.sin(angles)]@B.T
  length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
  L=length[-1];N=round(L*3);step=L/N
  u=np.interp(np.arange(N)*step,length,angles)
  normal=np.c_[np.cos(u)/a,np.sin(u)/b]@B.T;normal/=np.linalg.norm(normal,axis=1)[:,None]
  mid=o+np.c_[a*np.cos(u),b*np.sin(u)]@B.T
  if (mid.min(0)<4).any() or (mid.max(0)>np.array(src.shape[1::-1])-4).any():continue
  bank=np.arange(-3,3.1,.5)
  rgb=sample(src,(mid[:,None]+normal[:,None]*bank[None,:,None]).reshape(-1,2)).reshape(N,-1,3)
  hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV).astype(float)
  ink=np.maximum(0,220-rgb.min(2).astype(float))*(((hsv[:,:,0]-low+5)%180)<30)
  center=np.exp(-.5*(bank/1.65)**2)*ink
  power=gaussian_filter1d(center.max(1),1.35,mode='wrap')
  mask=power>max(25,np.percentile(power,85)*.39)
  starts=np.where(mask & ~np.roll(mask,1))[0]
  if len(starts)<5 or not .34<mask.mean()<.84:continue
  intervals=np.diff(np.r_[starts,starts[0]+N])*step
  if intervals.max()>np.median(intervals)*2.25 or np.std(intervals)/intervals.mean()>.44:continue
  offset=(center@bank)/np.maximum(1,center.sum(1))
  def smooth(v):return gaussian_filter1d(v,8,mode='wrap')
  shift=smooth(offset*mask)/np.maximum(.1,smooth(mask.astype(float)))
  mid+=normal*shift[:,None]*.92
  outline=mid[np.linspace(0,N,32,endpoint=False).astype(int)]
  path=curve(outline)
  bg=sample(src,mid+normal*3.3)
  if np.mean(bg.min(1)>219)<.85:continue
  base=sample(src,mid-normal*3.4)
  if np.mean(base.min(1)>210)<.58:continue
  line=cross(src,o,B,a,b,before)
  if not line and np.mean(bg.min(1)<186)>.025:continue
  core=sample(src,mid[mask]);inkcolor=col(np.percentile(core,26,axis=0))
  width=np.clip(np.median((ink[mask]>35).sum(1))*.41,1.1,2.4)
  # Preserve the measured dash phase, regularize duty cycle and use rounded ends.
  ends=np.where(~mask & np.roll(mask,1))[0]
  lens=np.array([min((int(e)-i)%N for e in ends) for i in starts])*step
  realL=np.linalg.norm(mid-np.roll(mid,1,0),axis=1).sum()
  arr=[];start=starts[0]*step+width*.45
  for l,p in zip(lens,intervals):
   d=np.clip(.76*l+.24*p*mask.mean()-width*.88,.6,p-.6)
   arr.extend([d,p-d])
  arc=np.r_[0,np.cumsum(np.linalg.norm(mid-np.roll(mid,-1,0),axis=1))]
  def along(z):return np.floor(z/L)*realL+np.interp(z%L,np.arange(N+1)*step,arc)
  arr=np.diff(along(start+np.r_[0,np.cumsum(arr)]));start=along(start)
  fac=1
  dash=' '.join('%.3f'%(v*fac) for v in arr)
  stroke=f'<path data-role="dashed-loop" d="{path}" fill="{col(np.median(base,0))}" stroke="{inkcolor}" stroke-width="{width:.2f}" stroke-dasharray="{dash}" stroke-dashoffset="{-start*fac:.3f}" stroke-linecap="round"/>'
  clear=f'<path d="{path}" fill="none" stroke="{col(np.percentile(bg,85,axis=0))}" stroke-width="5.6"/>'
  if not line and np.mean(base.min(1)<170)>.06:continue
  found.append((len(starts)+int(bool(line))*5,o,a,clear+stroke+(line or ''),len(starts),bool(line)))
 seen=[]
 for _,o,a,s,n,c in sorted(found,key=lambda z:-z[0]):
  if any(np.linalg.norm(o-p)<a*.73 for p in seen):continue
  seen.append(o);yield s,dict(kind='loop',center=o.round(2).tolist(),dashes=n,through=c)
def straight(src,before):
 # Thin repeated runs supported across multiple scanlines. Match only observed intervals.
 for vertical in [False,True]:
  im=src.transpose(1,0,2).copy() if vertical else src
  prior=before.transpose(1,0,2) if vertical else before
  g=im.min(2);ink=(g<185)&(cv2.morphologyEx(g,cv2.MORPH_CLOSE,np.ones((11,1),np.uint8)).astype(int)-g>38)
  runs=[]
  for y,row in enumerate(ink):
   edge=np.diff(np.r_[0,row,0]);u=np.where(edge==1)[0];v=np.where(edge==-1)[0]
   if len(u)<4:continue
   lengths=v-u;delta=np.diff(u)
   for i in range(len(u)-3):
    if lengths[i]<4 or lengths[i]>38 or not 1.22<delta[i]/lengths[i]<3.7:continue
    j=i+1
    while j<len(u) and abs(lengths[j]-lengths[i])<=max(2,lengths[i]*.22) and abs(delta[j-1]-delta[i])<=max(2,delta[i]*.15):j+=1
    if j-i<4:continue
    arr=np.c_[u[i:j],v[i:j]]
    runs.append((j-i,y,arr)); 
  done=[]
  for n,y,arr in sorted(runs,key=lambda r:-r[0]):
   x0,x1=arr[0,0],arr[-1,1]
   if any(abs(y-b)<6 and min(x1,d)>max(x0,a) for a,b,d in done):continue
   xs=arr.mean(1).astype(int)
   if y<5 or y>=im.shape[0]-5:continue
   sl=ink[y-5:y+6,xs].mean(1)>.66
   lo=hi=5
   while lo>0 and sl[lo-1]:lo-=1
   while hi<10 and sl[hi+1]:hi+=1
   width=hi-lo+1;yc=y+(lo+hi)/2-4.5
   if width>6:continue
   pigment=im[y,xs].astype(float)
   if np.median(np.std(pigment,0))>30:continue
   pigment=np.median(pigment,0)
   back=im[[y+lo-7,y+hi-3],x0:x1].astype(float)
   if np.mean(back.min(2)<180)>.07 or np.std(back,axis=1).mean()>17:continue
   centers=arr.mean(1);step,first=np.polyfit(np.arange(n),centers,1)
   if np.max(abs(centers-first-step*np.arange(n)))>1.5:continue
   length=np.median(arr[:,1]-arr[:,0]);start=first-length/2;end=first+(n-1)*step+length/2
   def loc(x):return xy([yc,x] if vertical else [x,yc])
   path=f'M{loc(start)} L{loc(end)}'
   background=np.median(back.reshape(-1,3),0)
   bg=col(background)
   contrast=background-pigment
   if contrast.max()<42:continue
   mass=np.clip((background-im[y-4:y+5,xs].astype(float))@contrast/(contrast@contrast),0,1)
   actual=np.clip(np.median(np.sum(mass,0)),width*.72,width*1.2)
   if abs(actual-width)>.1:width=round(float(actual),2)
   yc=y+.5+np.median((np.arange(-4,5)@mass)/np.maximum(mass.sum(0),.01))
   # Estimate subpixel lengths from antialiased coverage, preserving the phase.
   spans=[]
   for a,b in arr:
    ix=np.arange(max(0,a-1),min(b+1,im.shape[1]))
    density=np.clip((background-im[y-4:y+5,ix].astype(float))@contrast/(contrast@contrast),0,1).sum(0)/width
    density=np.minimum(1,density)
    center=np.average(ix+.5,weights=density+.001)
    size=.8*density.sum()+.2*length
    spans.extend([center-size/2,center+size/2])
   if np.min(np.diff(spans))<.4:continue
   path=f'M{loc(spans[0])} L{loc(spans[-1])}'
   rhythm=xy(np.r_[np.diff(spans),20])
   # Only clean individual mark footprints. Never paint across a gap.
   # Leave transverse strokes visible under the new ink.
   safe=[]
   for a,b in arr:
    strip=prior[[y+lo-7,y+hi-3],a:b].astype(float)
    if np.max(abs(strip-background).mean(2))<36:safe.append((a,b))
   if not safe:continue
   cleanup=' '.join(f'M{loc(a-.35)} L{loc(b+.35)}' for a,b in safe)
   # Preserve the ink of adjacent run segments in the existing vector drawing.
   prior_core=prior[y+lo-5:y+hi-4,xs].astype(float).min(0)
   target=np.median(prior_core,0)
   if np.max(abs(target-pigment))<96 and width>1.2:pigment=pigment*.45+target*.55
   part=f'<path d="{cleanup}" stroke="{bg}" stroke-width="{width+1.2}" fill="none"/><path data-role="axis" d="{path}" stroke="{col(pigment)}" stroke-width="{width}" stroke-dasharray="{rhythm}" fill="none"/>'
   done.append((x0,y,x1));yield part,dict(kind='axis',vertical=vertical,center=[yc,float(centers.mean())] if vertical else [float(centers.mean()),yc],dashes=n)
def arcs(src):
 from scipy.interpolate import UnivariateSpline
 from scipy.spatial import cKDTree
 g=src.min(2);local=cv2.morphologyEx(g,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(9,9)))
 n,l,stats,c=cv2.connectedComponentsWithStats(((g<193)&(local.astype(int)-g>49)).astype('uint8'))
 items=[]
 for i in np.flatnonzero((stats[:,4]>=5)&(stats[:,4]<145)&(stats[:,2:4].max(1)<31)):
  if i==0:continue
  x,y,w,h,m=stats[i];Y,X=np.where(l[y:y+h,x:x+w]==i);X+=x;Y+=y
  val,vec=np.linalg.eigh(np.cov(X,Y));v=vec[:,1];length=np.ptp(X*v[0]+Y*v[1])+1
  if length<4 or val[1]<val[0]*4 or length>23:continue
  items.append((c[i]+.5,v,length,m/length,np.median(src[Y,X],0),np.percentile(local[Y,X],75)))
 if len(items)<5:return
 P,V,L,W,C,G=map(np.array,zip(*items));tree=cKDTree(P);adj={}
 for i,j in tree.query_pairs(39):
  delta=P[j]-P[i];d=np.linalg.norm(delta)
  if not .95<d/max(L[i],L[j])<2.65 or min(L[i],L[j])<max(L[i],L[j])*.58:continue
  if abs(W[i]-W[j])>1.45 or abs(C[i]-C[j]).mean()>36:continue
  if min(abs(delta@V[i]),abs(delta@V[j]))<d*.93:continue
  adj.setdefault(i,[]).append(j);adj.setdefault(j,[]).append(i)
 used=set()
 for i in sorted(adj):
  if len(adj[i])!=1 or i in used:continue
  ids=[i];used.add(i)
  while True:
   opts=[j for j in adj[ids[-1]] if j not in used]
   if len(opts)!=1:break
   ids.append(opts[0]);used.add(opts[0])
  if len(ids)<5:continue
  p=P[ids];v=V[ids];d=np.diff(p,axis=0);t=np.r_[0,np.linalg.norm(d,axis=1).cumsum()]
  if np.max(abs(v[:,0]*v[:,1]))<.32 or np.std(np.diff(t))/np.mean(np.diff(t))>.22:continue
  fit=[UnivariateSpline(t,q,s=.13*len(p)) for q in p.T]
  def at(u):return np.stack([f(u) for f in fit],-1)
  if np.linalg.norm(at(t)-p,axis=1).max()>1.18:continue
  length=L[ids];width=np.median(W[ids]);half=length/2
  starts=t-half;ends=t+half
  if np.min(starts[1:]-ends[:-1])<.7:continue
  path='M'+xy(at(starts[0]));stops=np.r_[starts[0],t,ends[-1]]
  def tangent(u):return np.array([f(u,1) for f in fit])
  for a,b in zip(stops,stops[1:]):
   path+='C'+xy(at(a)+tangent(a)*(b-a)/3)+' '+xy(at(b)-tangent(b)*(b-a)/3)+' '+xy(at(b))
  u=np.linspace(starts[0],ends[-1],round(ends[-1]-starts[0])+1)
  mid=at(u);norm=np.gradient(mid,axis=0)[:,::-1]*[-1,1]
  bg=np.stack([sample(src,mid+norm*sign*(width*.5+1.6)) for sign in (-1,1)])
  if (bg.min(2)<185).mean()>.025 or np.std(bg.reshape(-1,3),0).mean()>16:continue
  ink=sample(src,p);color=col(np.median(ink,0))
  arr=np.diff(np.c_[starts,ends].ravel());arr[::2]-=width*.64;arr[1::2]+=width*.64;arr=np.r_[arr,50]
  if arr.min()<.25:continue
  wipe=f'<path d="{path}" stroke="{col(np.median(bg.reshape(-1,3),0))}" fill="none" stroke-linecap="round" stroke-width="{width+1.8:.2f}"/>'
  yield wipe+f'<path d="{path}" data-role="arc" fill="none" stroke="{color}" stroke-linecap="round" stroke-width="{width*.91:.2f}" stroke-dasharray="{xy(arr)}" stroke-dashoffset="{-width*.32:.3f}"/>',dict(kind='arc',center=p.mean(0).round(2).tolist(),dashes=len(ids))
def solid_repairs(src,before):
 # Restore a faint straight stroke only where the source continuously supports it.
 g=src.min(2);bg=cv2.morphologyEx(g,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(7,7)))
 ridges=((bg.astype(float)-g>55)&(g<176)).astype('uint8')
 seg=cv2.HoughLinesP(ridges,1,np.pi/720,threshold=27,minLineLength=40,maxLineGap=2)
 if seg is None:return
 used=np.zeros_like(g)
 for x,y,X,Y in seg.reshape(-1,4)[:350]:
  a=np.array([x,y])+.5;v=np.array([X-x,Y-y]);L=np.linalg.norm(v);v=v/L;norm=np.array([-v[1],v[0]])
  u=np.arange(int(L));points=a+u[:,None]*v
  stripe=np.arange(-2,2.1,.5)
  pix=sample(src,(points[:,None]+stripe[None,:,None]*norm).reshape(-1,2)).reshape(len(u),-1,3)
  bright=pix[:,[0,-1]].min(2).astype(float)
  weight=np.maximum(0,bright.min(1)[:,None]-pix.min(2)-25)
  valid=(weight.max(1)>33)&(bright.min(1)>176)
  if valid.mean()<.76:continue
  offsets=(weight@stripe)/np.maximum(weight.sum(1),1)
  coef=np.polyfit(u[valid],offsets[valid],1)
  line=points+np.polyval(coef,u)[:,None]*norm
  ix,iy=line.astype(int).T
  if ix.min()<0 or iy.min()<0 or ix.max()>=g.shape[1] or iy.max()>=g.shape[0]:continue
  ink=sample(src,line).astype(float);old=sample(before,line).astype(float)
  good=(ink.min(1)<193)&(abs(offsets-np.polyval(coef,u))<.62)&valid
  bad=((old.min(1)-ink.min(1))>46)&good
  if bad.sum()<4:continue
  edges=np.diff(np.r_[0,good,0])
  for i,j in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
   if j-i<12 or bad[i:j].sum()<4 or used[iy[i:j],ix[i:j]].any():continue
   color=np.median(ink[i:j],axis=0)
   if np.std(ink[i:j],0).mean()>26:continue
   width=np.clip(np.median((weight[i:j]>36).sum(1))*.4,.75,2)
   used[iy[i:j],ix[i:j]]=1
   yield f'<path data-role="solid" d="M{xy(line[i])} L{xy(line[j-1])}" stroke="{col(color)}" stroke-width="{width:.2f}" fill="none" stroke-linecap="round"/>',dict(kind='solid',center=line[(i+j)//2].round(2).tolist(),dashes=0)
def run9(f,prev,d):
 d.mkdir(parents=True,exist_ok=True)
 src=cv2.imread(str(f/'original.png'))[:,:,::-1].copy();h,w=src.shape[:2]
 base=prev.read_text();before=render(base,src)
 reports=[];parts=[];occupied=np.zeros((h,w),'uint8')
 olderr=diff(src,before)
 for part,m in [*rings(src,before),*straight(src,before),*arcs(src),*solid_repairs(src,before)]:
  if len(reports)>90:break
  # Rasterize on a unique sentinel background twice to measure the true footprint.
  wrap=f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><rect width="100%" height="100%" fill="black"/>'+part+'</svg>'
  black=render(wrap,src)
  white=render(wrap.replace('fill="black"','fill="white"',1),src)
  alpha=(255-white[:,:,0].astype(float)+black[:,:,0])/255
  mask=alpha>.035
  if not mask.any() or occupied[mask].any():continue
  trial=np.clip(black[mask]+before[mask]*(1-alpha[mask,None]),0,255)
  err=abs(trial-src[mask]).mean(1)
  delta=float(err.mean()-olderr[mask].mean())
  # Permit subpixel re-centering only when ink survives within one pixel.
  dark=before.min(2);dark[mask]=trial.min(1)
  lost=int(((src[mask].min(1)<125)&(before[mask].min(1)<155)&(cv2.erode(dark,np.ones((3,3),np.uint8))[mask]>176)).sum())
  accepted=lost==0 and delta<dict(loop=9,axis=4,arc=7,solid=-.5)[m['kind']]
  reports.append(dict(**m,delta=round(delta,3),lost=lost,accepted=accepted))
  if accepted:
   occupied[mask]=1
   parts.append('<g id="line9_%d">'%len(parts)+part+'</g>')
 out=base.replace('</svg>',''.join(parts)+'</svg>') if parts else base
 after=render(out,src) if parts else before
 root=ET.fromstring(out);ids=[e.get('id') for e in root.iter() if e.get('id')]
 assert len(ids)==len(set(ids)) and '<image' not in out
 assert not np.any((src.min(2)<125)&(before.min(2)<155)&(cv2.erode(after.min(2),np.ones((3,3),np.uint8))>178))
 report=dict(accepted=len(parts),before=float(olderr.mean()),after=float(diff(src,after).mean()),changed=int((before!=after).any(2).sum()),objects=reports)
 (d/'stats.json').write_text(json.dumps(report,indent=1));(d/'v9.svg').write_text(out)
 print(d,report['accepted'],report['changed'],[(j['kind'],j['delta'],j['lost']) for j in reports][:15],flush=True)
