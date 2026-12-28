from pathlib import Path
import sys,re,json,cv2,numpy as np,xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lib"))
from clean import col,render,diff,lost
from skimage.metrics import structural_similarity
cv2.setNumThreads(2)
pat=r'<path id="Reg_\d+" [^>]+/>'
def idmap(s,src):
 paths=re.findall(pat,s);it=iter(range(len(paths)))
 def mark(m):
  c='#%06x'%(((next(it)+1)*125779)%16777216)
  return re.sub(r' (fill|stroke)="(?!none)[^"]+"',lambda t:' '+t[1]+'="'+c+'"',m[0])
 rgb=render(re.sub(pat,mark,s),src).astype(np.int64)
 ids=(((rgb[:,:,0]*256+rgb[:,:,1])*256+rgb[:,:,2])*pow(125779,-1,16777216))%16777216-1
 ids[(ids<0)|(ids>=len(paths))]=-1
 return paths,ids

def unify(s,src,before):
 # Collapse small posterized ramps into the surrounding pigment, retaining round highlights.
 fills={}
 for m in re.finditer(r'<linearGradient id="([^"]+)"[^>]*>(.*?)</linearGradient>',s):
  colors=re.findall('stop-color="#([a-fA-F0-9]{6})"',m[2])
  if len(colors)<2 or 'stop-opacity' in m[2]:continue
  colors=np.array([list(bytes.fromhex(x)) for x in colors],float)
  span=np.ptp(colors,0)
  if span.max()<=104 and span.mean()>4:fills[m[1]]=span.mean()
 paths,ids=idmap(s,src)
 change={};boxes={}
 yy,xx=np.where(ids>=0);ii=ids[yy,xx];order=ii.argsort()
 edge=cv2.Canny(src,45,100)
 for sl in np.split(order,np.flatnonzero(np.diff(ii[order]))+1):
  if not 6<=len(sl)<=360:continue
  i=ii[sl[0]];p=paths[i];m=re.search(r'fill="url\(#([^)]+)\)"',p)
  if not m or m[1] not in fills:continue
  y,x=yy[sl],xx[sl]
  if np.ptp(x)>44 or np.ptp(y)>44 or (np.ptp(x)+1)*(np.ptp(y)+1)>len(sl)*6:continue
  if np.mean(edge[y,x]>0)>.18:continue
  old=before[y,x].astype(float);rgb=src[y,x].astype(float);median=np.median(rgb,0)
  if np.std(rgb.mean(1))>19 or np.ptp(old,0).max()<14:continue
  if np.mean(abs(rgb-median))-np.mean(abs(rgb-old))>2.4:continue
  change[p]=p.replace(m[0][6:-1],col(median))
  boxes[p]=np.s_[max(0,y.min()-2):y.max()+3,max(0,x.min()-2):x.max()+3]
 def build():return re.sub(pat,lambda m:change.get(m[0],m[0]),s)
 if not change:return s,before,0
 trial=render(build(),src);bad=lost(src,before,trial)|(diff(before,trial)>43)
 for p in list(change):
  if bad[boxes[p]].any():del change[p]
 out=build();im=render(out,src)
 if lost(src,before,im).any():return s,before,0
 return out,im,len(change)

def simplify(s,src,before):
 paths,ids=idmap(s,src)
 refs=set(re.findall('href="#([^"]+)"',s))
 y,x=np.where(ids>=0);ix=ids[y,x];order=ix.argsort();ix=ix[order];x=x[order];y=y[order]
 area=np.bincount(ix,minlength=len(paths))
 link={}
 def bounds(u,v):
  ok=(u!=v)&(u>=0)&(v>=0)
  for (i,j),n in zip(*np.unique(np.stack([u[ok],v[ok]],1),axis=0,return_counts=True)):
   for a,b in [(i,j),(j,i)]:link.setdefault(a,{}).setdefault(b,0);link[a][b]+=int(n)
 for delta in [1,2]:
  bounds(ids[:,delta:],ids[:,:-delta]);bounds(ids[delta:,:],ids[:-delta,:])
 groups={};tone={}
 for sl in np.split(np.arange(len(ix)),np.flatnonzero(np.diff(ix))+1):
  if not len(sl):continue
  i=int(ix[sl[0]]);groups[i]=(y[sl],x[sl]);tone[i]=np.median(before[y[sl],x[sl]],axis=0)
 proposed={};reserved=set()
 for i in np.argsort(area):
  if area[i]<2 or area[i]>110 or i in reserved or i not in link:continue
  p=paths[i];name=p.split('"')[1]
  if name in refs or 'transform=' in p or 'fill="none"' in p:continue
  yy,xx=groups[i];w,h=np.ptp(xx)+1,np.ptp(yy)+1
  if max(w,h)>23 or max(w,h)>min(w,h)*3.4 or min(tone[i])<32:continue
  if max(w,h)<7 and min(w,h)/max(w,h)>.68 and area[i]/(w*h)>.55:continue
  opts=[(np.mean(abs(tone[i]-tone[j]))-min(6,n*.35),j,n) for j,n in link[i].items() if j not in proposed and area[j]>area[i]*1.25]
  if not opts:continue
  _,j,n=min(opts)
  delta=np.abs(tone[i]-tone[j])
  if n<2 or delta.mean()>27 or delta.max()>41:continue
  if np.mean(abs(np.median(src[yy,xx],axis=0)-tone[j]))>22:continue
  proposed[i]=j;reserved.add(j)
 # Merge touching geometry instead of exposing whatever lies behind a removed region.
 import pathops
 from fontTools.svgLib.path import parse_path
 from fontTools.pens.svgPathPen import SVGPathPen
 shapes={};changes={};members={};boxes={}
 def shape(i):
  if i not in shapes:
   q=pathops.Path();parse_path(re.search(' d="([^"]+)"',paths[i])[1],q.getPen());shapes[i]=q
  return shapes[i]
 def solid(p,c):
  return re.sub(r' (fill|stroke)="(?!none)[^"]+"',lambda m:' '+m[1]+'="'+col(c)+'"',p)
 for i,j in proposed.items():
  if paths[j].split('"')[1] in refs or len(paths[j])>16000:continue
  try:
   q=shape(i);p=shape(j);x,y,X,Y=q.bounds
   if X-x>32 or Y-y>32 or abs(q.area)>170 or len(q)>1:continue
   # Reject unconnected islands and changes to holes.
   u=pathops.op(p,q,pathops.PathOp.UNION)
   if len(u)!=len(p) or abs(abs(u.area)-abs(p.area)-abs(q.area))>max(1.8,.06*abs(q.area)):continue
   if 'url(' in paths[j] and np.std(before[groups[j]].astype(float),axis=0).max()>5:continue
   pen=SVGPathPen(None,ntos=lambda z:('%0.3f'%z).rstrip('0').rstrip('.'));u.draw(pen)
   changes[j]=solid(re.sub(' d="[^"]+"',' d="'+pen.getCommands()+'"',paths[j]),tone[j])
   members.setdefault(j,[]).append(i);shapes[j]=u
   boxes[i]=np.s_[max(0,int(y)-2):int(Y)+4,max(0,int(x)-2):int(X)+4]
  except (ValueError,RuntimeError,pathops.PathOpsError):continue
 def build():
  replacements={paths[j]:changes[j] for j in members}
  for parts in members.values():
   for i in parts:replacements[paths[i]]=''
  return re.sub(pat,lambda m:replacements.get(m[0],m[0]),s)
 for _ in range(3):
  if not members:break
  im=render(build(),src);err=diff(src,im)-diff(src,before)
  bad=lost(src,before,im)|(diff(im,before)>42)|(err>30)
  drop=[]
  by,bx=np.where(bad)
  for j,parts in members.items():
   l,t,r,b=shape(j).bounds
   if ((bx>=l-1)&(bx<r+1)&(by>=t-1)&(by<b+1)).any() or any(bad[boxes[i]].any() or err[groups[i]].mean()>10 or err[groups[i]].sum()>370 for i in parts):drop.append(j)
  if not drop:break
  for j in drop:del members[j]
 clean=build();im=render(clean,src) if members else before
 if lost(src,before,im).any() or diff(im,before).max()>55:return s,before,0
 return clean,im,sum(map(len,members.values()))
def curve(contour,eps):
 pts=cv2.approxPolyDP(contour,eps,True)[:,0].astype(float)+.5
 if len(pts)<3:return ''
 def xy(x):return '%.2f %.2f'%tuple(x)
 mid=(pts+np.roll(pts,-1,0))/2
 return 'M'+xy(mid[-1])+''.join('Q'+xy(p)+' '+xy(m) for p,m in zip(pts,mid))+'Z'

def planes(s,src,base):
 # Recover one connected light or shadow plane per coherent residual, measured at two scales.
 paths,ids=idmap(s,src)
 g=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY).astype('f')
 old=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY).astype('f')
 blur=cv2.bilateralFilter(g,9,23,2.4)
 residual=blur-old;edges=cv2.Canny(src,52,112)>0
 relief=np.zeros(g.shape,bool)
 if 'id="relief_' in s:
  marked=re.sub(r'<path id="(?:relief_|join_|facet_)[^>]+/>',lambda m:re.sub('fill="[^"]+"','fill="#00fe02"',m[0]),s)
  relief=cv2.dilate((diff(render(marked,src),base)>1).astype('uint8'),np.ones((7,7),'uint8'))>0
 valid=(ids>=0)&(old>60)&(old<249)&(~relief)&(~edges)
 # Filter out line art and uniform backgrounds.
 broad=cv2.GaussianBlur(g,(0,0),7)
 areas=np.bincount((ids+1).ravel())
 valid&=areas[ids+1]>=116
 proposals=[]
 for sign in [-1,1]:
  signal=residual*sign
  mask=((signal>5.5)&valid&((blur-broad)*sign>1.3)).astype('uint8')
  mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
  mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
  for cnt in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
   x,y,w,h=cv2.boundingRect(cnt)
   if min(w,h)<4 or max(w,h)<12 or cv2.contourArea(cnt)<70:continue
   patch=np.zeros((h,w),'uint8');cv2.drawContours(patch,[cnt-[x,y]],-1,1,-1)
   yy,xx=np.where(patch);yy+=y;xx+=x
   labs=ids[yy,xx];i=np.bincount(labs+1).argmax()-1
   if i<0 or np.mean(labs==i)<.72:continue
   use=(labs==i)&valid[yy,xx]
   Y,X=yy[use],xx[use]
   if len(Y)<34 or np.median(signal[Y,X])<7 or np.mean(signal[Y,X]>3)<.72:continue
   if np.ptp(base[Y,X].astype(float),axis=0).mean()>36:continue
   med=np.median(src[Y,X],axis=0);prev=np.median(base[Y,X],axis=0)
   color=prev+np.clip(med-prev,-38,38)*.95
   if np.mean(abs(src[Y,X]-color))>=np.mean(abs(src[Y,X]-prev))-2:continue
   shape=curve(cnt,min(2.8,max(1.15,.025*max(w,h))))
   if shape:proposals.append((i,shape,col(color),Y,X,sign))
 def build():
  add={}
  for k,(i,shape,c,*_) in enumerate(proposals):
   add.setdefault(i,[]).append(f'<path id="v8_plane_{k}" d="{shape}" fill="{c}"/>')
  repl={}
  for i,items in add.items():
   p=paths[i];d=re.search(' d="([^"]+)"',p)[1];ref=f'v8_clip_{i}'
   repl[p]=p+f'<defs><clipPath id="{ref}"><path d="{d}"/></clipPath></defs><g clip-path="url(#{ref})">'+''.join(items)+'</g>' 
  return re.sub(pat,lambda m:repl.get(m[0],m[0]),s)
 for _ in range(3):
  if not proposals:break
  out=build();im=render(out,src)
  bad=lost(src,base,im)|((diff(im,base)>1)&relief)|(diff(src,im)-diff(src,base)>24)
  bad=cv2.dilate(bad.astype('uint8'),np.ones((5,5),'uint8'))
  delta=diff(src,base)-diff(src,im)
  keep=[p for p in proposals if not bad[p[3],p[4]].any() and delta[p[3],p[4]].mean()>1.5]
  if len(keep)==len(proposals):break
  proposals=keep
 return build(),len(proposals)

def run8(f,prev,d):
 d.mkdir(exist_ok=True,parents=True);s=prev.read_text()
 src=cv2.imread(str(f/'original.png'))[:,:,::-1].copy();before=render(s,src)
 simple,mid,ramps=unify(s,src,before)
 clean,im,removed=simplify(simple,src,mid)
 out,n=planes(clean,src,im);after=render(out,src)
 if lost(src,before,after).any():out=clean;after=im;n=0
 root=ET.fromstring(out);ids=[e.get('id') for e in root.iter() if e.get('id')]
 assert len(ids)==len(set(ids)) and '<image' not in out and not lost(src,before,after).any()
 assert re.findall('<path id="relief_[^>]+>',s)==re.findall('<path id="relief_[^>]+>',out)
 def measure(im):return dict(mae=float(diff(src,im).mean()),ssim=structural_similarity(src,im,channel_axis=2))
 report=dict(old=measure(before),new=measure(after),removed=removed,ramps=ramps,planes=n,changed=int(np.any(before!=after,2).sum()),oldpaths=s.count('<path'),paths=out.count('<path'),bytes=len(out.encode()))
 print(d,report,flush=True);(d/'stats.json').write_text(json.dumps(report,indent=1));(d/'v8.svg').write_text(out)
