from pathlib import Path
import json,sys,cv2,numpy as np,xml.etree.ElementTree as ET,re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flat9.lines import sample as raw_sample,xy
def sample(src,points):
 if len(points)<30000:return raw_sample(src,points)
 return np.concatenate([raw_sample(src,z) for z in np.array_split(points,1+len(points)//28000)])
from clean import render,col,diff
cv2.setNumThreads(2)
def polygon(pts):return 'M'+' L'.join(xy(q) for q in pts)+' Z'
def fit_arrow(src,x,y,w,h,u,v,a,b,mid,neck,span,width,color,paper):
 from scipy.optimize import least_squares
 crop=src[y-2:y+h+2,x-2:x+w+2].astype(float)
 q,p=np.indices(crop.shape[:2]);z=np.stack([p-1.5,q-1.5],2)
 U=z@u;V=z@v-mid
 cond=(U>=a-2)&(U<=b+2)&(abs(V)<np.where(U<neck-2,width/2+2,span/2+2))
 U=U[cond];V=V[cond]
 contrast=paper-color
 ink=np.clip((paper-crop[cond])@contrast/max(1,contrast@contrast),0,1)
 def loss(z):
  left,right,base,H,r,d0,d1,flare=z
  q=abs(V-d0-(U-a)/(b-a)*(d1-d0))
  shaft=np.minimum.reduce([U-left,base+flare-U,r-q])
  slope=H/max(1,right-base)
  head=np.minimum(U-base-flare*(1-q/H),((right-U)*slope-q)/np.hypot(1,slope))
  return np.clip(np.maximum(shaft,head)*.84+.5,0,1)-ink
 z=np.array([a,b,neck,span/2,width/2,0,0,.06*(b-neck)])
 delta=np.array([1.4,1.8,1.6,1.4,min(.95,width*.32),1.3,1.3,.18*(b-neck)])
 A,B,K,H,r,d0,d1,F=least_squares(loss,z,bounds=(z-delta,z+delta),max_nfev=15,loss='soft_l1',f_scale=.17).x
 def pt(z,t=0):return z*u+(mid+d0+(z-a)/(b-a)*(d1-d0)+t)*v+[x,y]
 j=K+F*(1-r/H)
 return np.array([pt(A,-r),pt(j,-r),pt(K,-H),pt(B),pt(K,H),pt(j,r),pt(A,r)]),pt(A),pt(B),2*r

def boundaries(src,start,tip,span):
 # Search both sides of the entire arrow for a collinear boundary in a flat field.
 u=tip-start;L=np.linalg.norm(u);u=u/L
 if np.max(abs(u))<.9997 or span>38:return '',[]
 n=u[::-1]*[-1,1];p=np.arange(3,L-2,.5);d=span/2
 if len(p)<12:return '',[]
 q=np.r_[-d-13:-d-2,d+3:d+14]
 grid=start+p[:,None,None]*u+q[None,:,None]*n
 if (grid.min((0,1))<1).any() or (grid.max((0,1))>np.array(src.shape[1::-1])-1).any():return '',[]
 rgb=sample(src,grid.reshape(-1,2)).reshape(len(p),-1,3).astype(float)
 base=np.percentile(rgb,85,axis=0)
 if base.min()<208:return '',[]
 c=(base-rgb).max(2)
 ok=(np.percentile(c,12,axis=1)>22)&(np.std(rgb,axis=1).mean(1)<16)
 edges=np.diff(np.r_[0,ok,0]);parts=[];positions=[]
 for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
  if not 2<=b-a<=7 or a<3 or b>len(p)-3:continue
  weights=c[a:b].mean(1);j=a+weights.argmax();t=np.average(p[a:b],weights=weights)
  pigment=np.median(rgb[j],0)
  if np.mean(abs(rgb[j,:10].mean(0)-rgb[j,-10:].mean(0)))>13:continue
  w=np.clip(weights.sum()*.5/(weights.max()*1.35),.72,2.4)
  center=start+t*u;positions.append(center.round(2).tolist())
  line=f'M{xy(center-n*(d+3))} L{xy(center+n*(d+3))}'
  parts.append(f'<path d="{line}" stroke="{col(np.median(base,0))}" stroke-width="{w+1.6:.2f}"/><path data-role="underpass" d="{line}" stroke="{col(pigment-(np.median(base,0)-pigment)*.42)}" stroke-width="{w:.2f}"/>')
 return ''.join(parts),positions

def dash_crossings(src,a,b,pts):
 # Follow measured dashes through the crossing, without inventing missing periods.
 u=(b-a)/np.linalg.norm(b-a);v=u[::-1]*[-1,1]
 parts=[]
 for center in pts:
  t=np.arange(-32,32.1,.5)
  probe=center+t[:,None]*v
  if (probe.min(0)<2).any() or (probe.max(0)>np.array(src.shape[1::-1])-2).any():continue
  rgb=sample(src,probe).astype(float)
  near=sample(src,probe+2.5*u).astype(float);far=sample(src,probe-2.5*u).astype(float)
  light=np.mean([near,far],axis=0)
  c=(light-rgb).max(1)
  hit=(c>42)&(abs(t)>2)
  edges=np.diff(np.r_[0,hit,0]);pairs=[(t[i]-.25,t[j-1]+.25) for i,j in zip(np.where(edges==1)[0],np.where(edges==-1)[0]) if j-i>=4]
  if len(pairs)<6:continue
  pairs=pairs[1:-1]
  if len(pairs)<4 or pairs[0][0]>-10 or pairs[-1][1]<10:continue
  if min(np.diff(np.ravel(pairs)))<.45 or np.std([b[0]-a[0] for a,b in zip(pairs,pairs[1:]) if a[0]*b[0]>0])>1.25 or np.percentile(light[hit].min(1),10)<206:continue
  d=f'M{xy(center+pairs[0][0]*v)} L{xy(center+pairs[-1][1]*v)}'
  bg=col(np.median(light[hit],0));ink=col(np.percentile(rgb[hit],25,axis=0))
  arr=xy(np.r_[np.diff(np.ravel(pairs)),12])
  clean=' '.join(f'M{xy(center+t0*v)} L{xy(center+t1*v)}' for t0,t1 in ((pairs[0][0],-1.6),(1.6,pairs[-1][1])))
  parts.append(f'<path d="{clean}" stroke="{bg}" stroke-width="2.9"/><path data-role="dashed-crossing" d="{d}" stroke="{ink}" stroke-width="1.38" stroke-dasharray="{arr}"/>')
 return ''.join(parts)

def arrows(src):
 g=src.min(2);H,W=g.shape
 for cut in [162,104,196]:
  n,labels,stats,_=cv2.connectedComponentsWithStats((g<cut).astype('uint8'))
  for i in np.flatnonzero((stats[:,4]>46)&(stats[:,4]<24000)&(stats[:,2:4].max(1)>=19)&(stats[:,2:4].max(1)<=620)):
   x,y,w,h,area=stats[i]
   if i==0 or min(x,y,W-x-w,H-y-h)<2:continue
   mask=(labels[y:y+h,x:x+w]==i).astype('uint8')
   Y,X=np.where(mask);pts=np.c_[X,Y]+.5
   val,axes=np.linalg.eigh(np.cov(pts.T));u=axes[:,1]
   if val[1]<3*val[0]:continue
   # Infer arrow direction from the distribution of widths along the major axis.
   def frame(u):
    v=np.array([-u[1],u[0]]);p=pts@u;q=pts@v
    a,b=p.min()-.5,p.max()+.5
    return v,p,q,a,b,b-a
   v,p,q,a,b,L=frame(u)
   if np.ptp(q[p<a+L*.5])>np.ptp(q[p>=a+L*.5]):u=-u
   v,p,q,a,b,L=frame(u)
   st=(p<a+L*.48)
   if st.sum()<12:continue
   u=np.linalg.eigh(np.cov(pts[st].T))[1][:,1]*np.sign(u@np.linalg.eigh(np.cov(pts[st].T))[1][:,1])
   v,p,q,a,b,L=frame(u);mid=np.median(q[st]);q=q-mid
   width=st.sum()/(.48*L);span=np.ptp(q)+1
   if not 1.15<width<29 or not 2.05< span/width <10 or span<6 or span>L*.6:continue
   if np.max(abs(q[st]))>width*.72+.75 or abs(q.max()+q.min())>max(1.65,.105*span):continue
   sides=[p[q*sign>span*.34] for sign in [1,-1]]
   if min(map(len,sides))<1:continue
   bases=[np.min(z)-.45 for z in sides];neck=np.mean(bases)
   if abs(bases[1]-bases[0])>max(1.8,.08*span) or not .48*span<b-neck<1.75*span or neck<a+.49*L:continue
   if abs(np.median(q[p>b-(b-neck)*.22]))>max(1.15,span*.08):continue
   def pt(z,t=0):return z*u+(mid+t)*v+[x,y]
   # Estimate symmetric wing flare and compare with the complete foreground silhouette.
   best=0
   for inset in [0,.06,.12,.18]:
    join=neck+(b-neck)*inset
    contour=np.array([pt(a,-width/2),pt(join,-width/2),pt(neck,-span/2),pt(b),pt(neck,span/2),pt(join,width/2),pt(a,width/2)])
    ref=cv2.fillPoly(np.zeros_like(mask),[np.rint(contour-[x+.5,y+.5]).astype('int32')],1)
    iou=(ref&mask).sum()/(ref|mask).sum()
    if iou>best:best=iou;shape=contour
   if best<(.69 if width<5 else .83):continue
   ink=src[y+Y,x+X];color=np.median(ink,0)
   if np.mean(np.percentile(ink,70,axis=0)-np.percentile(ink,15,axis=0))>52:continue
   edge=cv2.dilate(mask,np.ones((5,5),np.uint8))>0
   bg=src[y:y+h,x:x+w][edge&(mask==0)]
   if not len(bg) or np.median(bg.min(1))<204:continue
   # Erase only a narrow fringe around the matched silhouette, not its bounding rectangle.
   color=np.percentile(ink,30,axis=0)
   shape,start,tip,width=fit_arrow(src,x,y,w,h,u,v,a,b,mid,neck,span,width,color,np.percentile(bg,80,axis=0))
   d=polygon(shape)
   s=f'<path d="{d}" fill="none" stroke="{col(np.percentile(bg,80,axis=0))}" stroke-width="{max(2.5,min(6,width*.28)):.2f}" stroke-linejoin="round"/><path data-role="arrow" d="{d}" fill="{col(color)}"/>'
   if width>=6 and L>55:
    # Recover an existing longitudinal ramp only when supported across the full shaft.
    t=np.linspace(.035,.965,15)
    probes=start+(tip-start)*t[:,None]
    ramp=np.median(np.stack([sample(src,probes+offset*v*width) for offset in (-.21,0,.21)]),0)
    slope,bias=np.polyfit(t,ramp,1)
    if np.mean(abs(slope))>14 and abs(ramp-(bias+t[:,None]*slope)).mean()<9:
     gid=f'network_ramp_{x}_{y}'
     defs=f'<defs><linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{start[0]:.2f}" y1="{start[1]:.2f}" x2="{tip[0]:.2f}" y2="{tip[1]:.2f}">'
     for ix in (0,4,8,11,14):defs+=f'<stop offset="{t[ix]:.3f}" stop-color="{col(ramp[ix])}"/>'
     s=defs+'</linearGradient></defs>'+s.replace(f'fill="{col(color)}"',f'fill="url(#{gid})"')
   extra,pts=boundaries(src,start,tip,span)
   s=s.replace('<path data-role="arrow"',extra+'<path data-role="arrow"')
   yield s,dict(kind='arrow',boundaries=pts,ramp='linearGradient' in s,tail=start.round(2).tolist(),tip=tip.round(2).tolist(),iou=round(float(best),3),width=round(float(width),2))
def tracks(src):
 # Detect narrow ridges by their contrast on both sides, then follow the full support.
 g=src.min(2);bg=cv2.morphologyEx(g,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(9,9)))
 edge=((bg.astype(float)-g>51)&(g<181)).astype('uint8')
 segments=cv2.HoughLinesP(edge,1,np.pi/720,26,minLineLength=33,maxLineGap=4)
 if segments is None:return []
 candidates=[]
 lines=segments.reshape(-1,4)
 for x,y,X,Y in sorted(lines,key=lambda s:-np.linalg.norm(s[:2]-s[2:]))[:240]:
  d=np.array([X-x,Y-y]);L=np.linalg.norm(d);d=d/L;n=np.array([-d[1],d[0]])
  p=np.array([x,y])+.5
  u=np.arange(-45,int(L)+46);band=np.arange(-5,5.1,.5)
  a=p+u[:,None]*d
  pix=sample(src,(a[:,None]+band[None,:,None]*n).reshape(-1,2)).reshape(len(u),-1,3).astype(float)
  light=np.minimum(pix[:,0].min(1),pix[:,-1].min(1))
  weights=np.maximum(0,light[:,None]-pix.min(2)-24)
  weights[:,abs(band)>3.5]=0
  offsets=(weights@band)/np.maximum(1,weights.sum(1))
  good=(weights.max(1)>30)&(abs(offsets)<2.3)&(light>155)
  valid=good&(u>=0)&(u<=L)
  if valid.sum()<.69*L:continue
  for j in range(2):
   fit=np.polyfit(u[valid],offsets[valid],1)
   valid=good&(abs(offsets-np.polyval(fit,u))<.61)
  if valid.sum()<29:continue
  q=a+np.polyval(fit,u)[:,None]*n
  colors=sample(src,q).astype(float)
  tone=np.median(colors[valid],0)
  if tone.min()>160:continue
  support=valid&(abs(colors-tone).mean(1)<42)
  # A dash rhythm creates repeated gaps and must never be bridged.
  if support.sum()<28:continue
  runs=np.split(np.where(support)[0],np.flatnonzero(np.diff(np.where(support)[0])>7)+1)
  for seq in runs:
   if len(seq)<30:continue
   i,j=seq[0],seq[-1]
   if len(seq)<.80*(j-i) or np.sum(np.diff(seq)>2)>max(3,len(seq)/45):continue
   pts=q[i:j+1]
   if (pts.min(0)<2).any() or (pts.max(0)>np.array(src.shape[1::-1])-2).any():continue
   if (colors[i:j+1].min(1)>198).sum()>2:continue
   thick=weights[seq].sum(1)*.5/weights[seq].max(1)
   width=np.median(thick)
   if width>4 or np.std(thick)>width*.35:continue
   candidates.append((pts[0],pts[-1],np.percentile(colors[seq],25,axis=0),float(width)))
 unique=[]
 for a,b,c,w in sorted(candidates,key=lambda z:-np.linalg.norm(z[0]-z[1])):
  if any(max(abs((a-o)@v),abs((b-o)@v))<2.4 and np.linalg.norm((a+b-p-q)/2)<(np.linalg.norm(p-q)+np.linalg.norm(a-b))/2 for p,q,_,_,o,v in unique):continue
  v=b-a;unique.append((a,b,c,w,a,v[::-1]*[-1,1]/np.linalg.norm(v)))
 return [s[:4] for s in unique]
def stitch(paths,src):
 # Join opposite half-edges only with continuous source ink and matching tangents.
 while True:
  options=[]
  for i,(a,b,c,w) in enumerate(paths):
   d=(b-a)/np.linalg.norm(b-a)
   for j,(p,q,m,t) in enumerate(paths[:i]):
    if abs(c-m).mean()>21 or abs(w-t)>.65:continue
    v=(q-p)/np.linalg.norm(q-p)
    if abs(d@v)<.999:continue
    for o,A in [(a,b),(b,a)]:
     for r,B in [(p,q),(q,p)]:
      gap=np.linalg.norm(o-r)
      if not 1<gap<23 or (A-o)@(B-r)>0:continue
      u=(B-A)/np.linalg.norm(B-A);n=u[::-1]*[-1,1]
      if max(abs((o-A)@n),abs((r-A)@n))>.68:continue
      rgb=sample(src,np.linspace(o,r,max(5,int(2*gap)))).astype(float)
      if rgb.min(1).max()>185 or (abs(rgb-c).mean(1)<39).mean()<.34:continue
      options.append((gap,i,j,A,B,(c+m)/2,(w+t)/2))
  if not options:return paths
  _,i,j,a,b,c,w=min(options,key=lambda q:q[0])
  paths=[v for k,v in enumerate(paths) if k not in (i,j)]+[(a,b,c,w)]
def transverse(src,a,b,c,w):
 d=(b-a)/np.linalg.norm(b-a);n=d[::-1]*[-1,1]
 if abs(d).max()<.999:return []
 u=np.arange(8,np.linalg.norm(b-a)-8)
 bank=np.arange(-30,31)
 mid=a+u[:,None]*d
 rgb=sample(src,(mid[:,None]+bank[None,:,None]*n).reshape(-1,2)).reshape(len(mid),-1,3).astype(float)
 ink=rgb.min(2)<179
 out=[]
 for k,row in enumerate(ink):
  if not .23<row.mean()<.86:continue
  starts=np.flatnonzero(np.diff(np.r_[0,row])==1)
  if len(starts)<5 or starts[1]>28 or starts[-2]<32:continue
  step=np.diff(starts);period=np.median(step)
  if not 4<=period<=14 or np.mean(abs(step-period)<=1.5)<.58:continue
  m=row&(abs(bank)>4)
  if not m.any() or abs(np.median(rgb[k,m],0)-c).mean()<30:continue
  if abs(rgb[k,30]-c).mean()>43:continue
  if out and np.linalg.norm(mid[k]-out[-1])<3:continue
  out.append(mid[k])
 return out

def traced(src,old):
 paths=stitch(tracks(src),src);links=[];changes=set();order=[]
 for i,(a,b,c,w) in enumerate(paths):
  N=int(np.linalg.norm(a-b));q=np.linspace(a,b,N);target=sample(src,q).astype(float);before=sample(old,q).astype(float)
  residual=abs(before-target).mean(1)
  if min(*a,*b,*(np.array(src.shape[1::-1])-a),*(np.array(src.shape[1::-1])-b))>8 and np.sum((residual>38)&(before.min(1)>target.min(1)+30))>=4:changes.add(i)
  for j,(p,r,m,t) in enumerate(paths[:i]):
   M=np.stack([b-a,p-r],1)
   if abs(np.linalg.det(M))<.32*N*np.linalg.norm(p-r):continue
   s,z=np.linalg.solve(M,p-a)
   if min(s,1-s,z,1-z)<.085:continue
   cross=a+(b-a)*s
   # Preserve markers, dots, and interruptions at the intersection.
   theta=np.linspace(0,2*np.pi,40,endpoint=False)
   circle=cross+np.c_[np.sin(theta),np.cos(theta)]*(max(w,t)+3.4)
   if np.mean(sample(src,circle).min(1)<170)>.68:continue
   pix=sample(src,cross[None,:])[0].astype(float)
   if min(abs(pix-c).mean(),abs(pix-m).mean())>48:continue
   front=i if abs(pix-c).mean()<abs(pix-m).mean() else j
   links.append((i,j,front,cross))
 # Keep both through strokes as independent paths. Never add a junction node.
 seen=set()
 def path(i,scale=1):
  a,b,c,w=paths[i]
  return f'<path data-role="route" d="M{xy(a)} L{xy(b)}" fill="none" stroke="{col(c)}" stroke-width="{w*scale:.2f}" stroke-linecap="round"/>'
 for i,j,front,cross in links:
  group={i,j}
  if group&seen:continue
  while True:
   new=group|{k for h,l,_,_ in links if h in group or l in group for k in (h,l)}
   if new==group:break
   group=new
  seen.update(group)
  if len(group)>10:continue
  local=[v for v in links if v[0] in group]
  layers=sorted(group,key=lambda k:sum(k==f for _,_,f,_ in local))
  yield ''.join(path(k) for k in layers),dict(kind='cross',points=[v[3].round(2).tolist() for v in local],routes=len(group))
 for i,(a,b,c,w) in enumerate(paths):
  if i in seen:continue
  pts=transverse(src,a,b,c,w)
  if pts:
   seen.add(i)
   extra=dash_crossings(src,a,b,pts)
   if not extra:continue
   yield extra+path(i,.83),dict(kind='overpass',dashes=extra.count('dashed-crossing'),points=[q.round(2).tolist() for q in pts],routes=1)
 for i in sorted(changes-seen):
  a,b,c,w=paths[i];yield path(i),dict(kind='route',tail=a.round(2).tolist(),tip=b.round(2).tolist())
def run10(f,prev,d):
 d.mkdir(exist_ok=True,parents=True)
 src=cv2.imread(str(f/'original.png'))[:,:,::-1].copy();H,W=src.shape[:2]
 s=prev.read_text();old=render(s,src)
 # Preserve all V9 overlays and forbid new paths on their visible footprints.
 pos=s.find('<g id="line9_')
 if pos<0:pos=s.rindex('</svg>')
 protect=np.zeros((H,W),bool)
 if pos<s.rindex('</svg>'):
  plain=render(s[:pos]+'</svg>',src)
  protect=cv2.dilate((plain!=old).any(2).astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
 items=[];reports=[];accepted=[]
 def build():return s[:pos]+''.join(items)+s[pos:]
 proposals=sorted(arrows(src),key=lambda r:-r[1]['iou'])+list(traced(src,old))
 for part,m in proposals[:140]:
  if m['kind']=='arrow' and any(np.linalg.norm(np.subtract(t,m['tip']))<5 for t in accepted):continue
  xyarr=np.array([float(x) for path in re.findall(r' d="([^"]+)"',part) for x in re.findall(r'-?\d+(?:\.\d+)?',path)]).reshape(-1,2)
  x,y=np.maximum(0,np.floor(xyarr.min(0)-5).astype(int));X,Y=np.minimum([W,H],np.ceil(xyarr.max(0)+5).astype(int))
  sl=np.s_[y:Y,x:X];a=src[sl];b=old[sl]
  # Evaluate the exact SVG footprint against the unmodified output.
  head=f'<svg xmlns="http://www.w3.org/2000/svg" width="{X-x}" height="{Y-y}" viewBox="{x} {y} {X-x} {Y-y}">'
  def layer(bg):return render(head+f'<rect x="{x}" y="{y}" width="{X-x}" height="{Y-y}" fill="{bg}"/>'+part+'</svg>',a)
  black=layer('black');white=layer('white');alpha=1-(white[:,:,0].astype(float)-black[:,:,0])/255
  mask=alpha>.035
  if not mask.any() or protect[sl][mask].any():continue
  trial=np.clip(black+(1-alpha[:,:,None])*b,0,255)
  delta=float((diff(a,trial)-diff(a,b))[mask].mean())
  loss=int(((a.min(2)<120)&(b.min(2)<151)&(cv2.erode(trial.min(2),np.ones((3,3),'uint8'))>179)).sum())
  ok=loss==0 and delta<{'arrow':4 if m.get('width',0)>8 else 6,'route':-1.4,'cross':7,'overpass':7}[m['kind']]
  reports.append(dict(**m,delta=round(delta,3),lost=loss,accepted=ok))
  if not ok:continue
  protect[sl]|=mask
  if m['kind']=='arrow':accepted.append(m['tip'])
  items.append(f'<g id="network10_{len(items)}">'+part+'</g>')
 out=build();im=render(out,src) if items else old
 root=ET.fromstring(out);ids=[e.get('id') for e in root.iter() if e.get('id')]
 assert len(ids)==len(set(ids)) and '<image' not in out
 assert s==out.replace(''.join(items),'',1) if items else s==out
 assert not ((src.min(2)<120)&(old.min(2)<151)&(cv2.erode(im.min(2),np.ones((3,3),'uint8'))>181)).any()
 report=dict(accepted=len(items),before=float(diff(src,old).mean()),after=float(diff(src,im).mean()),changed=int((im!=old).any(2).sum()),objects=reports)
 (d/'stats.json').write_text(json.dumps(report,indent=1));(d/'v10.svg').write_text(out)
 print(d,report['changed'],[(o['kind'],o['delta'],o['lost'],o['accepted']) for o in reports][:12],flush=True)
