from pathlib import Path
import numpy as np,cv2,re,sys,json,xml.etree.ElementTree as ET
from skimage.morphology import skeletonize
from skimage.metrics import structural_similarity
from clean import render,col,diff,lost
from scipy.ndimage import gaussian_filter1d

def simplify(s,bad=None):
 count=[0,0]
 def step(m):
  tag=m[1]; body=m[2]
  if 'stop-opacity' in body or 'gradientUnits="userSpaceOnUse"' not in tag:return m[0]
  if bad is not None:
   coords=re.findall(r' (?:x1|y1|cx|cy)="([0-9.]+)"',tag)
   if len(coords)!=2:return m[0]
   x,y=map(float,coords)
   if ((bad[0]-y)**2+(bad[1]-x)**2<65**2).any():return m[0]
  stops=re.findall('<stop [^>]*>',body)
  if len(stops)<2 or any(not re.search('stop-color="#([0-9a-fA-F]{6})"',q) for q in stops):return m[0]
  rgb=np.array([list(bytes.fromhex(re.search('stop-color="#(......)"',q)[1])) for q in stops],float)
  t=[float(re.search('offset="([^"]+)"',q)[1]) if 'offset=' in q else 0 for q in stops]
  span=rgb.ptp(axis=0).max() if hasattr(rgb,'ptp') else np.ptp(rgb,axis=0).max()
  warm=rgb[:,0].mean()-rgb[:,1].mean()>32
  if 'radial' in tag and span>55 and ('gradientTransform' not in tag or not warm):return m[0]
  if min(rgb@np.array([.299,.587,.114]))<151 and not warm:return m[0]
  n=1 if span<46 else 2 if span<100 else 3
  count[int(n>1)]+=1
  parts=[]
  for i in range(n):
   color=col([np.interp((i+.5)/n,t,c) for c in rgb.T])
   for x in [i/n,(i+1)/n]:parts.append(f'<stop offset="{x:.4f}" stop-color="{color}"/>')
  return tag+''.join(parts)+m[3]
 return re.sub(r'(<(?:linear|radial)Gradient [^>]*>)(.*?)(</(?:linear|radial)Gradient>)',step,s),count

def ridges(src,base,red=False):
 r,g,b=src.astype('f').transpose(2,0,1)
 depth=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
 mask=((r-g>41)&(r-b>18)&(depth>17)&(g<186)&(r>110)).astype('uint8')
 if red:mask=((r>140)&(r-g>110)&(r-b>80)&(g<84)).astype("uint8")
 else:mask[g<84]=0
 sk=skeletonize(mask>0).astype('uint8')
 sk[cv2.filter2D(sk,-1,np.ones((3,3),'uint8'))>3]=0
 dt=cv2.distanceTransform(mask,cv2.DIST_L2,5)
 items=[]
 for c in cv2.findContours(sk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
  pts=c[:,0,:]
  if len(pts)<14:continue
  a=np.argmax(np.linalg.norm(pts-pts[0],axis=1));pts=np.roll(pts,-a,axis=0)
  pts=pts[:1+np.argmax(np.linalg.norm(pts-pts[0],axis=1))]
  if len(pts)<9 or len(pts)>1.45*np.linalg.norm(pts[-1]-pts[0]):continue
  x,y=pts.T
  colors=src[y,x].astype(float)
  if np.std(colors,0).max()>38 or np.median(dt[y,x])>(5 if red else 3.6):continue
  color=np.percentile(colors,32,axis=0)
  q=gaussian_filter1d(pts.astype(float)+.5,1.5,axis=0,mode='nearest')
  normal=np.gradient(q,axis=0)[:,::-1]*[-1,1]
  width=np.clip(gaussian_filter1d(dt[y,x],2)*.75,.68,2.0)
  width*=np.clip(np.minimum(np.arange(len(x)),np.arange(len(x))[::-1])/3,.06,1)
  offset=normal*width[:,None]/np.maximum(.1,np.linalg.norm(normal,axis=1)[:,None])
  def xy(v):return '%.2f %.2f'%tuple(v)
  def curve(q):
   a=cv2.approxPolyDP(q.astype('f'),.36,False)[:,0]
   return 'L'+xy(a[0])+''.join('Q'+xy(u)+' '+xy((u+v)/2) for u,v in zip(a[1:-1],a[2:]))+'L'+xy(a[-1])
  d='M'+curve(q+offset)[1:]+curve((q-offset)[::-1])+'Z'
  items.append((f'<path fill="{col(color)}" d="{d}"/>',y,x))
 return items

def run(f,d):
 d.mkdir(exist_ok=True,parents=True)
 src=cv2.imread(str(f/'original.png'))[:,:,::-1].copy()
 old=(f/'new.svg').read_text();before=render(old,src)
 s,counts=simplify(old);base=render(s,src)
 bad=lost(src,before,base)
 if bad.any():
  s,counts=simplify(old,np.where(bad));base=render(s,src)
 items=ridges(src,base)+ridges(src,base,True)
 def add(items):return s.replace('</svg>','<g id="flat4_ridges">'+''.join(it[0] for it in items)+'</g></svg>')
 trial=render(add(items),src)
 delta=diff(src,base)-diff(src,trial)
 lost_mask=cv2.dilate(lost(src,before,trial).astype("uint8"),np.ones((9,9),"uint8"))
 keep=[it for it in items if delta[it[1],it[2]].mean()>1.2 and not lost_mask[it[1],it[2]].any()]
 out=add(keep);after=render(out,src)
 if lost(src,before,after).any():
  s=old;counts=[0,0];out=add(keep);after=render(out,src)
 ET.fromstring(out);assert '<image' not in out
 def metric(a,s):return dict(mae=float(diff(src,a).mean()),ssim=structural_similarity(src,a,channel_axis=2),size=len(s.encode()),paths=s.count('<path'))
 info=dict(old=metric(before,old),flat=metric(after,out),solid_banded=counts,lines=len(keep),thin_loss=int(lost(src,before,after).sum()))
 print(f,info,flush=True)
 (d/'flat.svg').write_text(out);(d/'stats.json').write_text(json.dumps(info,indent=2))
