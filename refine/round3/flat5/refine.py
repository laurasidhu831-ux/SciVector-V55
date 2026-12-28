import sys,re,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flat4.apply import *
from scipy.ndimage import map_coordinates

def taper(s,src):
 gray=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY).astype('f')
 records=[]
 def draw(m):
  orig=m[0]
  name,d,c,w=m.groups()
  w=float(w)
  if not .65<=w<=2.3 or not re.fullmatch(r'M[-0-9. ]+[lc][-0-9. ]+',d):return orig
  co=np.array(re.findall(r'-?(?:\d*\.)?\d+',d),float)
  start=co[:2];t=co[-2:];length=np.linalg.norm(t)
  ink=np.array(list(bytes.fromhex(c)))
  if not 5<length<28 or not 86<ink.mean()<193 or ink[0]-ink[1]<6 or ink[0]-ink[1]>105:return orig
  t/=length;n=np.array([-t[1],t[0]])
  def get(p):return map_coordinates(gray,(p-.5)[...,::-1].T,order=1,mode='nearest').T
  def trace(z,previous):
   grid=np.arange(-.9,.91,.3)+previous
   points=start+z*t+grid[:,None]*n
   mid=get(points);a=get(points+1.9*n);b=get(points-1.9*n)
   score=(a+b)*.5-mid-8*abs(grid-previous)-1.5*abs(grid)
   i=np.argmax(score)
   return grid[i],score[i],mid[i],min(a[i],b[i])
  N=round(length);step=length/N
  center=N//2
  pts={center:0.}
  for direction in [1,-1]:
   last=0
   for j in range(center+direction,N+15 if direction>0 else -15,direction):
    pos,score,mid,side=trace(step*j,last)
    outside=j<0 or j>N
    if outside and (score<6 or mid<ink.mean()-72 or side<mid-22 or abs(pos)>5):break
    last=pos if outside else np.clip(pos,-.84,.84)
    pts[j]=last
  if len(pts)<=N+3:return orig
  dist=np.array(sorted(pts))*step
  offset=gaussian_filter1d([pts[k] for k in sorted(pts)],1.15)
  q=start+dist[:,None]*t+offset[:,None]*n
  if np.mean((get(q+1.7*n)+get(q-1.7*n))/2-get(q))<11:return orig
  u=np.linspace(0,1,len(q));A=np.array([(1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3]).T
  controls=np.linalg.lstsq(A,q,rcond=None)[0]
  if np.linalg.norm(A@controls-q,axis=1).max()>.98:return orig
  width=w*.48*(.24+.76*np.minimum(1,np.minimum(u,1-u)*4.2))
  def point(v):return '%.2f %.2f'%tuple(v)
  def edge(side):
   p=np.linalg.lstsq(A,q+side*width[:,None]*n,rcond=None)[0][::side]
   p[0]=controls[0 if side==1 else -1];p[-1]=controls[-1 if side==1 else 0]
   return point(p[0])+'C'+' '.join(map(point,p[1:]))
  color=col(ink*.65+np.median(src[np.clip(q[:,1].astype(int),0,len(src)-1),np.clip(q[:,0].astype(int),0,src.shape[1]-1)],axis=0)*.35)
  new=f'<path id="{name}" d="M{edge(1)}L{edge(-1)}Z" fill="{color}"/>'
  records.append((orig,new,q))
  return new
 return re.sub(r'<path id="(Stroke_\d+)" d="([^"]+)" fill="none" stroke="#(......)" stroke-width="([.\d]+)"[^>]*/>',draw,s),records

def flat(s):
 def change(m):
  tag,body,end=m.groups()
  if 'gradientUnits="userSpaceOnUse"' not in tag or 'stop-opacity' in body:return m[0]
  colors=re.findall('stop-color="#([0-9a-fA-F]{6})"',body)
  if len(colors)<2:return m[0]
  rgb=np.array([list(bytes.fromhex(c)) for c in colors],float)
  if np.mean(rgb[:,0]-rgb[:,1])<10 or np.mean(rgb[:,2]-rgb[:,0])>20:return m[0]
  if np.mean(rgb[:,2]-rgb[:,1])<-10 or rgb.mean()<122:return m[0]
  if 'radial' in tag and 'gradientTransform' not in tag and np.ptp(rgb,axis=0).max()>65:return m[0]
  span=np.ptp(rgb,axis=0).max()
  if span>132 or rgb.mean()<92:return m[0]
  if span<78 or rgb.mean()>150 and span<108:
   color=col(rgb.mean(0))
   return tag+f'<stop stop-color="{color}"/><stop offset="1" stop-color="{color}"/>'+end
  return tag+''.join(f'<stop offset="{u}" stop-color="{col(c)}"/>' for c,us in [(rgb[0]*.72+rgb.mean(0)*.28,(0,.52)),(rgb[-1]*.72+rgb.mean(0)*.28,(.52,1))] for u in us)+end
 return re.sub(r'(<(?:linear|radial)Gradient [^>]*>)(.*?)(</(?:linear|radial)Gradient>)',change,s)
def run5(f,prev,d):
 d.mkdir(parents=True,exist_ok=True)
 src=cv2.imread(str(f/'original.png'))[:,:,::-1].copy()
 old=prev.read_text();before=render(old,src)
 s=flat(old);base=render(s,src)
 # Restore original gradient definitions covering protected centerlines.
 bad=lost(src,before,base)
 if bad.any():
  yy,xx=np.where(bad)
  defs={m[1]:m[0] for m in re.finditer(r'<(?:linear|radial)Gradient id="([^"]+)".*?</(?:linear|radial)Gradient>',old)}
  # Localize affected paint servers via a diagnostic render, including antialiased boundaries.
  pattern=r'<(?:linear|radial)Gradient id="([^"]+)".*?</(?:linear|radial)Gradient>'
  names=[m[1] for m in re.finditer(pattern,s) if m[0]!=defs[m[1]]]
  lookup={k:i for i,k in enumerate(names)}
  def encode(m):
   if m[1] not in lookup:return m[0]
   color='#%06x'%((lookup[m[1]]+1)*125779%16777216)
   return re.sub(r'stop-color="[^"]+"','stop-color="'+color+'"',m[0])
  coded=render(re.sub(pattern,encode,s),src)
  pixels=coded[cv2.dilate(bad.astype("uint8"),np.ones((11,11),"uint8"))>0].astype(np.int64)
  indices=(((pixels[:,0]*256+pixels[:,1])*256+pixels[:,2])*pow(125779,-1,16777216))%16777216-1
  def restore(m):
   return defs[m[1]] if lookup.get(m[1],-2) in indices else m[0]
  s=re.sub(r'<(?:linear|radial)Gradient id="([^"]+)".*?</(?:linear|radial)Gradient>',restore,s)
  base=render(s,src)
  if lost(src,before,base).any():s=old;base=before
 out,rec=taper(s,src);after=render(out,src)
 delta=diff(src,after)-diff(src,base);bad=lost(src,before,after)
 keep=[]
 for a,b,q in rec:
  x,y=np.maximum(0,np.floor(q.min(0)-2)).astype(int);X,Y=np.ceil(q.max(0)+3).astype(int)
  if bad[y:Y,x:X].any() or delta[y:Y,x:X].sum()>len(q)*3:out=out.replace(b,a)
  else:keep.append(a.split('"')[1])
 after=render(out,src)
 assert not lost(src,before,after).any() and '<image' not in out
 from flat5.bridge import finish
 out,after,joins=finish(src,before,out,after)
 ET.fromstring(out)
 stats=dict(joins=joins,mae=float(diff(src,after).mean()),ssim=structural_similarity(src,after,channel_axis=2),paths=out.count('<path'),size=len(out.encode()),curves=keep,changed=int(np.any(before!=after,2).sum()))
 print(f,stats,flush=True)
 (d/'refined.svg').write_text(out);(d/'stats.json').write_text(json.dumps(stats))
