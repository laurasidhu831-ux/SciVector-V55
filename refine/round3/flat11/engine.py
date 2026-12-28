from flat11.trace import *
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d
import xml.etree.ElementTree as ET
def path(pts):
 d=np.gradient(pts,axis=0)/3
 return 'M'+xy(pts[0])+''.join('C'+xy(p+u)+' '+xy(q-v)+' '+xy(q) for p,q,u,v in zip(pts,pts[1:],d,d[1:]))
def candidate(src,old,r,name):
 pts=r['pts'];w=np.median(r['sizes'][:5]);L=r['L'];W=r['W'];t=r['tip'];n=len(pts);direction=r['direction']
 if n<4 or len(r['gaps'])>1 or r['route']<.54 or r['prob']<.94 or w>W*.63:return
 if np.std(r['sizes'])>w*.31 or np.ptp(r['sizes'][:3])>w*.5:return
 power=r['power'];bg=r['bgs'];tone=r['tone']
 # Require a coherent arrow shaft and a monotone fading end or a clearly curved path.
 fade=power[-1]<.48 and np.median(power[:2])-power[-1]>.27 and np.max(np.diff(power))<.25
 if not fade and (r['curve']<.56*w or n<10):return
 if r['span']<L*2.1 or np.linalg.norm(pts[0]-t)>2.4*L:return
 if (pts.min(0)<4).any() or (pts.max(0)>np.array(src.shape[1::-1])-4).any():return
 if np.ptp(tone)>45 and np.median(np.linalg.norm(r['colors'][:2]-tone,axis=1))>92:return
 # Smooth in arc length. Occluded points carry no direct fitting weight.
 start=t+direction*L
 points=np.vstack([start,pts]);s=np.r_[0,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
 knots=np.linspace(0,s[-1],max(5,min(50,n//2+3)))
 spline=[UnivariateSpline(s,q,k=3,s=len(s)*(.055*w)**2) for q in points.T]
 mid=np.stack([f(knots) for f in spline],1)
 tangent=np.gradient(mid,axis=0);tangent/=np.linalg.norm(tangent,axis=1)[:,None];norm=tangent[:,::-1]*[-1,1]
 bend=(tangent[1:]*tangent[:-1]).sum(1)
 if bend.min()<.68:return
 idx=np.linspace(0,s[-1],min(2000,int(s[-1]*1.5)))
 center=np.stack([f(idx) for f in spline],1)
 if np.max(abs((mid[0]-t)@ortho(direction)))>w*.4:return
 chain=path(mid)
 if not fade:
  if n<14 or np.median(power)<.68 or w<2.2:return
  # Avoid replacing background or a crossing foreground. Render a continuous path
  # beneath a vector mask for the portions obscured by a different pigment.
  core=np.median(r['colors'],0);pix=sample(src,center).astype(float)
  dist=np.linalg.norm(pix-core,axis=1);occ=dist>max(60,np.std(r['colors'],0).mean()*3.6)
  if occ.mean()>.1 or not occ.any():return
  edges=np.diff(np.r_[0,occ,0]);holes=[]
  for l,h in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
   if h-l<2:continue
   if l<5 or h>=len(center)-4:continue
   a=center[l];b=center[h-1];v=unit(b-a)
   if np.linalg.norm(b-a)>w*2.8:return
   u=ortho(v)
   # Estimate the actual occluder direction from both banks.
   crosscolor=np.median(pix[l:h],0);banks=[]
   for sign in [-1,1]:
    q=(a+b)/2+u*sign*w*.63+v*np.linspace(-2*w,2*w,61)[:,None]
    ok=np.linalg.norm(sample(src,q).astype(float)-crosscolor,axis=1)<56
    if ok.sum()>4:banks.append(np.mean(q[ok],0))
   if len(banks)!=2:continue
   axis=unit(banks[1]-banks[0]);normal=ortho(axis)
   extent=abs(normal@(b-a))/2+1.6
   holes.append('M'+'L'.join(xy((a+b)/2+axis*i*2.1*w+normal*j*extent) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)])+'Z')
  if not holes:return
  H,X=src.shape[:2]
  mask=f'<defs><clipPath id="{name}_oc"><path clip-rule="evenodd" d="M0 0H{X}V{H}H0Z'+''.join(holes)+'"/></clipPath></defs>'
  # Keep the paper and painted outlines. Fit the centre pigment to the existing flat palette.
  flat=sample(old,center)
  match=np.linalg.norm(flat.astype(float)-core,axis=1)<38
  if match.mean()<.86:return
  core=np.median(flat[match],0)
  if not np.isfinite(core).all():return
  s=mask+f'<path data-role="under-curve" clip-path="url(#{name}_oc)" d="{chain}" fill="none" stroke="{col(core)}" stroke-width="{w*.42:.2f}" stroke-linecap="butt"/>'
  return s,'underpass',len(holes)
 if len(r['gaps']) or np.median(abs(np.diff(power)))>.34:return
 # Interpolate pigment and background separately. Local colour stops approximate
 # source transparency on uniform paper; avoid washing out underlying objects.
 uniform=np.std(bg,axis=0).mean()<11 and np.max(np.linalg.norm(bg-np.median(bg,0),axis=1))<42
 if not uniform and r['route']<.77:return
 end=mid[-1]+tangent[-1]*min(w,10)*.92
 if not uniform:end=mid[-1]
 q=(end-t);extent=q@q
 spans=(pts-t)@q/extent
 if np.min(np.diff(spans))<.001:return
 lengths=np.interp(knots,s,np.r_[w,r['sizes']])
 lengths=gaussian_filter1d(lengths,.9)
 if uniform:mid[-1]=end
 left=mid+norm*lengths[:,None]/2;right=mid-norm*lengths[:,None]/2
 wing=t+direction*L
 start=wing+ortho(direction)*W/2;stop=wing-ortho(direction)*W/2
 # Recover the shoulder position from the observed shaft direction.
 outline='M'+xy(t)+'L'+xy(start)+'L'+path(left)[1:]+'L'+path(right[::-1])[1:]+'L'+xy(stop)+'Z'
 colors=r['colors'];base=np.median(bg,0)
 if uniform:
  outer=np.concatenate([sample(old,mid+norm*w*side) for side in (-1.46,1.46)])
  outer=outer[np.linalg.norm(outer.astype(float)-base,axis=1)<40]
  if len(outer)<len(mid):return
  base=np.median(outer,0)
 stops=[(0.,tone),(.74*L/np.sqrt(extent),tone)]
 for j in range(n):
  if spans[j]>.95 and uniform:continue
  stops.append((float(spans[j]),colors[j]))
 stops.append((1.,base if uniform else colors[-1]))
 gradient=f'<defs><linearGradient id="{name}_fade" gradientUnits="userSpaceOnUse" x1="{t[0]}" y1="{t[1]}" x2="{end[0]}" y2="{end[1]}">' + ''.join(f'<stop offset="{np.clip(k,0,1):.4f}" stop-color="{col(c)}"/>' for k,c in stops)+'</linearGradient></defs>'
 if uniform:
  # Keep only the central tip geometry from the input when a wing is asymmetric.
  a=t+direction*L*.92
  P=np.arange(-W*.72,W*.72,.25)
  R=np.arange(.68,1.17,.035)
  grid=t+R[:,None,None]*L*direction+P[None,:,None]*ortho(direction)
  obs=sample(src,grid.reshape(-1,2)).reshape(len(R),len(P),3).astype(float)
  z=base-tone
  opacity=(base-obs)@z/(z@z+1)
  for sign in (-1,1):
   ii,jj=np.where((opacity>.42)&(P[None,:]*sign>W*.29))
   if len(ii):
    j=np.argmax(sign*P[jj]-.38*abs(R[ii]-1)*L)
    wingloc=grid[ii[j],jj[j]]+ortho(direction)*sign*.32
    if sign==1:start=wingloc
    else:stop=wingloc
  outline='M'+xy(t)+'L'+xy(start)+'L'+path(left)[1:]+'L'+path(right[::-1])[1:]+'L'+xy(stop)+'Z'
  clear=f'<path d="{outline}" stroke="{col(base)}" stroke-width="{np.clip(w*.8,4.6,8):.2f}" stroke-linejoin="round" fill="{col(base)}"/>'
  clear+=f'<path d="M{xy(end)} L{xy(end+tangent[-1]*min(w*.55,4.5))}" stroke="{col(base)}" stroke-width="{w*1.18:.2f}" stroke-linecap="round"/>'
  # Extend cleanup only across a verified, continuous, weak residual of the same pigment.
  if w>12:
   depth=np.arange(0,2*w,1.)
   strip=end+depth[:,None,None]*tangent[-1]+np.linspace(-.61,.61,25)[None,:,None]*w*norm[-1]
   oldrgb=sample(old,strip.reshape(-1,2)).reshape(len(depth),25,3).astype(float)
   vec=tone-base
   fraction=(oldrgb-base)@vec/(vec@vec+1)
   orth=np.linalg.norm(oldrgb-base-fraction[:,:,None]*vec,axis=2)
   safe=(orth.max(1)<40)&(fraction.max(1)<.61)
   mark=np.median(fraction,axis=1)>.04
   length=np.flatnonzero(mark&np.logical_and.accumulate(safe))
   if len(length)>2:
    extent=end+(length[-1]+min(w*.18,7))*tangent[-1]
    clear+=f'<path d="M{xy(end)} L{xy(extent)}" stroke="{col(base)}" stroke-width="{w*1.22:.2f}"/>'
  paint=f'<path data-role="fading-arrow" d="{outline}" fill="url(#{name}_fade)"/>'
 else:
  clear=''
  paint=f'<path data-role="fading-stem" d="{chain}" fill="none" stroke="url(#{name}_fade)" stroke-width="{w*.92:.2f}"/>'
 return gradient+clear+paint,'fade' if uniform else 'stem',0
def run11(f,prev,d,debug=False):
 d.mkdir(exist_ok=True,parents=True)
 src=cv2.imread(str(f/'original.png' if (f/'original.png').exists() else f/'input.png'))[:,:,::-1].copy();base=prev.read_text()
 old=render(base,src);prior=diff(old,src)
 idx=min([base.find(k) for k in ['<g id="line9_','<g id="network10_','</svg>'] if k in base])
 frozen=render(base[:idx]+'</svg>',src) if idx<base.rindex('</svg>') else old
 protect=cv2.dilate((old!=frozen).any(2).astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
 items=[];report=[];seeds=list(heads(src))
 for prop in seeds[:65]:
  r=follow(src,prop)
  if r is None:continue
  name=f'trace11_{len(items)}'
  v=candidate(src,old,r,name)
  if not v:continue
  chunk,kind,holes=v
  trial=base[:idx]+chunk+base[idx:]
  after=render(trial,src);change=(after!=old).any(2)
  if kind=='underpass' and np.max(diff(old,after))>32:continue
  if not change.any() or protect[change].any():continue
  delta=(diff(after,src)-prior)[change].mean()
  loss=((src.min(2)<116)&(old.min(2)<155)&(cv2.erode(after.min(2),np.ones((3,3),'uint8'))>185)).sum()
  # Do not paint over a neighboring object at the tail, even on a bright paper field.
  tail=r['pts'][-1]
  radius=max(5,round(np.median(r['sizes'])*2.5));x,y=np.rint(tail).astype(int)
  roi=np.s_[max(0,y-radius):y+radius,max(0,x-radius):x+radius]
  conflict=kind=='fade' and np.any((diff(old[roi],after[roi])>70)&(diff(src[roi],after[roi])>65)&(diff(src[roi],old[roi])<42))
  valid=not conflict and loss==0 and delta<{'fade':4.2 if r['curve']>3 and r['power'][-1]<.25 else 2,'stem':-.25,'underpass':4.5}[kind]
  report.append(dict(kind=kind,tip=r['tip'].tolist(),tail=r['pts'][-1].round(1).tolist(),head=r['prob'],tracking=float(r['route']),steps=len(r['pts']),holes=holes,changed=int(change.sum()),delta=round(float(delta),3),lost=int(loss),accepted=bool(valid)))
  if valid or debug:
   items.append(f'<g id="{name}">'+chunk+'</g>');protect|=change
 out=base[:idx]+''.join(items)+base[idx:];final=render(out,src) if items else old
 ids=[e.get('id') for e in ET.fromstring(out).iter() if e.get('id')]
 assert len(ids)==len(set(ids)) and '<image' not in out
 assert out.replace(''.join(items),'',1)==base
 data=dict(proposals=len(seeds),objects=report,changed=int((old!=final).any(2).sum()),before=float(prior.mean()),after=float(diff(final,src).mean()))
 (d/'stats.json').write_text(json.dumps(data,indent=1));(d/'v11.svg').write_text(out)
 print(d,len(seeds),[(a['kind'],a['tip'],a['delta'],a['lost'],a['accepted']) for a in report],flush=True)
