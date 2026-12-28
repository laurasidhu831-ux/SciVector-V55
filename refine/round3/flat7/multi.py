import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flat6.depth import *
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from itertools import product
def at(g,q):
 return map_coordinates(g,[q[...,1]-.5,q[...,0]-.5],order=1,mode='nearest')
def fit(p,u):
 u=u[:,None];M=np.hstack([(1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3])
 return np.linalg.lstsq(M,p,rcond=None)[0]
def hypotheses(g,src):
 # Optical junctions must remain local minima at a scale appropriate to their separation.
 for size in (1,2,4):
  z=cv2.GaussianBlur(g,(0,0),.48*size)
  kernel=np.ones((4*size+1,)*2,'uint8')
  yy,xx=np.where((z<=cv2.erode(z,kernel))&(z<164)&(cv2.dilate(z,kernel)-z>42)&(cv2.blur(z,(9*size,)*2)>133))
  # Exclude junctions surrounded by flat white background or dense dark textures.
  pts=np.stack([xx,yy],1)+.5
  if not len(pts):continue
  pairs=cKDTree(pts).query_pairs(36*size,output_type='ndarray')
  p,q=pts[pairs[:,0]],pts[pairs[:,1]];len0=np.linalg.norm(q-p,axis=1)
  keep=len0>=14*size;p,q=p[keep],q[keep];len0=len0[keep]
  # Screen out dark interiors and boundaries with only one bright side.
  for i in range(0,len(p),2500):
   a,b=p[i:i+2500],q[i:i+2500];t=b-a;n=t[:,::-1]*[-1,1]
   center=a[:,None,:]+t[:,None,:]*np.linspace(.16,.84,7)[None,:,None]
   both=np.minimum(at(g,center+n[:,None,:]*.14),at(g,center-n[:,None,:]*.14))
   keep=(both.mean(1)>161)&(both.min(1)>75)
   if not keep.any():continue
   a,b,t,n,center=a[keep],b[keep],t[keep],n[keep],center[keep]
   profile=at(g,center[:,:,None,:]+n[:,None,None,:]*np.linspace(-.1,.1,11)[None,None,:,None])
   depth=both[keep]-profile.min(2)
   # Require an actual ridge along most of the proposed length, not a sequence of blobs.
   ridges=center+n[:,None,:]*((profile.argmin(2)-5)*.02)[:,:,None]
   ink=sample(src,ridges.reshape(-1,2)).reshape(len(center),7,3)
   chroma=ink-ink.mean(2,keepdims=True)
   keep=(depth.mean(1)>22)&((depth>9).sum(1)>=5)&(profile.min(2).mean(1)>92)&(np.median(np.ptp(ink,axis=2),axis=1)<72)&(np.std(chroma,axis=1).max(1)<22)
   # Low-clutter shoulders on both sides are needed for the V6 light-face style.
   cross=at(g,center[:,:,None,:]+n[:,None,None,:]*np.array([-.39,-.22,.22,.39])[None,None,:,None])
   keep&=(cross.mean((1,2))>177)&((cross<145).mean((1,2))<.25)
   for j in np.flatnonzero(keep):
    yield a[j],b[j]
def localpair(g,src,a0,a3,sign,debug=False):
 L=norm(a3-a0);t=(a3-a0)/L;n=t[::-1]*np.array([-1,1])*sign
 def pt(z,d):return a0+L*(z[...,None]*t+d[...,None]*n)
 u=np.linspace(0,1,33);v=np.linspace(-.105,.105,29)
 grid=pt(u[:,None],v[None,:]);cost=at(g,grid)+abs(v)*142
 off=v[cost.argmin(1)];off[[0,-1]]=0
 co=np.stack([u*(1-u)**2*3,u*u*(1-u)*3],1)
 ctrl=np.linalg.lstsq(co,off,rcond=None)[0]
 center=co@ctrl
 if np.percentile(abs(center-off),80)>.05:return
 A=pt(u,center);a=fit(A,u)
 # Search independent taper ratios and openings along the observed crease.
 z=np.linspace(.12,.62,17);C=np.interp(z,u,center)
 main=at(g,pt(z,C));left=at(g,pt(z,C-.083));right=at(g,pt(z,C+.061))
 if np.mean(np.minimum(left,right)-main)<(4 if L<21 else 13) or np.mean(right)<173:return
 w,end=np.meshgrid(np.linspace(.14,.34,15),np.linspace(.055,.145,11))
 w=w.ravel();end=end.ravel()
 pred=w[:,None]+(end-w)[:,None]*z/.66
 d=C+pred
 lines=at(g,pt(z,d));inside=at(g,pt(z,C+pred*.54));outside=at(g,pt(z,d+.068))
 contrast=inside-lines
 score=np.clip(contrast,-35,65)*.68+np.clip(outside-lines,-35,65)*.32
 score=score.mean(1)-np.std(inside,axis=1)*.33
 score[(end>.77*w)|(inside.min(1)<146)]=-100
 j=score.argmax()
 if debug:print('pair',a0,a3,sign,ctrl,main.mean(),left.mean(),right.mean(),score[j],w[j],end[j],inside[j].mean(),contrast[j].mean())
 if score[j]<13 or (contrast[j]>7).sum()<11 or inside[j].mean()<187:return
 if np.std(sample(src,pt(z,C+pred[j]*.54)),axis=0).max()>25:return
 # The shorter edge is a smooth sidewall, not a second parallel hatch.
 ub=np.linspace(0,1,25);zb=ub*.65+.075
 guess=np.interp(zb,u,center)+w[j]+(end[j]-w[j])*zb/.66
 vr=np.linspace(-.032,.032,11)
 sampled=at(g,pt(zb[:,None],guess[:,None]+vr))
 dd=guess+vr[(sampled+abs(vr)*410).argmin(1)]
 b=fit(pt(zb,dd),ub)
 width=(b[0]-a0)@n
 if not .095*L<width<.42*L:return
 c=np.percentile(sample(src,A[3:-3]),32,axis=0)
 e=np.percentile(sample(src,pt(zb,dd)),32,axis=0)
 quality=score[j]+.2*(np.minimum(left,right)-main).mean()
 return quality,('optical','optical',a,b,t,n,L,width,c,e,'','')
def safe(pair,src,quality):
 _,_,a,b,t,n,L,w,c,e,*_=pair
 q=np.stack([bez(a,z) for z in np.linspace(.04,.96,21)])
 block=sample(src,(q[:,None,:]+np.linspace(-.48,.58,35)[None,:,None]*L*n).reshape(-1,2))
 if (block.mean(1)<148).mean()>.085 or (np.ptp(block,axis=1)>62).mean()>.18:return False
 # Very short structures are antialiased; require strong occlusion at one end.
 if np.min(sample(src,a[[0,3]]).mean(1))>115:return False
 if quality<(19 if L<21 else 24) or norm(c-e)>80 or np.ptp(c)>65 or np.ptp(e)>65:return False
 u=np.linspace(.11,.88,19)
 A=np.stack([bez(a,z) for z in u]);B=np.stack([bez(b,z) for z in u])
 first=sample(src,A);second=sample(src,B)
 center=sample(src,.5*(B+np.stack([bez(a,.075+.65*z) for z in u])))
 bank=sample(src,A-.45*w*n);outer=sample(src,A-w*n)
 # Screen solid outlines, saturated color borders, hatching and white page gutters.
 if min(c.mean(),e.mean())<100 or center.mean()>249 or np.std(center.mean(1))>25:return False
 if np.mean(center.mean(1)-second.mean(1)>10)<.58:return False
 if center.mean()<max(197,bank.mean()+6):return False
 if np.median(bank.mean(1))<158 or np.median(bank.mean(1))>225:return False
 if np.mean(outer.mean(1)>bank.mean(1)+4)<.55:return False
 if np.std(bank.mean(1))>30 or np.std(np.sort(first.mean(1))[1:-1])>38:return False
 rgb=np.stack([np.median(z,0) for z in (first,second,bank,center)])
 if np.ptp(rgb-rgb.mean(1,keepdims=True),axis=0).max()>34:return False
 return True

def paint(pair,src,idx):
 # Resample in a local frame to make the existing V6 brush less sensitive to pixel phase.
 k,j,a,b,t,n,L,w,c,e,_,_=pair
 factor=np.clip(68/L,1,4)
 h,w0=src.shape[:2]
 x,y=np.maximum(0,np.floor(a.mean(0)-L*1.55)).astype(int)
 patch=src[y:min(h,int(y+3.2*L+2)),x:min(w0,int(x+3.2*L+2))]
 patch=cv2.resize(patch,None,fx=factor,fy=factor,interpolation=cv2.INTER_CUBIC)
 # Give the dark edges enough contrast after interpolation.
 c=c*.84+np.min(sample(src,np.stack([bez(a,z) for z in np.linspace(.15,.85,20)])),axis=0)*.16
 e=e*.78+np.min(sample(src,np.stack([bez(b,z) for z in np.linspace(.15,.85,20)])),axis=0)*.22
 scaled=(k,j,(a-[x,y])*factor,(b-[x,y])*factor,t,n,L*factor,w*factor,c,e,'','')
 group=channel(scaled,patch,idx)
 if group:return f'<g transform="translate({x} {y}) scale({1/factor:.9f})">'+group+'</g>'
 return channel(pair,src,idx)
def detect(src,debug=False):
 g=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY).astype('f')
 good=[];proposals=0
 for x,y in hypotheses(g,src):
  proposals+=1
  for a,b in [(x,y),(y,x)]:
   for sign in [1,-1]:
    item=localpair(g,src,a,b,sign,debug)
    if item is None:continue
    confidence,pair=item
    if not safe(pair,src,confidence):continue
    if paint(pair,src,0):good.append((confidence,pair))
 accepted=[]
 for score,pair in sorted(good,key=lambda i:-i[0]):
  if any(norm(pair[2].mean(0)-other[2].mean(0))<.7*max(pair[6],other[6]) for _,other in accepted):continue
  accepted.append((score,pair))
 return proposals,accepted

def accents(pair,src,idx):
 # Dark contact wedges stay on the original end junctions, even at fractional phases.
 a,b,t,n,L,w=pair[2:8]
 result=[]
 for j,anchor in enumerate([a[0],a[-1]]):
  u=t if j==0 else -t
  xx,yy=np.meshgrid(np.arange(max(0,int(anchor[0]-L*.077)),min(src.shape[1],int(anchor[0]+L*.077)+1)),np.arange(max(0,int(anchor[1]-L*.077)),min(src.shape[0],int(anchor[1]+L*.077)+1)))
  q=np.stack([xx.ravel(),yy.ravel()],1)+.5
  pixels=sample(src,q);val=pixels.mean(1)
  subset=q[val<109]
  if not len(subset):continue
  m=subset.mean(0)
  color=col(.78*pixels[val<109].mean(0)+.22*pair[8])
  d=np.clip(L*.042,.84,3)
  # At the seam a dark rim narrows into the longer edge.
  axis=anchor+u*.16*L
  points=[m-u*d*1.12+n*d*.72,m-u*d*.50-n*d*1.15,m+n*d*1.05]
  path='M'+xy(points[0])+'L'+xy(points[1])+'Q'+xy(m+n*d*.04)+' '+xy(axis)+'Q'+xy(m+n*d*.56)+' '+xy(points[2])+'Z'
  result.append(f'<path id="join_{idx}_{j}" fill="{color}" d="{path}"/>')
 return ''.join(result)

def tones(group,src,a,L):
 # Fit a single pigment per visible facet, keeping some of the original stylization.
 from clean import v
 lo=np.maximum(0,np.floor(a.mean(0)-L*1.45)).astype(int)
 x,y=lo;roi=src[y:y+int(3*L+4),x:x+int(3*L+4)].copy()
 h,w=roi.shape[:2]
 colors=re.findall(r'fill="#(......)"',group)
 seq=iter(range(1,len(colors)+1))
 coded=re.sub('fill="#......"',lambda m:'fill="#%06x"'%(next(seq)*1241037%16777216),group)
 svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><g transform="translate({-x} {-y})">{coded}</g></svg>'
 rgb=render(svg,roi).astype(np.int64)
 ids=(((rgb[:,:,0]*256+rgb[:,:,1])*256+rgb[:,:,2])*pow(1241037,-1,16777216))%16777216
 seq=iter(range(1,len(colors)+1))
 def pigment(m):
  i=next(seq);orig=np.array(list(bytes.fromhex(colors[i-1])))
  pixels=roi[ids==i]
  if len(pixels)<4:return m[0]
  target=np.median(pixels,0)
  delta=np.clip(target-orig,-32,32)
  return 'fill="'+col(orig+.65*delta)+'"'
 return re.sub('fill="#......"',pigment,group)

def run7(f,prev,d):
 d.mkdir(exist_ok=True,parents=True)
 src=cv2.imread(str(f/'original.png'))[:,:,::-1].copy()
 s=prev.read_text();before=render(s,src)
 count,found=detect(src)
 frozen=[np.array([float(x),float(y)]) for x,y in re.findall(r'<path id="relief_\d+_bank" fill="[^"]+" d="M([\d.]+) ([\d.]+)',s)]
 log=[];out=s;after=before
 for i,(score,pair) in enumerate(found):
  a,b=pair[2:4];L=pair[6]
  rec={'ends':a[[0,3]].round(2).tolist(),'confidence':round(float(score),2)};log.append(rec)
  if any(min(norm(q-a[0]),norm(q-a[3]))<.56*L for q in frozen):
   rec['action']='preserve';continue
  group=tones(paint(pair,src,'opt'+str(i)),src,a,L)+accents(pair,src,i)
  trial=out.replace('</svg>',group+'</svg>')
  im=render(trial,src)
  rec['lost']=int(lost(src,before,im).sum())
  mask=np.any(im!=after,axis=2)
  if not mask.any():rec['action']='empty';continue
  rec['delta']=float((diff(src,im)-diff(src,after))[mask].mean())
  if rec['lost'] or rec['delta']>10:
   rec['action']='rollback';continue
  rec['action']='added';out=trial;after=im
 root=ET.fromstring(out);ids=[e.get('id') for e in root.iter() if e.get('id')]
 assert len(set(ids))==len(ids) and '<image' not in out and not lost(src,before,after).any()
 stats=dict(mae=float(diff(src,after).mean()),ssim=structural_similarity(src,after,channel_axis=2),size=len(out.encode()),paths=out.count('<path'),candidates=count,changes=log,changed=int(np.any(before!=after,2).sum()),thin_loss=int(lost(src,before,after).sum()))
 (d/'v7.svg').write_text(out);(d/'stats.json').write_text(json.dumps(stats,indent=1));print(d,stats,flush=True)
