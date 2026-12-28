from flat15.instances import *
from flat8.style import idmap,pat
from flat11.engine import path as spline
def protect(src,old,g,s):
 mask=np.zeros(src.shape[:2],'uint8')
 for z in g['edges']+g['strokes']:
  cv2.line(mask,np.rint(z['start']).astype(int),np.rint(z.get('tip',z.get('end'))).astype(int),1,15)
 for z in g['routes']:
  cv2.polylines(mask,[np.array(z['path'],'int32')],False,1,10)
 for z in g['woven']:
  cv2.polylines(mask,[np.array(z['above'],'int32')],False,1,22)
 for z in g['crossings']:
  cv2.circle(mask,np.rint(z['at']).astype(int),18,1,-1)
 idx=re.search(r'<g id="(?:line9_|network10_|trace11_|rel12_|scene13_|apply14_)',s)
 if idx:
  before=render(s[:idx.start()]+'</svg>',src)
  mask|=cv2.dilate((before!=old).any(2).astype('uint8'),np.ones((5,5),'uint8'))
 return mask.astype(bool)
def planes(src,s,old,guard,labels):
 paths,ids=idmap(s,src)
 y,x=np.where(ids>=0);ix=ids[y,x];order=ix.argsort();ix=ix[order];x=x[order];y=y[order]
 gradients={m[1]:m[2] for m in re.finditer(r'<(?:linear|radial)Gradient id="([^"]+)"[^>]*>(.*?)</(?:linear|radial)Gradient>',s)}
 options={};shape_info={};strong=cv2.Canny(src,45,92)>0
 for sl in np.split(np.arange(len(ix)),np.flatnonzero(np.diff(ix))+1):
  if not 48<=len(sl)<=96000:continue
  i=ix[sl[0]];p=paths[i];yy,xx=y[sl],x[sl]
  if guard[yy,xx].any() or strong[yy,xx].mean()>.09:continue
  if min(np.ptp(yy),np.ptp(xx))<6 or len(sl)<.14*np.ptp(yy)*np.ptp(xx):continue
  m=re.search(r'fill="url\(#([^)]+)\)"',p)
  if not m or m[1] not in gradients or 'opacity' in gradients[m[1]]:continue
  rgb=old[yy,xx].astype(float);a=src[yy,xx].astype(float);dev=np.percentile(rgb,96,0)-np.percentile(rgb,4,0)
  if dev.mean()<5 or dev.max()>135 or rgb.mean()<40:continue
  # Fit two to four ordered flat tones to visible lightness, retaining the original gradient geometry.
  stops=re.findall(r'<stop(?: offset="([.\d]+)")? stop-color="#([a-fA-F0-9]{6})"',gradients[m[1]])
  if len(stops)<2:continue
  t=np.array([float(q or 0) for q,c in stops]);c=np.array([list(bytes.fromhex(z)) for _,z in stops],float)
  if np.any(np.diff(t)<=0) or np.linalg.norm(c[0]-c[-1])<10:continue
  u=(c[-1]-c[0]);u/=np.linalg.norm(u)
  if np.min(np.diff(c@u))<-4:continue
  z=np.interp(rgb@u,c@u,t);interval=np.percentile(z,[1,99])
  if interval[1]-interval[0]<.07:continue
  num=int(np.clip(np.ceil(dev.mean()/17),1,4))
  if len(sl)>650 and dev.mean()>8:num=max(2,num)
  if num==1 and len(sl)>260:continue
  if np.ptp(labels[yy,xx])>0 and np.mean(labels[yy,xx]>0)>.15:continue
  cuts=np.linspace(*interval,num+1)[1:-1];bins=np.searchsorted(cuts,z)
  if any((bins==k).sum()<len(sl)*.055 for k in range(num)):continue
  tones=np.stack([np.median(rgb[bins==k],0)*.38+np.median(a[bins==k],0)*.62 for k in range(num)])
  if np.max(np.abs(tones[bins]-rgb).mean(1))>30:continue
  delta=np.abs(a-tones[bins]).mean()-np.abs(a-rgb).mean()
  if delta>1.7 or np.mean(np.abs(a-tones[bins]))>13:continue
  key='paint15_'+str(i);newfill=col(tones[0])
  if num>1:
   newfill=f'url(#{key})'
   bound=np.r_[0,cuts,1];st=''.join(f'<stop offset="{v:.5f}" stop-color="{col(tones[j])}"/>' for j in range(num) for v in bound[j:j+2])
   shape_info[i]=(m[1],key,st)
  options[i]=(p.replace(m[0],f'fill="{newfill}"'),yy,xx,num,delta)
 def build():
  defs=[]
  for i in options:
   if i not in shape_info:continue
   name,key,st=shape_info[i];tag=re.search(r'<(linearGradient|radialGradient) id="'+re.escape(name)+'"[^>]*>',s)
   defs.append(tag[0].replace(name,key)+st+'</'+tag[1]+'>')
  counter=iter(range(len(paths)))
  out=re.sub(pat,lambda m:options.get(next(counter),(m[0],))[0],s)
  return out.replace('</defs>',''.join(defs)+'</defs>',1)
 if not options:return s,old,[]
 trial=render(build(),src);err=diff(trial,src)-diff(old,src);bad=(diff(old,trial)>32)|(err>26)|guard
 for i,(_,yy,xx,_,_) in list(options.items()):
  if bad[yy,xx].any() or err[yy,xx].mean()>1.85:del options[i]
 if not options:return s,old,[]
 out=build();after=render(out,src)
 if (after[guard]!=old[guard]).any() or diff(after,old).max()>38:return s,old,[]
 return out,after,[[int(xx.mean()),int(yy.mean()),len(yy),n] for _,yy,xx,n,_ in options.values()]
