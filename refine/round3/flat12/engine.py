from flat12.graph import *
from flat10.network import fit_arrow
from flat12.extra import curves,gaps
def depth(rgb,c,other):
 d=other.astype(float)-c
 z=np.clip((rgb.astype(float)-c)@d/(1+d@d),0,1)
 with torch.no_grad():p=net.layer(torch.tensor(z,dtype=torch.float32)).softmax(-1)
 return int(p.argmax()) if p.max()>.83 else 2
def crossing(src,a,b,w,h,c):
 u=norm(b-a);v=perp(u);t=np.arange(3,np.linalg.norm(b-a)-3,.25)
 r=int(np.ceil(h*.5))+2
 off=np.r_[-r-8:-r,r:r+8]
 pts=a+t[:,None,None]*u+off[None,:,None]*v
 if len(t)<25 or (pts.min((0,1))<1).any() or (pts.max((0,1))>np.array(src.shape[1::-1])-1).any():return []
 rgb=sample(src,pts.reshape(-1,2)).astype(float).reshape(len(t),-1,3)
 bg=np.percentile(rgb,85,axis=0);power=(bg-rgb).max(2)
 ok=(np.percentile(power,15,axis=1)>18)&(np.std(rgb,1).mean(1)<14)
 edges=np.diff(np.r_[0,ok,0]);out=[]
 for l,e in zip(*[np.where(edges==j)[0] for j in (1,-1)]):
  if not 3<=e-l<=22 or l<9 or e>len(t)-9:continue
  if min(np.median(bg),bg.min())<185 or np.max(power[l-8:l-5].mean(1))>14 or np.max(power[e+5:e+8].mean(1))>14:continue
  weights=power[l:e].mean(1);k=np.argmax(weights)+l
  center=a+np.average(t[l:e],weights=weights)*u;other=np.median(rgb[k],0)
  if np.linalg.norm(c-other)<50:continue
  size=np.clip(weights.sum()*.25/weights.max(),.9,4)
  order=depth(sample(src,center+np.arange(-6,7)[:,None]*u*size/4),c,other)
  if order==2:continue
  path=f'<path d="M{xy(center-v*r)} L{xy(center+v*r)}" stroke="{col(other)}" stroke-width="{size:.2f}" fill="none"/>'
  out.append((order,center.round(2).tolist(),path))
 return out
def candidate(src,e):
 a,b,w,h,L,c=e;u=norm(b-a);v=perp(u);shape=head(a,b,w,h,L)
 x,y=np.floor(shape.min(0)-3).astype(int);X,Y=np.ceil(shape.max(0)+3).astype(int)
 if min(x,y,src.shape[1]-X,src.shape[0]-Y)<2:return
 bg=sample(src,np.vstack([a+(b-a)*np.linspace(.12,.82,22)[:,None]+v*z for z in [-h*.63,h*.63]])).astype(float)
 paper=np.median(bg,0)
 if np.linalg.norm(paper-c)<80:return
 A=(a-[x,y])@u;B=(b-[x,y])@u
 shape,start,tip,width=fit_arrow(src,x,y,X-x,Y-y,u,v,A,B,(a-[x,y])@v,B-L,h,w,c,paper)
 crosses=crossing(src,start,tip,width,h,c)
 ink=f'<path d="{polygon(shape)}" fill="{col(c)}"/>'
 clean=''
 if np.percentile(abs(bg-paper),88)<8:
  clean=f'<path d="{polygon(shape)}" stroke="{col(paper)}" stroke-width="1.55" stroke-linejoin="round" fill="none"/>'
 return clean+''.join(z for o,p,z in crosses if o==0)+ink+''.join(z for o,p,z in crosses if o==1),[(o,p) for o,p,z in crosses],start,tip
def run12(f,prev,dst):
 dst.mkdir(exist_ok=True,parents=True)
 src=cv2.imread(str(f/'original.png' if (f/'original.png').exists() else f/'input.png'))[:,:,::-1].copy()
 base=prev.read_text();old=render(base,src);work=base;current=old
 frozen=re.sub('<g id="trace11_.*?</g>','',base)
 protect=cv2.dilate((render(frozen,src)!=old).any(2).astype('uint8'),np.ones((3,3),'uint8')) if frozen!=base else np.zeros(src.shape[:2])
 boxes,pairs=relation(src);report=[]
 for n,(e,i,j,s,t) in enumerate(pairs):
  a,b,w,h,L,c=e
  row=dict(start=a.round(2).tolist(),tip=b.round(2).tolist(),source=i,target=j,scores=[s,t],accepted=False)
  report.append(row)
  if j is None and i is None or n>=70:continue
  trial=candidate(src,e)
  if not trial:continue
  chunk,cross,aa,bb=trial;row.update(cross=cross,fit=[aa.round(2).tolist(),bb.round(2).tolist()])
  if not cross and (not j and j!=0 or t<.55):continue
  patch=gaps(src,current,e,cross)
  if patch:chunk=patch;row["repair"]="boundary"
  chunk=f'<g id="rel12_{n}" data-source="{i}" data-target="{j}">{chunk}</g>'
  sv=work.replace('</svg>',chunk+'</svg>');after=render(sv,src);mask=(current!=after).any(2)
  if not mask.any() or protect[mask].any():continue
  delta=np.mean(abs(after[mask].astype(float)-src[mask])-abs(current[mask].astype(float)-src[mask]))
  row.update(delta=round(float(delta),3))
  group=[r for r in pairs if i!=None and r[1]==i and r[2]!=None and r[4]>.9 and np.linalg.norm(r[0][-1]-c)<30]
  shared=len({r[2] for r in group})>=3 and t>.9 and not cross and abs(w/np.median([r[0][2] for r in group])-1)<.55
  row['shared']=bool(shared)
  if delta>=(1.25 if shared else -.03) or ((diff(after,src)>95)&(diff(current,src)<35)&mask).sum()>1:continue
  row['accepted']=True;work=sv;current=after
 (dst/'v12.svg').write_text(work)
 meta=dict(curves=curves(src,prev,boxes,depth),boxes=boxes,edges=report,before=float(diff(src,old).mean()),after=float(diff(src,current).mean()),changed=int((old!=current).any(2).sum()))
 (dst/'graph.json').write_text(json.dumps(meta,default=lambda x:x.item(),indent=1))
 print(dst.name,len(report),sum(r['accepted'] for r in report),meta['changed'],[r['cross'] for r in report if r.get('cross')],flush=True)
