from flat14.strokes import *
from flat13.engine import arrow
from flat13.layers import depth
from clean import v
from flat13.scene import model as original
def relation(src,g):
 # Fit correspondences on two scales, then reconcile with the older local geometry.
 boxes,ms,edges,line=analyze(src,g)
 s=.82;im=cv2.resize(src,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
 g2=dict(boxes=np.rint(np.array(g['boxes'])*s).astype(int).tolist(),edges=[dict(start=(np.array(z['start'])*s).tolist(),tip=(np.array(z['tip'])*s).tolist()) for z in g['edges']+g['curves']],curves=[])
 b2,m2,e2,l2=analyze(im,g2)
 for z in edges:
  match=next((r for r in e2 if max(np.linalg.norm(np.array(r[t])/s-z[t]) for t in ['start','tip'])<5),None)
  if match is None:continue
  for role in ['source','target']:
   k=match[role]
   if k==None:continue
   x,y,w,h=np.array(b2[k])/s
   scores=[]
   for X,Y,U,V in boxes:
    area=max(0,min(x+w,X+U)-max(x,X))*max(0,min(y+h,Y+V)-max(y,Y))
    scores.append(area/(w*h+U*V-area+1e-6))
   j=int(np.argmax(scores))
   if scores[j]<.58:continue
   if z[role]==j:z[role+'_stable']=True
   elif match[role+'_p']>.82 and (z[role]==None or z[role+'_p']<.47) and z['source' if role=='target' else 'target']!=j:
    z[role]=j;z[role+'_rescued']=True
 reconcile(g,boxes,edges)
 return boxes,ms,edges,line
def order_strokes(src,lines):
 # Collinear fragments behind a colour change retain a single logical path and a visibility gap.
 chains=[]
 for i,(_,a,_) in enumerate(lines):
  p,q=np.array([a['start'],a['end']]);u=norm(q-p);n=perp(u)
  for j,(_,b,_) in enumerate(lines[:i]):
   x,y=np.array([b['start'],b['end']])
   if abs(u@norm(y-x))<.999 or max(abs(n@(x-p)),abs(n@(y-p)))>1.45:continue
   A,B=min(((l,r) for l in [p,q] for r in [x,y]),key=lambda z:np.linalg.norm(z[0]-z[1]))
   size=np.linalg.norm(A-B)
   if size<4 or size>30 or (A-B)@(p+q-x-y)<0:continue
   d=norm(B-A);center=(A+B)*.5
   ink=sample(src,np.array([A-d*4,B+d*4])).astype(float)
   if np.linalg.norm(ink[0]-ink[1])>34:continue
   rgb=sample(src,center+np.arange(-6,7)[:,None]*d*size*.23);other=np.median(rgb[5:8],0)
   if np.linalg.norm(ink[0]-other)<58 or depth(rgb,ink.mean(0),other)!=1:continue
   bank=sample(src,center+np.array([-5,5])[:,None]*n)
   if np.linalg.norm(bank-other,axis=1).max()>55:continue
   chains.append(dict(parts=[j,i],behind=center.round(2).tolist(),gap=[A.tolist(),B.tolist()]))
 return chains
def run14(f,prev,graph,dst):
 dst.mkdir(exist_ok=True,parents=True);src=cv2.imread(str(f))[:,:,::-1].copy();base=(prev/'v13.svg').read_text()
 g=json.load(open(graph));prior=json.load(open(prev/'scene.json'))
 boxes,ms,edges,line=relation(src,g)
 H,W=src.shape[:2];old=render(base,src);svg=base
 bare=re.sub('<g id="trace11_.*?</g>','',base)
 protected=cv2.dilate((render(bare,src)!=old).any(2).astype('uint8'),np.ones((3,3),'uint8')) if bare!=base else np.zeros(src.shape[:2])
 lines=strokes(src,old);chains=order_strokes(src,lines);trials=[]
 for i,e in line.items():
  z=edges[i]
  if z.get('cross') or z['source']==None and z['target']==None or any(r.get('accepted') and np.linalg.norm(np.subtract(r['tip'],z['tip']))<5 for r in prior['edges']):continue
  chunk=arrow(src,e,'adapt14_'+str(i))
  if chunk:trials.append((z,chunk,e[0],e[1],int(e[3])+6))
 for _,r,c in lines:trials.append((r,c,r['start'],r['end'],7))
 for j,(z,chunk,a,b,pad) in enumerate(trials):
  x,y=np.maximum(np.floor(np.minimum(a,b)-pad).astype(int),0);X,Y=np.minimum(np.ceil(np.maximum(a,b)+pad).astype(int),[W,H])
  trial=svg.replace('</svg>',f'<g id="apply14_{j}">{chunk}</g></svg>')
  def roi(s):return v.si.render_svg_same_scale(s,w=W,h=H,roi=(int(x),int(y),int(X),int(Y)))
  cur=roi(svg);after=roi(trial);q=(after!=cur).any(2)
  if not q.any() or protected[y:Y,x:X][q].any():continue
  target=src[y:Y,x:X][q].astype(float);loss=abs(after[q]-target).mean(1);ref=abs(cur[q]-target).mean(1)
  delta=float((loss-ref).mean());z['delta']=round(delta,3)
  if delta>-.22 or ((loss>62)&(ref<25)).sum()>max(1,len(loss)*.003):continue
  z['accepted']=True;svg=trial
 cur=render(svg,src);change=(cur!=old).any(2)
 if protected[change].any() or diff(cur,src).mean()>diff(old,src).mean()+1e-6:
  svg=base;cur=old;change[:]=False
  for z,*_ in trials:z['accepted']=False
 used=sorted({z[t] for z in edges for t in ['source','target'] if z[t]!=None})
 draw=''
 for i in used:
  x,y,w,h=boxes[i]
  for q in cv2.findContours(ms[i],cv2.RETR_EXTERNAL,2)[0]:
   if cv2.contourArea(q)>20:draw+=f'<path fill="#099881" fill-opacity=".18" stroke="#057968" d="{polygon(cv2.approxPolyDP(q,1.2,True).reshape(-1,2)+[x,y])}"/>'
 for z in edges:
  for k,c in [('start','#1461df'),('tip','#ef5511')]:
   x,y=z[k];draw+=f'<circle cx="{x}" cy="{y}" r="4" fill="{c}" stroke="white"/>'
 for r in prior['crossings']+chains:
  x,y=r.get('at',r.get('behind'));draw+=f'<circle cx="{x}" cy="{y}" r="13" fill="none" stroke="#fc7514" stroke-width="2"/>'
 report=dict(edges=edges,boxes=boxes,used=used,chains=chains,strokes=[r for _,r,_ in lines],crossings=prior['crossings'],changed=int(change.sum()),before=float(diff(old,src).mean()),after=float(diff(cur,src).mean()))
 (dst/'v14.svg').write_text(svg);(dst/'overlay.svg').write_text(svg.replace('</svg>',draw+'</svg>'))
 (dst/'scene.json').write_text(json.dumps(report,default=lambda x:x.item(),indent=1))
 print(dst.name,len(edges),len(lines),len(chains),report['changed'],[t[0].get('delta') for t in trials if t[0].get('accepted')],flush=True)
 from flat14.refine import post
 post(src,dst)
 summarize(src,base,dst)
 from flat14.palette import finish
 finish(src,base,dst)
 from flat14.border import border
 border(src,base,dst)
def summarize(src,base,dst):
 g=json.load(open(dst/'scene.json'))
 if any(z.get('accepted') for z in g['woven']):
  new=render((dst/'v14.svg').read_text(),src);g.update(changed=int((render(base,src)!=new).any(2).sum()),after=float(diff(new,src).mean()))
  (dst/'scene.json').write_text(json.dumps(g,indent=1))
