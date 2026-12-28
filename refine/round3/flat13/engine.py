from flat13.broad import broad
from flat13.layers import *
from flat10.network import fit_arrow
def arrow(src,e,key):
 a,b,w,h,L,c=e;u=norm(b-a);v=perp(u);length=np.linalg.norm(b-a)
 if h<7 or w<1.2:return
 t=np.linspace(.04,.94,36);bank=sample(src,(a+(b-a)*t[:,None,None]+v*np.array([-1,1])[:,None]*(h*.5+2)).reshape(-1,2)).astype(float)
 bg=np.median(bank,0)
 if np.percentile(abs(bank-bg),95)>10 or min(bg)<180:return
 if w>=9 and h>=22 and length<3*h:return broad(src,e,key,bg)
 ts=np.linspace(.045,1-L/length*.55,32);tones=sample(src,a+(b-a)*ts[:,None]).astype(float)
 if np.max(np.linalg.norm(np.diff(tones,axis=0),axis=1))>36:return
 tail=np.median(tones[:4],0);tip=np.median(tones[-4:],0)
 if np.linalg.norm(tail-bg)<70 or np.linalg.norm(tip-bg)<95:return
 shape=head(a,b,w,h,L);x,y=np.floor(shape.min(0)-3).astype(int);X,Y=np.ceil(shape.max(0)+3).astype(int)
 if min(x,y,src.shape[1]-X,src.shape[0]-Y)<2:return
 A=(a-[x,y])@u;B=(b-[x,y])@u
 shape,start,end,width=fit_arrow(src,x,y,X-x,Y-y,u,v,A,B,(a-[x,y])@v,B-L,h,w,np.median(tones,0),bg)
 path=polygon(shape);defs='';fill=col(np.median(tones,0))
 if np.linalg.norm(tail-tip)>18:
  stops=''.join(f'<stop offset="{ts[i]:.3f}" stop-color="{col(np.median(tones[max(0,i-2):i+3],0))}"/>' for i in [0,8,16,24,31])
  defs=f'<defs><linearGradient id="{key}_tone" gradientUnits="userSpaceOnUse" x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}">{stops}</linearGradient></defs>'
  fill=f'url(#{key}_tone)'
 return defs+f'<path d="{path}" stroke="{col(bg)}" stroke-linejoin="round" stroke-width="2.4" fill="none"/><path d="{path}" fill="{fill}"/>'
def run13(f,prev,dst):
 dst.mkdir(exist_ok=True,parents=True);src=cv2.imread(str(f))[:,:,::-1].copy();base=(prev/'v12.svg').read_text();g=json.load(open(prev/'graph.json'))
 boxes,ms,edges,line=analyze(src,g);reconcile(g,boxes,edges)
 crosses=layers(src);old=render(base,src);cur=old;svg=base
 bare=re.sub('<g id="trace11_.*?</g>','',base)
 protected=cv2.dilate((render(bare,src)!=old).any(2).astype('uint8'),np.ones((3,3),'uint8')) if bare!=base else np.zeros(src.shape[:2])
 proposals=underpasses(src,old,g)
 for j,e in line.items():
  z=edges[j];key=f'scene13_{j}'
  if z['source']==None and z['target']==None and e[2]<9 or z.get('cross'):continue
  chunk=arrow(src,e,key)
  if chunk:proposals.append((z,key,chunk))
 for j,o in enumerate(crosses[:25]):proposals.append((o,f'over13_{j}',crossing_paths(o)))
 crosses.extend(z for z,_,_ in proposals if z.get("kind")=="curve")
 for z,key,chunk in proposals[:45]:
  trial=svg.replace('</svg>',f'<g id="{key}">{chunk}</g></svg>');after=render(trial,src);q=(after!=cur).any(2)
  if not q.any() or protected[q].any():continue
  a=np.abs(after[q].astype(float)-src[q]).mean(1);b=np.abs(cur[q].astype(float)-src[q]).mean(1);delta=float((a-b).mean());z['delta']=round(delta,3)
  if delta>-.12 or ((a>68)&(b<26)).sum()>max(1,.002*len(a)):continue
  z['accepted']=True;cur=after;svg=trial
 used=sorted(set(z[t] for z in edges for t in ('source','target') if z[t]!=None))
 for z in edges:
  for t in ('source','target'):
   if z[t]!=None:z[t]=used.index(z[t])
 nodes=[];draw=''
 for i,j in enumerate(used):
  x,y,w,h=boxes[j];m=ms[j];paths=[]
  for q in cv2.findContours(m,cv2.RETR_EXTERNAL,2)[0]:
   if cv2.contourArea(q)>15:paths.append(polygon(cv2.approxPolyDP(q,1.2,True).reshape(-1,2)+[x,y]))
  nodes.append(dict(box=boxes[j],outline=paths,area=int(m.sum())))
  draw+=f'<path d="{" ".join(paths)}" fill="#009c83" fill-opacity=".16" stroke="#00866f" stroke-width="1.5"/>'
 for z in edges:
  for k,color in [('start','#2568db'),('tip','#ed421b')]:
   x,y=z[k];draw+=f'<circle cx="{x}" cy="{y}" r="3.8" fill="{color}" stroke="white"/>'
 for o in crosses:
  x,y=o['at'];draw+=f'<circle cx="{x}" cy="{y}" r="12" stroke="#fe8315" fill="none" stroke-width="2"/>'
 (dst/'v13.svg').write_text(svg);(dst/'overlay.svg').write_text(svg.replace('</svg>',draw+'</svg>'))
 report=dict(instances=nodes,edges=edges,crossings=crosses,changed=int((old!=cur).any(2).sum()),before=float(diff(src,old).mean()),after=float(diff(src,cur).mean()),protected=int(protected.sum()))
 (dst/'scene.json').write_text(json.dumps(report,ensure_ascii=False,default=lambda x:x.item(),indent=1))
 print(dst.name,len(nodes),len(edges),len(crosses),report['changed'],[z.get('delta') for z,_,_ in proposals],flush=True)
