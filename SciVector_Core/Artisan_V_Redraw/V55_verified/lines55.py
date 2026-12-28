from merge55 import *
def lines(p):
 src=cv2.imread(str(p/'src.png'))[:,:,::-1].copy();edges=cv2.Canny(src,40,100)>0
 log=json.load(open(p/'stages.json'));svg=(p/'v55.svg').read_text();old=render(svg,src)
 details=[];kept=[]
 for i,prefix in enumerate(['line9','network10','trace11','rel12','(?:scene13|over13)','apply14'],9):
  if log[i-1]['status'] in ['keep','same']:continue
  trial=(p/f'work/flat{i}/v{i}.svg').read_text()
  parts=re.findall('<g id="'+prefix+r'_\d+"[^>]*>.*?</g>',trial)
  for group in parts[:30]:
   if group in svg or group.count('<g ')>1:continue
   wrapped=svg.replace('</svg>',group+'</svg>')
   try:root=ET.fromstring(wrapped)
   except ET.ParseError:continue
   ids=[z.get('id') for z in root.iter() if z.get('id')]
   if len(ids)!=len(set(ids)):continue
   cand=render(wrapped,src);change=(old!=cand).any(2)
   if not change.any():continue
   m=scores(src,old,edges);n=scores(src,cand,edges);status,c=gate(src,old,cand,edges,m,n)
   details.append(dict(stage=i,status=status,count=c))
   if status=='keep':svg=wrapped;old=cand;kept.append(i)
 if kept:
  target=p/'lines.svg';target.write_text(svg)
  info=v.si.audit_vector_integrity(target,src,run_topology=True,max_focal_ratio=v.MAX_SAFE_FOCAL_AUDIT,max_crack_px=0)
  if info.passed_all:shutil.copyfile(target,p/'v55.svg')
  else:kept=[]
 (p/'lines.json').write_text(json.dumps(dict(accepted=kept,details=details)))
 print(p.name,kept,flush=True)
