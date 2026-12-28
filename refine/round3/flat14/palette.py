from flat14.scene import *
def finish(src,base,dst):
 p=dst/'v14.svg';s=p.read_text();overlay=(dst/'overlay.svg').read_text();g=json.load(open(dst/'scene.json'))
 if not g['changed']:return
 original=render(base,src);modified=False
 for z in g['woven']+g['strokes']:
  if not z.get('accepted'):continue
  curve='above' in z
  if curve:
   pts=np.array(z['above']);pattern='<g id="weave14_'+str(g['woven'].index(z))+'">.*?</g>'
  else:
   pts=np.linspace(z['start'],z['end'],60);pattern='<g id="apply14_[0-9]+"><path d="M'+re.escape(xy(z['start']))+' L'+re.escape(xy(z['end']))+'".*?</g>'
  block=re.search(pattern,s)
  if not block and not curve:
   for m in re.finditer(r'<g id="apply14_\d+"><path d="M([\d.]+) ([\d.]+) L([\d.]+) ([\d.]+)" [^<]+</g>',s):
    if np.linalg.norm(np.array(m.groups(),float)-np.r_[z['start'],z['end']])<.03:block=m;break
  if not block:continue
  old=block[0];rgb=sample(original,pts).astype(float)
  tint=np.median(rgb,0);swatch=bytes.fromhex(re.search('stroke="#([a-f0-9]+)"',old)[1])
  gap=np.linalg.norm(tint-np.array(list(swatch)))
  if not curve and (gap<14 or np.median(np.linalg.norm(rgb-tint,axis=1))>15):continue
  if curve and gap<5:continue
  z['accepted']=False;z['palette_rejected']=True
  s=s.replace(old,'');overlay=overlay.replace(old,'');modified=True
 if not modified:return
 out=render(s,src)
 g.update(changed=int((original!=out).any(2).sum()),after=float(diff(out,src).mean()))
 p.write_text(s);(dst/'overlay.svg').write_text(overlay);(dst/'scene.json').write_text(json.dumps(g,indent=1))
