from merge55 import *
def bent(group,src):
 match=re.search(r'data-role="(solid|route)" d="M([\d.]+) ([\d.]+) L([\d.]+) ([\d.]+)"',group)
 if not match:return False
 a,b=np.array(match.groups()[1:],float).reshape(2,2);u=b-a;L=np.linalg.norm(u)
 if L<12:return False
 u/=L;v0=np.array([-u[1],u[0]])
 off=np.linspace(-5,5,41);t=np.linspace(.04,.96,27)
 q=(a+(b-a)*t[:,None])[:,None,:]+off[:,None]*v0-.5
 c=cv2.remap(src,q.astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')
 rgb=np.mean(c[:,[0,-1]],1);w=np.maximum(np.linalg.norm(c-rgb[:,None],axis=2)-12,0)
 center=(w@off)/(1e-4+w.sum(1))
 # A short straight section must track the source centerline along its entire length.
 good=(w.max(1)>28)&(w.sum(1)>70)
 if good.sum()<16:return False
 z=center[good];score=np.percentile(abs(z),85);spread=np.ptp(np.percentile(z,[10,90]))
 if os.getenv("DEBUG_ARC"):print(match.groups(),round(score,2),round(spread,2),z.round(2))
 fit=np.polyfit(t[good]-.5,z,2)
 bow=abs(fit[0])*.25
 return bool(score>.76 or spread>1.05 or (bow>.48 and np.median(abs(np.polyval(fit,t[good]-.5)-z))<.16))
def review(p):
 src=cv2.imread(str(p/'src.png'))[:,:,::-1].copy()
 f=p/'v55.svg';s=f.read_text();removed=[]
 def check(m):
  if not bent(m[0],src):return m[0]
  removed.append(m[1]);return ''
 out=re.sub(r'<g id="((?:network10|line9)_\d+)">.*?</g>',check,s)
 if removed:
  original=p/'pre_arc.svg';shutil.copyfile(f,original)
  audit=json.load(open(p/'audit.json'));anchor=p/audit['anchor'];before=render(anchor.read_text(),src);after=render(out,src)
  ed=cv2.Canny(src,40,100)>0
  q=p/'arc.svg';q.write_text(out)
  info=v.si.audit_vector_integrity(q,src,run_topology=True,max_focal_ratio=v.MAX_SAFE_FOCAL_AUDIT,max_crack_px=0)
  if info.passed_all and scores(src,after,ed)[0]<=scores(src,before,ed)[0] and not lost(src,before,after).any():shutil.copyfile(q,f)
  else:shutil.copyfile(anchor,f);removed.append('rollback')
 (p/'arcs.json').write_text(json.dumps(removed));print(p.name,removed,flush=True)
