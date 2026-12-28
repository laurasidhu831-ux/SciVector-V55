"""V55, one immutable full V53D anchor and a sequence of reversible proposals."""
from base import *
import shutil,subprocess,re,xml.etree.ElementTree as ET
from flat15.engine import run15
from flat14.engine import run14
from flat13.engine import run13
from flat12.engine import run12
from flat11.engine import run11
from flat10.network import run10
from flat9.lines import run9
from flat8.style import run8
from flat7.multi import run7
from flat6.depth import run as run6
from flat5.refine import run5
from flat4.apply import run as run4
from line_guard import lost
from clean import render
import torch
torch.set_num_threads(2)
def scores(src,img,edges):
 e=np.abs(src.astype('f')-img).mean(2)
 low=cv2.GaussianBlur(src,(0,0),2.2).astype('f')-cv2.GaussianBlur(img,(0,0),2.2)
 return np.array([e.mean(),e[edges].mean() if edges.any() else 0,np.abs(low).mean()],float)
def gate(src,old,test,edges,m,n):
 mask=(test!=old).any(2);count=int(mask.sum())
 if not count:return 'same',0
 if lost(src,old,test).any():return 'thin',count
 if n[0]>m[0]+1e-6:return 'mae',count
 if n[1]>m[1]+.0002:return 'edge',count
 if n[2]>m[2]+.001:return 'tone',count
 delta=abs(test.astype('f')-src).mean(2)-abs(old.astype('f')-src).mean(2)
 # Reject new locally bad patches even if the overall MAE decreases.
 if cv2.boxFilter(delta,-1,(9,9)).max()>6 or delta.max()>85:return 'local',count
 if (n-m)@[1,.22,.4]>=-1e-6:return 'weak',count
 return 'keep',count
def merge(p,anchor,first):
 p=p.resolve();os.chdir(S)
 f=p/'work';f.mkdir(exist_ok=True);shutil.copyfile(p/'src.png',f/'original.png')
 src=cv2.imread(str(p/'src.png'))[:,:,::-1].copy();edges=cv2.Canny(src,40,100)>0
 prev=anchor;img=render(prev.read_text(),src);m=scores(src,img,edges);records=[]
 for i in range(1,16):
  d=f/f'flat{i}';d.mkdir(exist_ok=True)
  if i==1:q=first
  elif i==2:
   q=d/'new.svg'
   if not q.exists():subprocess.run([sys.executable,R/'round2/run_round2.py',p/'src.png',d,'--reuse',prev],check=True)
  elif i==3:
   q=d/'result/new.svg'
   shutil.copyfile(prev,d/'new.svg');cv2.imwrite(str(d/'new.png'),img[:,:,::-1]);shutil.copyfile(p/'src.png',d/'original.png')
   if not q.exists():subprocess.run([sys.executable,S/'run.py',d,d/'result'],check=True)
  elif i==4:
   shutil.copyfile(prev,f/'new.svg');run4(f,d);q=d/'flat.svg'
  elif i==12:
   bundle=f/'in12';bundle.mkdir(exist_ok=True)
   shutil.copyfile(prev,bundle/'v11.svg')
   stats=(f/'flat11/stats.json').read_text() if records[-1]['status']=='keep' else '{"objects":[]}'
   (bundle/'stats.json').write_text(stats)
   run12(f,bundle/'v11.svg',d);q=d/'v12.svg'
  elif i<12:
   globals()['run'+str(i)](f,prev,d);q=d/{5:'refined.svg',6:'depth.svg'}.get(i,f'v{i}.svg')
  else:
   parent=f/f'in{i}';parent.mkdir(exist_ok=True)
   shutil.copyfile(prev,parent/f'v{i-1}.svg')
   meta='graph.json' if i==13 else 'scene.json'
   shutil.copyfile(f/f'flat{i-1}'/meta,parent/meta)
   if i==14:run14(p/'src.png',parent,f/'flat12/graph.json',d)
   else:globals()['run'+str(i)](p/'src.png',parent,d)
   q=d/f'v{i}.svg'
  s=q.read_text();ET.fromstring(s);assert not re.search(r'<(?:image|foreignObject|feGaussianBlur)\b|data:image',s)
  test=render(s,src) if s!=prev.read_text() else img
  n=scores(src,test,edges);status,count=gate(src,img,test,edges,m,n)
  records.append(dict(stage=i,before=m.tolist(),after=n.tolist(),status=status,pixels=count))
  if status=='keep':prev,img,m=q,test,n
  print('V55',p.name,i,status,count,round(n[0],5),flush=True)
  (p/'stages.json').write_text(json.dumps(records,indent=1))
 shutil.copyfile(prev,p/'candidate.svg')
 info=v.si.audit_vector_integrity(p/'candidate.svg',src,run_topology=True,max_focal_ratio=v.MAX_SAFE_FOCAL_AUDIT,max_crack_px=0)
 ok=bool(info.passed_all and info.sh_mis==0 and info.crack_px==0)
 shutil.copyfile(prev if ok else anchor,p/'v55.svg')
 (p/'audit.json').write_text(json.dumps(dict(passed=ok,cracks=info.crack_px,sh_mis=info.sh_mis,anchor=anchor.name,first=first.name,selected=str(prev.relative_to(p)) if ok else anchor.name)))
