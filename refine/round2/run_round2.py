"""V53D plus trained detail refinement. Never replace the input or previous production model."""
from pathlib import Path
import os,sys,argparse
here=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument("png",type=Path);p.add_argument("outdir",type=Path)
p.add_argument("--reuse",type=Path,help="A V53D SVG rendered from exactly this PNG")
a=p.parse_args();src=a.png.resolve();out=a.outdir.resolve()
if out.exists() and any(out.iterdir()):p.error('Output directory must be empty')
if a.reuse:a.reuse=a.reuse.resolve()
os.chdir(here)
from refine import v,run,cv2,np
im=cv2.imread(str(src),cv2.IMREAD_UNCHANGED)
if im is None:raise ValueError(src)
if im.dtype!=np.uint8:raise ValueError('8-bit PNG required')
if im.ndim==2:im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
if im.shape[2]==4:im=np.rint(255-(255-im[:,:,:3].astype('f'))*im[:,:,3:4]/255).astype('uint8')
out.mkdir(exist_ok=True,parents=True);cv2.imwrite(str(out/'original.png'),im)
v.v52api.DEFAULT_V52_CKPT=(here.parent/'round1/round1.pt').resolve()
if a.reuse:
 import shutil
 shutil.copyfile(a.reuse.resolve(),out/'old.svg')
else:
 v.run_v53_route('v53d',out/'original.png',out/'old.svg',decision_log_path=out/'baseline.json',shared_cache={})
b=v.si.render_svg_same_scale(out/'old.svg',w=im.shape[1],h=im.shape[0])
cv2.imwrite(str(out/'old.png'),b[:,:,::-1]);run(out)
