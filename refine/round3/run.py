"""Apply round 3 to a local round 2 result directory, preserving input files."""
import sys,os,tempfile,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
args=sys.argv[1:]
src,dst=[Path(p).resolve() for p in args]
if dst.exists():raise FileExistsError(dst)
for n in ['original.png','new.svg','new.png']:
 if not (src/n).is_file():raise FileNotFoundError(n)
from pipeline import run
from merge import process
with tempfile.TemporaryDirectory() as work:
 d=Path(work);(d/'round2/results').mkdir(parents=True);(d/'round2/results/input').symlink_to(src,target_is_directory=True)
 r=d/'round3';r.mkdir();os.chdir(r)
 (r/'r3.pt').symlink_to(root/'r3.pt')
 run('input');shutil.copytree('results','premerge');process('input')
 shutil.copytree('results/input',dst)
