from pipeline import *
sys.path.insert(0,'lib')
import pathops
from fontTools.svgLib.path import parse_path
from fontTools.pens.svgPathPen import SVGPathPen
from scipy.spatial import cKDTree
def smooth(s,src,base):
 paths=re.findall(r'<path\b[^>]+/>',s);refs=set(re.findall(r'href="#([^"]+)"',s))
 arr=[];xy=[]
 for i,p in enumerate(paths):
  name=re.search(' id="([^"]+)"',p)
  if not name or name[1] in refs or 'fill="none"' in p or 'transform=' in p:continue
  d=re.search(' d="([^"]+)"',p)[1]
  if len(d)>1350 or d.count('M')>1:continue
  shape=pathops.Path()
  try:parse_path(d,shape.getPen());x,y,X,Y=shape.bounds
  except Exception:continue
  if max(X-x,Y-y)>42 or min(X-x,Y-y)<.5:continue
  arr.append((i,shape));xy.append(((x+X)/2,(y+Y)/2))
 if len(arr)<2:return s,0
 props={};tree=cKDTree(xy)
 for k in sorted(range(len(arr)),key=lambda k:abs(arr[k][1].area)):
  i,a=arr[k]
  if i in props or abs(a.area)>100:continue
  x,y,X,Y=a.bounds
  for l in tree.query(xy[k],k=min(len(arr),12))[1][1:]:
   j,b=arr[l]
   if j in props:continue
   x1,y1,X1,Y1=b.bounds
   if max(x,x1)>min(X,X1)+.03 or max(y,y1)>min(Y,Y1)+.03:continue
   try:
    u=pathops.op(a,b,pathops.PathOp.UNION)
    if len(u)!=1 or abs(u.area)<.93*(abs(a.area)+abs(b.area)):continue
   except Exception:continue
   x0,y0,x2,y2=u.bounds
   x0=max(0,int(x0));y0=max(0,int(y0));x2=int(np.ceil(x2));y2=int(np.ceil(y2))
   if min(x2-x0,y2-y0)<3 or max(x2-x0,y2-y0)>45:continue
   pts=[(xx,yy) for yy in range(y0,y2) for xx in range(x0,x2) if u.contains((xx+.5,yy+.5)) and xx<src.shape[1] and yy<src.shape[0]]
   if len(pts)<9:continue
   xx,yy=np.array(pts).T;origin=np.array([xx.mean()+.5,yy.mean()+.5]);pos=np.stack([xx-xx.mean(),yy-yy.mean()],1)
   rgb=src[yy,xx].astype('f');bc=base[yy,xx].astype('f');slope=np.linalg.lstsq(pos,rgb-rgb.mean(0),rcond=None)[0];axis=np.linalg.svd(slope,full_matrices=False)[0][:,0]
   t=pos@axis;lo,hi=t.min(),t.max()
   if hi-lo<1:continue
   c0,c1=rgb.mean(0)+np.array([[lo],[hi]])*(axis@slope);est=rgb.mean(0)+t[:,None]*(axis@slope)
   if abs(rgb-est).mean()>abs(rgb-bc).mean()+.65:continue
   start=origin+lo*axis;end=origin+hi*axis
   grad=f'<linearGradient id="merge{i}" gradientUnits="userSpaceOnUse" x1="{start[0]:.2f}" y1="{start[1]:.2f}" x2="{end[0]:.2f}" y2="{end[1]:.2f}"><stop stop-color="{col(c0)}"/><stop offset="1" stop-color="{col(c1)}"/></linearGradient>'
   pen=SVGPathPen(None,ntos=lambda z:('%0.2f'%z).rstrip('0').rstrip('.'));u.draw(pen)
   sub=re.sub(r' d="[^"]+"',' d="'+pen.getCommands()+'"',paths[j]);sub=re.sub(r'(fill|stroke)="(?!none)[^"]+"',lambda m:m[1]+f'="url(#merge{i})"',sub)
   zone=np.s_[max(0,y0-2):y2+2,max(0,x0-2):x2+2];props[i]=('',grad,zone,j);props[j]=(sub,'',zone,i)
   break
 def build():
  it=iter(range(len(paths)))
  return re.sub(r'<path\b[^>]+/>',lambda m:props.get(next(it),(m[0],))[0],s).replace('<defs>','<defs>'+''.join(z[1] for z in props.values()),1)
 for _ in range(3):
  test=render(build(),src);err=diff(src,test)-diff(src,base);bad=lost(src,base,test)
  reject=[i for i,(_,_,r,j) in props.items() if bad[r].any() or err[r].sum()>22 or err[r].max()>25]
  if not reject:break
  for i in reject:props.pop(i,None)
 return build(),len(props)//2
def process(key):
 d=Path('results')/key;src=read(d/'original.png');old=read(d/'old.png');f=Path('premerge')/key;s=(f/'new.svg').read_text();base=read(f/'new.png')
 m=json.load(open(f/'metrics.json'));out,n=smooth(s,src,base);new=render(out,src)
 if lost(src,old,new).any() or diff(new,src).mean()>diff(base,src).mean()+.001:out,n,new=s,0,base
 m['merged']=n;m['new']=dict(mae=float(diff(new,src).mean()),edge=float(diff(new,src)[cv2.Canny(src,40,100)>0].mean()),ssim=structural_similarity(src,new,channel_axis=2))
 print(key,n,m['new'],flush=True)
 (d/'new.svg').write_text(out);cv2.imwrite(str(d/'new.png'),new[:,:,::-1]);(d/'metrics.json').write_text(json.dumps(m,indent=1))
