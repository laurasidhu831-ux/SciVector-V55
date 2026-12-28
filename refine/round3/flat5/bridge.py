import numpy as np,cv2
def bridges(src,base):
 r,g,b=src.astype('f').transpose(2,0,1)
 sat=r-g
 dark=((g<128)&(r<190)&(b>g)&(sat>15)&(sat<91)).astype('uint8')
 red=((sat>135)&(g<90)&(r>185)&(r-b>96)).astype('uint8')
 pts=cv2.connectedComponentsWithStats(dark,8)[2]
 paths=[]
 for x,y,w,h,area in pts[1:]:
  if area>20 or area<2 or min(x,y)<20 or y+20>=len(g) or x+20>=g.shape[1]:continue
  yy,xx=np.where(red[y-17:y+18,x-17:x+18])
  if len(xx)<7:continue
  origin=np.array([x+w/2,y+h/2])
  candidates=np.c_[xx+x-16.5,yy+y-16.5]
  distances=np.linalg.norm(candidates-origin,axis=1)
  if not 6<distances.min()<15:continue
  best=None
  for idx in np.argsort(distances)[:8]:
   end=candidates[idx];u=end-origin;L=distances[idx];n=np.array([-u[1],u[0]])/L
   q=origin+np.linspace(.16,.86,12)[:,None]*u
   def sample(a,p):
    X,Y=p.astype(int).T
    return a[Y,X]
   mid=sample(g,q);a=sample(g,q+n*1.7);b=sample(g,q-n*1.7)
   score=np.mean((a+b)/2-mid)
   if np.mean(mid)>160 and np.mean(sample(sat,q))>24 and min(a.mean(),b.mean())>mid.mean()+2 and score>9 and (best is None or score>best[0]):best=(score,end,n,q)
  if best is None:continue
  _,end,n,q=best
  if np.mean(sample(base[:,:,1],q)-sample(g,q))<4:continue
  def p(a):return '%.2f %.2f'%tuple(a)
  mid=(origin+end)/2
  d=f'M{p(origin)}Q{p(mid+n*1.02)} {p(end+n*.45)}L{p(end-n*.48)}Q{p(mid-n*.8)} {p(origin)}Z'
  paths.append(f'<path fill="#c47991" d="{d}"/>')
 return ''.join(paths)

def finish(src,before,out,after):
 from clean import diff,lost,render
 parts=bridges(src,after).split('/>')[:-1]
 if not parts:return out,after,0
 def add(lst):return out.replace('</svg>','<g id="red_joins">'+''.join(x+'/>' for x in lst)+'</g></svg>')
 import re
 trial=render(add(parts),src)
 delta=diff(src,after)-diff(src,trial); keep=[]
 for path in parts:
  q=np.array(re.findall(r'[0-9]+\.[0-9]+',path),float).reshape(-1,2)
  x,y=q.min(0).astype(int);X,Y=q.max(0).astype(int)+1
  if delta[y:Y,x:X].sum()>0:keep.append(path)
 if not keep:return out,after,0
 final=add(keep);im=render(final,src)
 if lost(src,before,im).any():return out,after,0
 return final,im,len(keep)
