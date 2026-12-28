from flat15.instances import *
from flat11.engine import path as spline
def bridge(src,z):
 # Reconstruct only logical continuity behind the verified front strand.
 p=np.array(z['at']);a,b=np.array(z['under']);axis=(b-a)/np.linalg.norm(b-a);n=axis[::-1]*[-1,1]
 grid=p+axis*np.arange(-38,39)[:,None,None]+n*np.arange(-22,23)[:,None]
 rgb=sample(src,grid.reshape(-1,2)).astype(float).reshape(len(grid),-1,3)
 top=np.array(list(bytes.fromhex(z['color'][1:])))
 pts=[];width=[]
 for side in [-1,1]:
  q=a if side==-1 else b
  vec=np.array(z['axis'])*side
  seed=sample(src,q+vec*np.arange(3,10)[:,None]).astype(float)
  tone=np.median(seed,0)
  if np.linalg.norm(tone-top)<55:return
  bank=[]
  for k in range(9,32):
   row=rgb[38+side*k];u=np.where(np.linalg.norm(row-tone,axis=1)<42)[0]
   if not 2<=len(u)<=16 or np.ptp(u)>len(u)+2:continue
   bank.append([side*k,u.mean()-22]);width.append(len(u))
  if len(bank)<7:return
  pts+=bank
 t,d=np.array(pts).T;fit=np.polyfit(t,d,2);err=np.median(abs(np.polyval(fit,t)-d))
 if err>1.2 or abs(fit[2])>4:return
 steps=np.linspace(min(t),max(t),15);curve=p+steps[:,None]*axis+np.polyval(fit,steps)[:,None]*n
 return dict(path=spline(curve),width=round(float(np.median(width)),2),color=col(tone),fit_error=float(err),front=spline(np.array(z['above'])))
