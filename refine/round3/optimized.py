from model import *
def fit(a,b):
 c,r,e,f=infer(a);h,w=c.shape
 density=cv2.blur(f,(45,45));edges=cv2.blur(e,(45,45));neutral=cv2.blur((np.ptp(a,axis=2)<24).astype('f'),(45,45))
 valid=(density>.09)&(edges>.12)&((neutral>.43)|(density>.60))
 g=cv2.GaussianBlur(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('f'),(0,0),1.45)
 score=g-cv2.GaussianBlur(g,(0,0),5)+cv2.GaussianBlur(c,(0,0),1.7)*23
 peaks=(score==cv2.dilate(score,np.ones((7,7),'uint8')))&(score>6)&valid
 peaks|=(c>.38)&(c==cv2.dilate(c,np.ones((7,7),'uint8')))&valid
 ys,xs=np.where(peaks);items=[];occ=np.zeros_like(g,'uint8')
 # Precompute candidate radial coordinates, profile weights, alpha and support.
 bank=[]
 for radius in (4.,5.5,7.,8.5,10.,12.,14.):
  for fx,fy in [(-.32,-.42),(-.1,-.15),(-.1,-.55)]:
   Y,X=np.mgrid[-14:15,-14:15];q=(X/radius-fx);z=(Y/radius-fy);dot=q*fx+z*fy;aa=1-fx**2-fy**2
   t=(dot+np.sqrt(dot*dot+aa*(q*q+z*z)))/aa
   xx,yy=X[t<1],Y[t<1];t=t[t<1];st=[.09,.49,.75,.92,1]
   mat=np.stack([np.interp(t,st,l) for l in np.eye(5)],1);mat[:,3]+=mat[:,4];mat=mat[:,:4].astype('f')
   weight=np.interp(t,st,[.99,.99,.98,.84,0]).astype('f')
   bank.append((radius,fx,fy,xx,yy,mat,np.linalg.pinv(mat),weight,t<.53,t>.84))
 for i in np.argsort(-(score[ys,xs]+30*c[ys,xs])):
  x,y=int(xs[i]),int(ys[i])
  if min(x,y,w-x,h-y)<20 or occ[y,x]:continue
  rr=np.clip(18*r[y,x],4.,12.)
  offsets=np.array([(0,0),(1,1),(1,2),(2,3),(0,3),(-1,1),(-1,-1),(1,-1),(0,4),(-2,2)])
  best=0
  for rad,fx,fy,xx,yy,M,P,alpha,core,rim in bank:
   if not rr*.54<=rad<=rr*1.92:continue
   iy=y+offsets[:,1:2]+yy;ix=x+offsets[:,:1]+xx
   L=g[iy,ix];mu=L[:,core].mean(1);contrast=mu-L[:,rim].mean(1)
   ok=(contrast>4)&((L[:,rim]<mu[:,None]-2).mean(1)>.56)&(L[:,core].std(1)<30)
   if not ok.any():continue
   rgb=a[iy[ok],ix[ok]].astype('f');base=b[iy[ok],ix[ok]].astype('f')
   colors=np.clip(P@rgb,0,255)
   colors[:,3]=np.clip(colors[:,3],colors[:,2]-85,colors[:,2]+5)
   pred=base+(M@colors-base)*alpha[None,:,None]
   delta=(abs(rgb-base)-abs(rgb-pred)).mean(2)
   gain=delta.sum(1)-np.maximum(0,-delta-20).sum(1)*.8
   gain[(colors[:,0]-colors[:,2]).mean(1)<2]=0
   gain[delta[:,core].mean(1)<-1]=0
   j=gain.argmax()
   if gain[j]>max(best,rad*rad*1.25):
    u,v=offsets[ok][j];best=gain[j];item=(int(x+u),int(y+v),rad,fx,fy,colors[j])
  if best and not occ[item[1],item[0]]:
   items.append((best,item));cv2.circle(occ,item[:2],int(item[2]*1.03),1,-1)
 return [item for _,item in sorted(items,key=lambda z:-z[0])[:950]]
