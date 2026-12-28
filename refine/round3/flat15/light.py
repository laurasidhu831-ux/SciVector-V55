from flat15.instances import *
from scipy.ndimage import find_objects
def contour(q,offset):
 eps=min(3.5,max(.9,.013*cv2.arcLength(q,True)))
 pts=cv2.approxPolyDP(q,eps,True).reshape(-1,2)+offset+.5
 if len(pts)<4:return ''
 mid=(pts+np.roll(pts,-1,0))/2
 return 'M'+xy(mid[-1])+''.join('Q'+xy(a)+' '+xy(b) for a,b in zip(pts,mid))+'Z'
def light(src,base,s,guard,ids):
 H,W=src.shape[:2]
 blurred=cv2.bilateralFilter(src,9,26,3).astype('f')
 lum=blurred.mean(2);old=base.astype('f');ref=old.mean(2)
 # Fit one highlight or shadow plane per coherent residual inside a detected object.
 residual=cv2.GaussianBlur(lum-ref,(0,0),1.35)
 kernel=cv2.getStructuringElement(2,(5,5));edges=cv2.Canny(src,48,105)
 valid=(ids>0)&(~guard)&(ref<244)&(ref>39)&(edges==0)
 shapes=[]
 for rect in find_objects(ids):
  if rect is None:continue
  Y,X=rect;x=X.start;y=Y.start;w=X.stop-x;h=Y.stop-y
  if min(w,h)<13:continue
  lab=ids[rect];vals,cnt=np.unique(lab[lab>0],return_counts=True)
  if not len(vals):continue
  key=vals[cnt.argmax()]
  field=lum[rect];mask=(lab==key)&valid[rect]
  if mask.sum()<118 or np.ptp(field[mask])<16:continue
  low,high=np.percentile(field[mask],[7,93])
  for sign in [-1,1]:
   signal=residual[rect]*sign
   ok=(signal>4.8)&mask&((field-(low+high)/2)*sign>-.16*(high-low))
   region=cv2.morphologyEx(ok.astype('uint8'),cv2.MORPH_CLOSE,kernel)
   region=cv2.morphologyEx(region,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(3,3)))
   for c in sorted(cv2.findContours(region,cv2.RETR_EXTERNAL,2)[0],key=cv2.contourArea,reverse=True)[:3]:
    area=cv2.contourArea(c)
    if area<max(49,.012*mask.sum()) or cv2.arcLength(c,True)**2>82*area:continue
    r=cv2.drawContours(np.zeros_like(region),[c],-1,1,-1)>0
    if np.mean(mask[r])<.93 or guard[rect][r].any():continue
    q=signal[r]
    if np.mean(q>2)<.81 or np.median(q)<6.2:continue
    yy,xx=np.where(r);yy+=y;xx+=x
    before=old[yy,xx];target=blurred[yy,xx];tone=np.median(target,0)
    if np.percentile(abs(target-tone).mean(1),90)>13 or np.percentile(abs(before-tone).mean(1),98)>34:continue
    if abs(target-tone).mean()>abs(target-before).mean()-2:continue
    d=contour(c,np.array([x,y]))
    if not d:continue
    shapes.append((f'<path id="shade15_{len(shapes)}" d="{d}" fill="{col(tone)}"/>',yy,xx,int(sign),int(key)))
 def build(sh):return s.replace('</svg>',''.join(p[0] for p in sh)+'</svg>')
 if not shapes:return s,base,[]
 trial=render(build(shapes),src);delta=diff(trial,src)-diff(base,src)
 bad=guard|(diff(trial,base)>39)|(delta>17)
 keep=[]
 for z in shapes:
  _,yy,xx,sign,key=z
  if (delta[yy,xx].mean()>-1.6 or bad[max(0,yy.min()-2):yy.max()+3,max(0,xx.min()-2):xx.max()+3].any()):continue
  keep.append(z)
 if not keep:return s,base,[]
 out=build(keep);im=render(out,src)
 if (im[guard]!=base[guard]).any() or diff(im,src).mean()>=diff(base,src).mean():return s,base,[]
 return out,im,[[int(xx.mean()),int(yy.mean()),len(xx),sign,key] for _,yy,xx,sign,key in keep]
