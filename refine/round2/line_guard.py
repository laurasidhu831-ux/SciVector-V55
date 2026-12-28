import cv2,numpy as np
from skimage.morphology import skeletonize
def lost(src,old,new):
 g,a,b=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (src,old,new)]
 fg=(g<100).astype('uint8')
 thin=skeletonize(fg.astype(bool))&(cv2.distanceTransform(fg,cv2.DIST_L2,5)<2.2)
 return thin&(a<=148)&(b>148)
def guard(src,old,new,items,render):
 # Remove every added ellipse overlapping a newly lost thin dark centerline pixel
 removed=0
 for _ in range(3):
  bad=lost(src,old,new)
  if not bad.any():break
  left=[]
  for it in items:
   x,y,rx,ry=it[2][:4];x=int(x);y=int(y);r=int(np.ceil(max(rx,ry)))+2
   if bad[max(0,y-r):y+r+1,max(0,x-r):x+r+1].any():removed+=1
   else:left.append(it)
  items=left
  _,_,new=render(items)
 if lost(src,old,new).any():return [],len(items)+removed
 return items,removed
