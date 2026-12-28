import cv2,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
def pairs(f,roi):
 x,y,w,h=roi
 images=[cv2.GaussianBlur(cv2.imread(str(f/(k+'.png')),0).astype('f'),(0,0),1.3)[y:y+h,x:x+w] for k in ('original','old','new')]
 a=images[0];peak=(a==cv2.dilate(a,np.ones((9,9),'uint8')))&(a>70)&((a-cv2.GaussianBlur(a,(0,0),5))>4)
 pts=np.array(np.where(peak)).T
 res=[]
 for i,j in sorted(cKDTree(pts).query_pairs(22)):
  if np.linalg.norm(pts[i]-pts[j])<9:continue
  line=np.linspace(pts[i],pts[j],25).round().astype(int)
  vals=np.array([im[tuple(line.T)] for im in images]);dip=np.minimum(vals[:,0],vals[:,-1])-vals[:,5:-5].min(1)
  if dip[0]>=14:res.append(dip)
 d=np.array(res);return len(d),(d>=10).sum(0).tolist(),abs(d-d[:,0:1]).mean(0).tolist()
