import cv2,numpy as np,torch
from torch import nn
cv2.setNumThreads(1)
def net():
 layers=[];c=4
 for d in (1,1,2,3,4,2,1):
  layers.extend([nn.Conv2d(c,24,3,padding=d,dilation=d),nn.SiLU()]);c=24
 return nn.Sequential(*layers,nn.Conv2d(c,3,1))
def feat(rgb):
 g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('float32')/255
 return np.stack([g-.5,(g-cv2.GaussianBlur(g,(0,0),1.4))*6,(g-cv2.GaussianBlur(g,(0,0),5))*3,np.ptp(rgb,axis=2)/255],0).astype('float32')
def detect(im,path='detail.pt'):
 m=net();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));m.eval()
 torch.set_num_threads(4)
 with torch.inference_mode():
  a=torch.tensor(feat(im))[None];out=[]
  for y in range(0,im.shape[0],160):
   start=max(0,y-16);out.append(m(a[:,:,start:y+176])[:,:,y-start:y-start+160].sigmoid())
  return torch.cat(out,2)[0].numpy()
