import cv2,numpy as np,torch
from torch import nn
import torch.nn.functional as F
cv2.setNumThreads(1)
def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.SiLU())
class Particles(nn.Module):
 def __init__(self):
  super().__init__()
  self.a=block(4,16);self.b=block(16,32);self.c=block(32,48);self.d=block(80,32);self.e=block(48,16);self.out=nn.Conv2d(16,4,1)
 def forward(self,x):
  a=self.a(x);b=self.b(F.avg_pool2d(a,2));c=self.c(F.avg_pool2d(b,2))
  up=lambda t:F.interpolate(t,scale_factor=2,mode='bilinear',align_corners=False)
  d=self.d(torch.cat([b,up(c)],1))
  return self.out(self.e(torch.cat([a,up(d)],1)))
def features(im):
 a=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f')/255
 return np.stack([a-.5,5*(a-cv2.GaussianBlur(a,(0,0),1.6)),3*(a-cv2.GaussianBlur(a,(0,0),6)),np.ptp(im,axis=2)/255]).astype('f')
def infer(im):
 torch.set_num_threads(4);m=Particles();m.load_state_dict(torch.load('r3.pt',weights_only=True,map_location='cpu'));m.eval()
 with torch.inference_mode():
  h,w=im.shape[:2];x=F.pad(torch.tensor(features(im))[None],(0,-w%4,0,-h%4),'reflect');out=[]
  for y in range(0,h,192):
   j=max(0,y-32);out.append(m(x[:,:,j:y+224])[:,:,y-j:y-j+192].sigmoid())
  return torch.cat(out,2)[0,:,:h,:w].numpy()
