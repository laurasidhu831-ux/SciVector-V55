import torch,numpy as np,cv2
from torch import nn
from pathlib import Path
D=Path(__file__).resolve().parent
class Scene(nn.Module):
 def __init__(self):
  super().__init__()
  self.enc=nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU())
  self.msg=nn.Sequential(nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
  self.null=nn.Sequential(nn.Linear(16,16),nn.SiLU(),nn.Linear(16,1))
  self.mask=nn.Sequential(nn.Conv2d(4,12,3,padding=1),nn.ReLU(),nn.Conv2d(12,12,3,padding=2,dilation=2),nn.ReLU(),nn.Conv2d(12,12,3,padding=4,dilation=4),nn.ReLU(),nn.Conv2d(12,1,3,padding=1))
 def forward(self,x):
  h=self.enc(x);ends=h.amax(2,keepdim=True);objs=h.amax(1,keepdim=True)
  peer=h.reshape(h.shape[0],-1,2,*h.shape[2:]).flip(2).reshape_as(h)
  s=self.msg(torch.cat([h,ends.expand_as(h),objs.expand_as(h),peer],-1)).squeeze(-1)
  return torch.cat([s,self.null(ends.squeeze(2))],-1)
def features(a,u,b,L):
 # endpoint x object, explicit forward ray and signed clearance
 d=b[...,:2]-a;size=b[...,2:];v=u[...,::-1]*[-1,1]
 z=(d*u).sum(-1);t=abs((d*v).sum(-1));h=(size*abs(v)).sum(-1);w=(size*abs(u)).sum(-1)
 ray=np.where(abs(u)<1e-6,1e-6,u)
 l=(d-size*.5)/ray;r=(d+size*.5)/ray
 entry=np.minimum(l,r).max(-1);exit=np.maximum(l,r).min(-1)
 gap=np.linalg.norm(np.maximum(abs(d)-size*.5,0),axis=-1)
 return np.stack([gap/L,z/L,t/(h+.1),w/L,h/L,np.where(entry<=exit,entry/L,3),exit/L,(t-.5*h)/L],-1).clip(-3,3).astype('f')
