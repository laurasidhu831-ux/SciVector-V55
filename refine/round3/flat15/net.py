from pathlib import Path
import torch,json,numpy as np,cv2
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
torch.set_num_threads(4)
class Separate(nn.Module):
 def __init__(self):
  super().__init__()
  self.low=nn.Sequential(nn.Conv2d(4,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,12,3,padding=1),nn.SiLU())
  self.deep=nn.Sequential(nn.MaxPool2d(2),nn.Conv2d(12,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,20,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(20,20,3,padding=3,dilation=3),nn.SiLU())
  self.final=nn.Sequential(nn.Conv2d(32,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,2,1))
 def forward(self,x):
  a=self.low(x);b=self.deep(a)
  return self.final(torch.cat([a,F.interpolate(b,scale_factor=2,mode='bilinear',align_corners=False)],1))
