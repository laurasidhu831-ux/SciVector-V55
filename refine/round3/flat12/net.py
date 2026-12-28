from pathlib import Path
import torch,numpy as np
from torch import nn
D=Path(__file__).resolve().parent
class Relation(nn.Module):
 def __init__(self):
  super().__init__()
  self.obj=nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU())
  self.rank=nn.Sequential(nn.Linear(72,32),nn.SiLU(),nn.Linear(32,1))
  self.none=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
  self.layer=nn.Sequential(nn.Linear(13,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,3))
 def forward(self,x):
  h=self.obj(x);ctx=torch.cat([h.amax(-2),h.mean(-2)],-1)
  scores=self.rank(torch.cat([h,ctx.unsqueeze(-2).expand_as(ctx[...,None,:].expand(*h.shape[:-1],48))],-1)).squeeze(-1)
  return torch.cat([scores,self.none(ctx)],-1)
