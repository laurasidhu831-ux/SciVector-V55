from pathlib import Path
import numpy as np,cv2, torch
from torch import nn
cv2.setNumThreads(1)
def model():
 return nn.Sequential(nn.Conv2d(1,12,5,2,2),nn.ReLU(),nn.Conv2d(12,20,3,2,1),nn.ReLU(),nn.Conv2d(20,28,3,2,1),nn.ReLU(),nn.Flatten(),nn.Linear(28*4*4,48),nn.ReLU(),nn.Linear(48,3))
# 32 x 32 oriented ink patches. A head points right with the tip at x=25.
