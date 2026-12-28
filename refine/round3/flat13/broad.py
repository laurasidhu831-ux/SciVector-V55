from flat13.scene import *
def broad(src,e,key,bg):
 a,b,w,h,L,c=e;u=norm(b-a);v=perp(u);mid=b-u*L
 if min(w,h)<9 or np.linalg.norm(a-mid)<12:return
 defs='';paths=''
 for i,(x,y,width) in enumerate([(a,mid,w),(mid,b,h)]):
  p=np.linspace(.08,.86,28)
  tones=sample(src,x+(y-x)*p[:,None]).astype(float)
  if np.max(np.linalg.norm(np.diff(tones,axis=0),axis=1))>29 or np.linalg.norm(tones.mean(0)-bg)<55:return
  f=np.polyfit(p,tones,1)
  if np.std(tones-p[:,None]*f[0],0).mean()>6:return
  left=f[1];right=f[0]+f[1]
  if np.linalg.norm(right-left)<18:return
  k=f'{key}_plane{i}'
  defs+=f'<linearGradient id="{k}" gradientUnits="userSpaceOnUse" x1="{x[0]}" y1="{x[1]}" x2="{y[0]}" y2="{y[1]}"><stop stop-color="{col(left)}"/><stop offset="1" stop-color="{col(right)}"/></linearGradient>'
  shape=[x-v*width/2,x+v*width/2,y+v*width/2,y-v*width/2] if not i else [x-v*width/2,x+v*width/2,y]
  paths+=f'<path d="{polygon(shape)}" fill="url(#{k})"/>'
 return f'<defs>{defs}</defs><path d="{polygon(head(*e[:5]))}" fill="{col(bg)}" stroke="{col(bg)}" stroke-width="2.3" stroke-linejoin="round"/>'+paths
