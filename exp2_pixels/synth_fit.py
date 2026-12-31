import sys;sys.path.insert(0,"hl")
from fit import *;import time
from synth_angle import P,H,W,rot as R,B,Lg
r=np.random.default_rng(1);e=[];t=time.time()
for _ in range(60):
    a=r.uniform(-.7,.7);x,y=r.uniform(4,16),r.uniform(6,11);im=np.zeros((H,W),np.uint8)
    for i in(-1,1):cv2.fillPoly(im,[P(R(R(Lg,i*r.uniform(.4,.9))+[i*20/30,-.6],a)+[x,y])],255,cv2.LINE_AA,4)
    cv2.fillPoly(im,[P(R(B,a)+[x,y])],255,cv2.LINE_AA,4)
    f=fit(im,a+r.normal(0,.15));e.append([f[0]-(x*6-.5),f[1]-(80-y*6-.5),f[2]-a])
e=np.array(e);print("rmse px,py,ang",(e**2).mean(0)**.5,"bias",e.mean(0),"ms",(time.time()-t)/60*1e3)
