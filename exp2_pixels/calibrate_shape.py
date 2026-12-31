"""用训练画面自己标定假飞船的腿：只看画面残差，不用真实状态。"""
import sys;sys.path.insert(0,"hl")
from pixenv import *;import p18 as M
def frames():
    S=[];n=0
    for sd in (341,345,352):
        e=make(1,4);o,_=e.reset(seed=sd);e.env.phys=0
        for i in range(60):
            o,R,t,c,_=e.step([0,2,0,1,2,3,2][i%7]);f=o[-1]
            if t:break
            if f.max()>180 and f[0].max()<=180 and np.nonzero(f>180)[0].max()<48:S.append(f)
        n+=e.env.phys
    print("phys steps",n,"frames",len(S));return S
S=frames();S=S[::max(1,len(S)//14)]
def setleg(lx,ly):
    def fake(px,py,a,leg):
        im=np.zeros((32,32),np.uint8)
        for q in (*[M.rot(M.LEG,i*leg)+[i*lx,-ly] for i in(-1,1)],M.BODY):
            v=M.rot(q,a)*[6,-6]+[px,py];cv2.fillPoly(im,[np.round(v*16).astype(np.int32)],255,cv2.LINE_AA,4)
        return im
    M.fake=fake
def res():
    r=[]
    for f in S:
        x,y,a=M.fit(f,(0,0,0),True);ox,oy=int(x)-16,int(y)-16;b=np.pad(f,32)[oy+32:oy+64,ox+32:ox+64].astype(float);b[b<=180]=0
        r.append(min(((np.where((k:=M.fake(x-ox,y-oy,a,l).astype(float))>180,k,0)-b)**2).mean() for l in (.4,.5,.65,.8,.9)))
    return np.mean(r)**.5
out=[]
for lx in (.8,.88,.96):
    for ly in (.35,.42,.5): setleg(lx,ly);out.append((round(res(),1),lx,ly))
print(sorted(out)[:6],"\n",sorted(out)[-2:])
