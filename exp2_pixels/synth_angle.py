"""合成图校准：自己画“机身+会晃的两条腿”，比较几种量倾角的办法。不用环境，也不用真实状态。"""
import sys;sys.path.insert(0,"hl")
import numpy as np,cv2;from pixenv import P,H,W
from hl import p8
B=np.array([(-14,17),(-17,0),(-17,-10),(17,-10),(17,0),(14,17)])/30;Lg=np.array([(-2,-8),(2,-8),(2,8),(-2,8)])/30
def rot(v,a):c,s=np.cos(a),np.sin(a);return v@np.array([[c,s],[-s,c]])
def img(x,y,a,sw):
    im=np.zeros((H,W),np.uint8)
    for i,s in zip((-1,1),sw): cv2.fillPoly(im,[P(rot(rot(Lg,i*.05+s)+[i*20/30,-.6],a)+[x,y])],255,cv2.LINE_AA,4)
    cv2.fillPoly(im,[P(rot(B,a)+[x,y])],255,cv2.LINE_AA,4);return im
T=np.linspace(-1.2,1.2,97)
def tmpl():                                       # 模板：不同倾角的机身，居中在 15x15 窗口
    out=[]
    for a in T:
        im=img(10,6.75,a,(.4,.4))/255.;out.append(im[31:47,51:69].copy())
    return np.array(out)
Y,X=np.mgrid[:80,:120]
def mom(im,er):
    w=np.where(im>180,im-180.,0)
    if er:p=np.pad(w,1);w=np.min([p[i:i+80,j:j+120] for i in range(3) for j in range(3)],0)
    n=w.sum();cx,cy=(w*X).sum()/n,(w*Y).sum()/n;dx,dy=X-cx,Y-cy
    return -.5*np.arctan2(2*(w*dx*dy).sum(),(w*(dx*dx-dy*dy)).sum()),cx,cy
def third(im):   # 机身重心相对整体重心的方向（机身在上、腿在下）
    _,ax,ay=mom(im,0);_,bx,by=mom(im,1);return np.arctan2(-(bx-ax),-(by-ay))
def fit(im,C):    # 模板匹配：在 (位置,倾角) 上找最像的
    _,cx,cy=mom(im,0);return C(im,cx,cy)
r=np.random.default_rng(0);E={k:[] for k in("moment","erode","3rd","fit")}
def C(im,cx,cy):
    best=(1e18,0);g=im.astype(float);g[g<=180]=0;x0,y0=(cx+.5)/6,(80-cy-.5)/6
    for a in np.linspace(-1.2,1.2,49):
        for ox in (0,):
            d=rot(np.array([[0,.12]]),a)[0]
            t=img(x0+d[0],y0+d[1],a,(.3,-.3)).astype(float);t[t<=180]=0;s=((t-g)**2).sum()
            if s<best[0]:best=(s,a)
    return best[1]
for _ in range(60):
    a=r.uniform(-.7,.7);im=img(r.uniform(4,16),r.uniform(6,11),a,r.uniform(-.3,.7,2)*[1,-1])
    E["moment"].append(mom(im,0)[0]-a);E["erode"].append(mom(im,1)[0]-a);E["3rd"].append(third(im)-a);E["fit"].append(fit(im,C)-a)
for k,v in E.items():v=np.array(v);print(k,"rmse %.3f max %.2f bias %.3f"%((v**2).mean()**.5,abs(v).max(),v.mean()))
