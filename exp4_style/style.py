"""实验四的新画面“白天”：物理不变，只换画法。在任何一方开始调整之前定下，之后不再改。
原来：黑天、灰地、亮飞船，没有噪声。现在：亮而有渐变的天空、每局不同的云、有纹理的地面、深色飞船（机身和腿深浅不同）、每帧都有噪声。"""
import sys,os;sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"../exp2_pixels"))
from pixenv import *
def background(u,rng):
    im=np.repeat(np.linspace(150,205,H)[:,None],W,1).astype(np.float32)      # 天空：上暗下亮
    for _ in range(4):                                                      # 云
        c=np.zeros((H,W),np.float32);x,y=rng.uniform(0,W),rng.uniform(0,45)
        for _ in range(4): cv2.ellipse(c,(int(x+rng.uniform(-9,9)),int(y+rng.uniform(-3,3))),(int(rng.uniform(5,12)),int(rng.uniform(3,6))),0,0,360,1,-1)
        c=cv2.GaussianBlur(c,(0,0),1.5);im+=c*(245-im)*.8
    m=np.zeros((H,W),np.uint8)
    for p in u.sky_polys: cv2.fillPoly(m,[P([p[0],p[1],(p[1][0],-1),(p[0][0],-1)])],255,cv2.LINE_AA,SH)
    g=95+cv2.GaussianBlur(rng.normal(0,1,(H,W)).astype(np.float32),(0,0),1)*45;m=m/255
    return np.clip(im*(1-m)+g*m,0,255).astype(np.uint8)
def draw_day(u,bg,rng):
    im=bg.copy()
    for x in (u.helipad_x1,u.helipad_x2): cv2.fillPoly(im,[P([(x,u.helipad_y+50/30),(x,u.helipad_y+40/30),(x+25/30,u.helipad_y+45/30)])],235,cv2.LINE_AA,SH)
    for b,v in ((u.legs[0],65),(u.legs[1],65),(u.lander,35)):
        for f in b.fixtures: cv2.fillPoly(im,[P([b.transform*q for q in f.shape.vertices])],v,cv2.LINE_AA,SH)
    return np.clip(im+rng.normal(0,6,im.shape),0,255).astype(np.uint8)
class Day(Pixels):
    def reset(s,**k):
        _,i=s.env.reset(**k);u=s.unwrapped;s.g=np.random.default_rng(abs(hash(tuple(round(p[0][1],6) for p in u.sky_polys)))%2**32)   # 云和噪声由地形决定，同一种子每次相同
        s.bg=background(u,s.g);f=draw_day(u,s.bg,s.g);s.q=deque([f]*4,4);return np.stack(s.q),i
    def step(s,a):
        o,r,t,c,i=s.env.step(a);s.q.append(draw_day(s.unwrapped,s.bg,s.g));return np.stack(s.q),r,t,c,i
def make_day(): e=gym.make("LunarLander-v3");e.unwrapped.gravity=-10.0;return Day(Skip(e,4))
