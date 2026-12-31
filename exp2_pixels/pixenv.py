"""画面版 LunarLander：同一套物理，观测换成 120x80 灰度图。
自带渲染太慢（约 140 帧/秒），这里用同样的几何形状直接画小图；不画喷气粒子。"""
import cv2,gymnasium as gym,numpy as np
from collections import deque
W,H=120,80;K=W/20.0          # 世界宽 20，高 13.33；K = 每单位像素数
SH=4;F=1<<SH                 # cv2 亚像素精度
def P(v): return np.round(np.array([(x*K-.5,H-y*K-.5) for x,y in v])*F).astype(np.int32)
def draw(u):
    im=np.zeros((H,W),np.uint8)
    for p in u.sky_polys: 
        q=[(p[0][0],p[0][1]),(p[1][0],p[1][1]),(p[1][0],-1),(p[0][0],-1)]
        cv2.fillPoly(im,[P(q)],90,cv2.LINE_AA,SH)
    for x in (u.helipad_x1,u.helipad_x2):               # 两面旗
        cv2.fillPoly(im,[P([(x,u.helipad_y+50/30),(x,u.helipad_y+40/30),(x+25/30,u.helipad_y+45/30)])],170,cv2.LINE_AA,SH)
    for b in u.legs+[u.lander]:
        for f in b.fixtures: cv2.fillPoly(im,[P([b.transform*v for v in f.shape.vertices])],255,cv2.LINE_AA,SH)
    return im
class Skip(gym.Wrapper):
    """每个动作保持 k 帧，奖励相加。"""
    def __init__(s,e,k): super().__init__(e);s.k=k
    def step(s,a):
        R=0
        for _ in range(s.k):
            o,r,t,c,i=s.env.step(a);R+=r;s.phys=getattr(s,"phys",0)+1
            if t or c:break
        return o,R,t,c,dict(i,last_r=r)
class Pixels(gym.Wrapper):
    """观测 = 最近 4 次决策时的画面，(4,80,120) uint8，最新的在最后。"""
    def __init__(s,e):
        super().__init__(e);s.observation_space=gym.spaces.Box(0,255,(4,H,W),np.uint8)
    def reset(s,**k):
        _,i=s.env.reset(**k);f=draw(s.unwrapped);s.q=deque([f]*4,4);return np.stack(s.q),i
    def step(s,a):
        o,r,t,c,i=s.env.step(a);s.q.append(draw(s.unwrapped));return np.stack(s.q),r,t,c,i
def make(pix,k,g=-10.0):
    e=gym.make("LunarLander-v3");e.unwrapped.gravity=float(g);e=Skip(e,k);return Pixels(e) if pix else e
