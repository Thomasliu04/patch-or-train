# p11：状态版有“左右腿是否着地”两个量，画面版一直没有，所以落稳了还在喷，把自己推下坡。
# 改动：看每条腿的最低点下面是不是地面，自己判断着地；任何一条腿着地且在平台上，就只在下落快时刹车
import numpy as np
Y, X = np.mgrid[:80, :120]
S = np.array([60, 40, 1]); R = np.array([0.417, 0.278, 5.0])            # 像素/单位；每次决策位移 -> 速度
def see(im):
    w = np.where(im > 180, im - 180.0, 0)
    p = np.pad(w, 1); e = np.min([p[i:i+80, j:j+120] for i in range(3) for j in range(3)], 0)   # 3x3 腐蚀，去掉细腿
    if e.sum() < 200: e = w
    n = e.sum() + 1e-9; cx, cy = (e * X).sum() / n, (e * Y).sum() / n
    dx, dy = X - cx, Y - cy
    a = -0.5 * np.arctan2(2 * (e * dx * dy).sum(), (e * (dx * dx - dy * dy)).sum())
    return np.array([(cx - 59.5) / 60, (59.5 - cy) / 40 - 0.09, a])
def tips(im):                                   # 露半截时：最低点给高度，左右边缘中点给水平位置
    r, c = np.nonzero(im > 180); return np.array([((c.min() + c.max()) / 2 - 59.5) / 60, (59 - r.max()) / 40, 0]), c.max() - c.min() > 9
def touch(im):                                  # 左腿、右腿最低点的正下方是否是地面（灰度约 90）
    c = np.flatnonzero(im.max(0) > 180); o = []
    for s in (c[:4], c[-4:]):
        b = im[:, s] > 180; j = b.any(0); r = np.where(j, 79 - b[::-1].argmax(0), -1).max(); o.append(im[min(r + 2, 79), s].min() > 60)
    return o
class make:
    def __init__(self): self.p = None; self.a = 0
    def __call__(self, frames): self.a = self.act(frames); return self.a
    def act(self, frames):
        f = frames[-1]; seen = f.max() > 180; full = seen and f[0].max() <= 180
        z, wide = (see(f), 1) if full else tips(f) if seen else (0, 0)
        if not seen: self.p = None; return 0
        if self.p is None: self.p, self.v, self.n = z, np.zeros(3), 0; return 0
        self.n += 1; m = self.a == 2; t = self.p[2]
        v = self.v + [-0.297 * np.sin(t) * m, -0.106 + 0.198 * np.cos(t) * m, 0.2 * (self.a == 1) - 0.2 * (self.a == 3)]
        q = self.p + (self.v + v) / 2 / R / S
        d = (z - q) * [wide, wide or full, full]
        k = 1.0 if self.n == 1 else 0.3                                 # 第一次位移直接当速度
        G = np.array([0.6, 0.6, 0.35]); self.p = q + G * d; self.v = v + k * d * S * R * [1, 1, 1 if self.n == 1 else 0.35]
        (x, y, ang), (vx, vy, w) = self.p, self.v
        if full and y < 0.06 and abs(f.astype(int) - frames[-2]).sum() < 600: self.v = np.zeros(3); return 0
        if full and abs(x) < 0.25 and any(touch(f)): self.v[2] = 0; return 2 if vy < -0.3 else 0
        c = 0.4 if y > 0.35 else 0.2; want = max(-c, min(c, 0.5 * x + 1.0 * vx))
        h = y - 0.03 - max(0, abs(x) - 0.1) - 0.5 * max(0, abs(vx) - 0.15)
        tilt = ang - want + 0.5 * w
        fall = -0.08 - 0.22 * h - vy
        if fall > 0 and fall > 0.7 * abs(tilt) - 0.1: return 2
        return 3 if tilt > 0.13 else 1 if tilt < -0.13 else 0
    def info(self): return "" if self.p is None else " ".join("%5.2f" % v for v in (*self.p, *self.v))
