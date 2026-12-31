# p14：p13 刚露全时位置一跳，被当成 -2.03 的速度。改动：连续两帧都露全才开始跟踪，两帧各量一次、相减得初速度；之前只看腿尖，掉得快就刹车。控制参数沿用 p8
import numpy as np, cv2
BODY = np.array([(-14, 17), (-17, 0), (-17, -10), (17, -10), (17, 0), (14, 17)]) / 30
LEG = np.array([(-2, -8), (2, -8), (2, 8), (-2, 8)]) / 30
def rot(v, a): c, s = np.cos(a), np.sin(a); return v @ np.array([[c, s], [-s, c]])
def fake(px, py, a, leg):                       # px,py：机身中心像素坐标；leg：腿张开的角度
    im = np.zeros((32, 32), np.uint8)
    for q in (*[rot(LEG, i * leg) + [i * 0.67, -0.6] for i in (-1, 1)], BODY):
        v = rot(q, a) * [6, -6] + [px, py]
        cv2.fillPoly(im, [np.round(v * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return im
def fit(im, g, wide):                           # g：预测的 (px, py, 倾角)；wide：大范围找
    r, c = np.nonzero(im > 180); clip = False
    mx, my = (g[0], g[1]) if clip else (c.mean(), r.mean())
    ox, oy = int(np.clip(mx, 0, 119)) - 16, int(np.clip(my, -9, 79)) - 16
    p = np.pad(im, 32)[oy + 32:oy + 64, ox + 32:ox + 64].astype(float); p[p <= 180] = 0
    best = (1e18, mx - ox, my - oy, g[2], 0.6)
    def go(xs, ys, As, legs):
        nonlocal best
        for a in As:
            for x in xs:
                for y in ys:
                    for l in legs:
                        t = fake(x, y, a, l).astype(float); t[t <= 180] = 0; t[:max(0, -oy)] = 0; t[:, :max(0, -ox)] = 0
                        s = ((t - p) ** 2).sum()
                        if s < best[0]: best = (s, x, y, a, l)
    x, y = mx - ox, my - oy; u = np.array([-0.5, 0, 0.5])
    if clip: go(x + 2 * u, y + 2 * u, g[2] + np.array([-0.2, 0, 0.2]), [0.6])
    else:
        for a in (np.linspace(-1.4, 1.4, 23) if wide else g[2] + np.linspace(-0.5, 0.5, 9)): go([x - 0.8 * np.sin(a)], [y - 0.8 * np.cos(a)], [a], [0.6])
    _, x, y, a, l = best; go(x + u, y + u, a + np.array([-0.06, 0, 0.06]), [0.45, 0.8])
    _, x, y, a, l = best; go(x + u / 2, y + u / 2, a + np.array([-0.04, 0, 0.04]), [l])
    return np.array([best[1] + ox, best[2] + oy, best[3]])
def touch(im):                                  # 左腿、右腿最低点的正下方是否是地面（灰度约 90）
    c = np.flatnonzero(im.max(0) > 180); o = []
    for s in (c[:4], c[-4:]):
        b = im[:, s] > 180; r = np.where(b.any(0), 79 - b[::-1].argmax(0), -1).max(); o.append(im[min(r + 2, 79), s].min() > 60)
    return o
K = np.array([0.417, -0.278, 5.0])              # 每次决策的像素位移（和转角）-> 速度单位
def low(im):
    r = np.flatnonzero(im.max(1) > 180); return r[-1] if len(r) else -9
class make:
    def __init__(self): self.p = None; self.a = 0
    def __call__(self, frames): self.a = self.act(frames); return self.a
    def act(self, F):
        f, f0 = F[-1], F[-2]
        if any(g[0].max() > 180 or g.max() < 180 for g in (f, f0)):
            self.p = None; return 2 if low(F[-3]) >= 0 and low(f) - low(F[-3]) > 2 else 0
        if self.p is None: self.p = fit(f, (0, 0, 0), True); self.v = (self.p - fit(f0, self.p, False)) * K
        else:
            m = self.a == 2; t = self.p[2]
            v = self.v + [-0.297 * np.sin(t) * m, -0.106 + 0.198 * np.cos(t) * m, 0.2 * (self.a == 1) - 0.2 * (self.a == 3)]
            q = self.p + (self.v + v) / 2 / K; d = fit(f, q, False) - q
            self.p = q + 0.7 * d; self.v = v + 0.35 * d * K
        x, y, ang = (self.p[0] - 59.5) / 60, (79.5 - self.p[1]) / 40 - 0.59, self.p[2]; vx, vy, w = self.v; self.s = x, y, ang, vx, vy, w
        if abs(x) < 0.25 and any(touch(f)): return 2 if vy < -0.25 and y > 0.02 else 0
        want = max(-0.4, min(0.4, 0.5 * x + 1.0 * vx))
        tilt = ang - want + 0.5 * w
        fall = -0.08 - 0.22 * max(y, 0) - vy
        if fall > 0 and fall > 0.7 * abs(tilt) - 0.1: return 2
        return 3 if tilt > 0.1 else 1 if tilt < -0.1 else 0
    def info(self): return " ".join("%5.2f" % v for v in self.s) if hasattr(self, "s") else ""
