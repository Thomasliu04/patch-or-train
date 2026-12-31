# p13：p12 露半截时把倾角猜反了，之后只在预测附近找，越追越错。改动：露半截时不修正倾角；刚露全时在大范围里重新找一次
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
    r, c = np.nonzero(im > 180); clip = im[0].max() > 180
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
class make:
    def __init__(self): self.p = np.array([59.5, -0.5, 0.0]); self.v = np.zeros(3); self.a = self.n = 0; self.ok = False
    def __call__(self, frames): self.a = self.act(frames[-1], frames[-2]); return self.a
    def act(self, f, f0):
        self.n += 1; seen = (f > 180).sum() > 8; m = self.a == 2; t = self.p[2]
        v = self.v + [-0.297 * np.sin(t) * m, -0.106 + 0.198 * np.cos(t) * m, 0.2 * (self.a == 1) - 0.2 * (self.a == 3)]
        if self.n == 1: v = self.v
        q = self.p + (self.v + v) / 2 / K
        if not seen: self.p, self.v, self.ok = q, v, False; return 0
        clip = f[0].max() > 180; new = not clip and not self.ok; self.ok = not clip
        d = fit(f, q, new) - q
        if clip: d[2] = 0
        self.p = q + (1 if new else 0.7) * d; k = 0.9 if self.n < 4 else 0.35; self.v = v + d * K * [k, k, 0 if new else 0.35]
        x, y, ang = (self.p[0] - 59.5) / 60, (79.5 - self.p[1]) / 40 - 0.59, self.p[2]; vx, vy, w = self.v; self.s = x, y, ang, vx, vy, w
        on = abs(x) < 0.25 and any(touch(f))
        if on: return 2 if vy < -0.25 and y > 0.02 else 0
        want = max(-0.4, min(0.4, 0.5 * x + 1.0 * vx))
        tilt = ang - want + 0.5 * w
        fall = -0.1 - 0.3 * max(y, 0) - vy
        if fall > 0 and fall > abs(tilt) - 0.1: return 2
        return 3 if tilt > 0.1 else 1 if tilt < -0.1 else 0
    def info(self): return " ".join("%5.2f" % v for v in self.s) if hasattr(self, "s") else ""
