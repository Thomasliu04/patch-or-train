# d3：d2 用同一个颜色还原机身和腿，浅一点的腿还原后太暗、太细，倾角就量偏。改成机身附近按 35、其余按 65 还原
import numpy as np, cv2
BODY = np.array([(-14, 17), (-17, 0), (-17, -10), (17, -10), (17, 0), (14, 17)]) / 30
LEG = np.array([(-2, -8), (2, -8), (2, 8), (-2, 8)]) / 30
def rot(v, a): c, s = np.cos(a), np.sin(a); return v @ np.array([[c, s], [-s, c]])
def fake(px, py, a, leg):                       # px,py：机身中心像素坐标；leg：腿张开的角度
    im = np.zeros((32, 32), np.uint8)
    for q in (*[rot(LEG, i * leg) + [i * 0.85, -0.4] for i in (-1, 1)], BODY):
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
    _, x, y, a, l = best; go(x + u, y + u, a + np.array([-0.06, 0, 0.06]), [0.4, 0.65, 0.9])
    _, x, y, a, l = best; go(x + u / 2, y + u / 2, a + np.array([-0.04, 0, 0.04]), [l])
    return np.array([best[1] + ox, best[2] + oy, best[3]])
def touch(im):                                  # 左腿、右腿最低点的正下方是否是地面（灰度约 90）
    c = np.flatnonzero(im.max(0) > 180); o = []
    for s in (c[:4], c[-4:]):
        b = im[:, s] > 180; r = np.where(b.any(0), 79 - b[::-1].argmax(0), -1).max(); o.append(im[min(r + 2, 79), s].min() > 60)
    return o
K = np.array([0.417, -0.278, 5.0])              # 每次决策的像素位移（和转角）-> 速度单位
def tips(im):                                   # 露半截时：最低点给高度，左右边缘中点给水平位置；只见一条腿时不可信
    r, c = np.nonzero(im > 180); return np.array([(c.min() + c.max()) / 2, r.max() - 4.6, 0]), c.max() - c.min() > 9
class Clean:                                    # 新画面 -> 原来的画面
    def __init__(self, f):
        g = cv2.blur(f, (5, 3)); _, lab = cv2.connectedComponents((g < 122).astype(np.uint8)); low = lab == lab[79, 60]
        top = np.where(low.any(0), low.argmax(0), 80)                            # 每列地面的最高一行
        self.ground = np.arange(80)[:, None] >= top; self.bg = np.where(f < 125, 175, f).astype(np.float32); self.k = np.ones((80, 120), np.float32)
    def __call__(self, f):
        m = cv2.medianBlur(f, 3); out = np.where(self.ground, 90, 0).astype(np.uint8)
        dark = (m < 125) & ~self.ground; n, lab, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
        near = np.zeros((80, 120), bool)
        if n > 1:
            i = 1 + st[1:, 4].argmax()
            if st[i, 4] >= 3: near = cv2.dilate((lab == i).astype(np.uint8), np.ones((5, 5))) > 0
        body = cv2.dilate(cv2.erode((f < 50).astype(np.uint8), np.ones((2, 2))), np.ones((4, 4))) > 0
        a = np.clip((self.bg - f) / (self.bg - np.where(body, 35, 65)), 0, 1); on = near & ~self.ground & (a > 0.15); out[on] = (255 * a[on]).astype(np.uint8)
        free = ~near & ~self.ground; self.k[free] += 1; self.bg[free] += (f[free] - self.bg[free]) / self.k[free]
        return out
class make:
    def __init__(self): self.p = None; self.a = 0; self.lock = False; self.c = None
    def __call__(self, F):
        if self.c is None: self.c = Clean(F[-1]); self.f = self.c(F[-1])
        f = self.c(F[-1]); self.a = self.act(f, self.f); self.f = f; return self.a
    def act(self, f, f0):
        seen = [g.max() > 180 for g in (f, f0)]; full = [s and g[0].max() <= 180 for s, g in zip(seen, (f, f0))]
        if not seen[0]: self.p = None; self.lock = False; return 0
        if self.p is None:
            self.p = fit(f, (0, 0, 0), True) if full[0] else tips(f)[0]; self.v = np.zeros(3); self.n = 0; return 0
        self.n += 1; m = self.a == 2; t = self.p[2]
        v = self.v + [-0.297 * np.sin(t) * m, -0.106 + 0.198 * np.cos(t) * m, 0.2 * (self.a == 1) - 0.2 * (self.a == 3)]
        q = self.p + (self.v + v) / 2 / K
        if full[0] and not self.lock:                                   # 刚露全：重新量，能量两帧就用两帧之差
            self.p = fit(f, q, True); self.v = v
            if full[1]:
                u = (self.p - fit(f0, self.p, False)) * K
                if abs(u[2]) < 1.2: self.v = u; self.lock = True
        elif self.lock and full[0]: d = fit(f, q, False) - q; self.p = q + 0.85 * d; self.v = v + np.array([0.5, 0.5, 0.5]) * d * K
        else:
            self.lock = False; z, wide = tips(f); d = (z - q) * [wide, 1, 0]; self.p = q + 0.6 * d; self.v = v + (1 if self.n == 1 else 0.3) * d * K
        x, y, ang = (self.p[0] - 59.5) / 60, (79.5 - self.p[1]) / 40 - 0.59, self.p[2]; vx, vy, w = self.v; self.s = x, y, ang, vx, vy, w
        if full[0] and abs(x) < 0.25 and any(touch(f)): return 2 if vy < -0.2 else 0
        want = max(-0.3, min(0.3, 0.5 * x + 1.0 * vx))
        tilt = ang - want + 0.5 * w
        fall = -0.1 - 0.25 * max(y, 0) - vy
        if fall > 0 and fall > abs(tilt) - 0.1: return 2
        return 3 if tilt > 0.1 else 1 if tilt < -0.1 else 0
    def info(self): return " ".join("%5.2f" % v for v in self.s) if hasattr(self, "s") else ""
