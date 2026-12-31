# p4：p3 一边扶正一边越来越歪。核对后发现是“看”不准：细腿会晃，带偏了长轴，倾角误差到 0.1~0.2，相减得到的转速更乱。
# 改动：先腐蚀掉细腿只看机身；速度不再直接相减，而是“按上一个动作预测，再用画面修正”（卡尔曼滤波的简化版）
import numpy as np
Y, X = np.mgrid[:80, :120]
def see(im):
    w = np.where(im > 180, im - 180.0, 0)
    p = np.pad(w, 1); e = np.min([p[i:i+80, j:j+120] for i in range(3) for j in range(3)], 0)   # 3x3 腐蚀
    if e.sum() < 200: e = w
    n = e.sum() + 1e-9; cx, cy = (e * X).sum() / n, (e * Y).sum() / n
    dx, dy = X - cx, Y - cy
    a = -0.5 * np.arctan2(2 * (e * dx * dy).sum(), (e * (dx * dx - dy * dy)).sum())
    return np.array([(cx - 59.5) / 60, (59.5 - cy) / 40 - 0.09, a])
def low(im):
    r = np.flatnonzero(im.max(1) > 180); return r[-1] if len(r) else -9
class make:
    def __init__(self): self.p = None; self.a = 0
    def __call__(self, frames): self.a = self.act(frames); return self.a
    def act(self, frames):
        if any(f[0].max() > 180 or f.max() < 180 for f in frames[-2:]):
            self.p = None
            return 2 if low(frames[-3]) >= 0 and low(frames[-1]) - low(frames[-3]) > 2 else 0
        z = see(frames[-1]); R = np.array([0.417, 0.278, 5.0])          # 每次决策的位移 -> 速度单位
        if self.p is None: self.p, self.v = z, (z - see(frames[-2])) * [60, 40, 1] * R
        else:
            m = self.a == 2; t = self.p[2]
            v = self.v + [-0.297 * np.sin(t) * m, -0.106 + 0.198 * np.cos(t) * m, 0.2 * (self.a == 1) - 0.2 * (self.a == 3)]
            q = self.p + (self.v + v) / 2 / R * [1/60, 1/40, 1] * 1
            d = z - q; self.p = q + 0.6 * d; self.v = v + 0.3 * d * [60, 40, 1] * R
        (x, y, ang), (vx, vy, w) = self.p, self.v
        if y < 0.03 and abs(vy) < 0.05: return 0
        want = max(-0.3, min(0.3, 0.5 * x + 1.0 * vx))
        tilt = ang - want + 0.5 * w
        fall = -0.1 - 0.3 * max(y, 0) - vy
        if fall > 0 and fall > abs(tilt) - 0.1: return 2
        return 3 if tilt > 0.1 else 1 if tilt < -0.1 else 0
    def info(self): return "" if self.p is None else " ".join("%5.2f" % v for v in (*self.p, *self.v))
