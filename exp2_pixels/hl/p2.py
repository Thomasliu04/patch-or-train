# p2：p1 等飞船露全的时候一直自由落体，看全时已经太快；之后又歪过头（到 0.8），刹不住。
# 改动：露半截时用最低的亮点估计下落速度，先刹车；倾角上限 0.4 收到 0.2；扶正优先级调高
import numpy as np
Y, X = np.mgrid[:80, :120]
def see(im):
    w = np.where(im > 180, im - 180.0, 0); n = w.sum() + 1e-9
    cx, cy = (w * X).sum() / n, (w * Y).sum() / n
    dx, dy = X - cx, Y - cy
    a = -0.5 * np.arctan2(2 * (w * dx * dy).sum(), (w * (dx * dx - dy * dy)).sum())   # 逆时针为正
    return cx, cy, a
def low(im):                                  # 飞船最低点（行号）；看不见返回 -9
    r = np.flatnonzero(im.max(1) > 180); return r[-1] if len(r) else -9
class make:
    s = (0,) * 6
    def __call__(self, frames):
        if any(f[0].max() > 180 or f.max() < 180 for f in frames[-2:]):
            return 2 if low(frames[-3]) >= 0 and low(frames[-1]) - low(frames[-3]) > 3 else 0
        x1, y1, a1 = see(frames[-1]); x0, y0, a0 = see(frames[-2])
        x, y = (x1 - 59.5) / 60, (59.5 - y1) / 40 - 0.09
        vx, vy, ang, w = (x1 - x0) * 0.417, (y0 - y1) * 0.278, a1, (a1 - a0) * 5
        self.s = x, y, vx, vy, ang, w
        if y < 0.03 and abs(vy) < 0.05: return 0
        want = max(-0.2, min(0.2, 0.3 * x + 0.6 * vx))
        tilt = ang - want + 0.5 * w
        fall = -0.1 - 0.3 * max(y, 0) - vy
        if fall > 0 and fall > 2 * (abs(tilt) - 0.1): return 2
        return 3 if tilt > 0.1 else 1 if tilt < -0.1 else 0
    def info(self): return " ".join("%5.2f" % v for v in self.s)
