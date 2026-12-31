# p3：p2 把扶正排在刹车前面，一扶正就几步不刹，最后都砸下来。改回“谁急先做谁”；露半截时更早刹车；转动阻尼加大；
# 画面差分得到的是上一段的平均速度，慢半拍，所以往前推半步再用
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
            return 2 if low(frames[-3]) >= 0 and low(frames[-1]) - low(frames[-3]) > 2 else 0
        x1, y1, a1 = see(frames[-1]); x0, y0, a0 = see(frames[-2])
        x, y = (x1 - 59.5) / 60, (59.5 - y1) / 40 - 0.09
        vx, vy, ang, w = (x1 - x0) * 0.417, (y0 - y1) * 0.278, a1, (a1 - a0) * 5
        self.s = x, y, vx, vy, ang, w
        if y < 0.03 and abs(vy) < 0.05: return 0
        want = max(-0.2, min(0.2, 0.3 * x + 0.7 * vx))
        tilt = ang + 0.1 * w - want + 0.6 * w
        fall = -0.1 - 0.25 * max(y, 0) - vy
        if fall > 0 and fall > abs(tilt) - 0.15: return 2
        return 3 if tilt > 0.1 else 1 if tilt < -0.1 else 0
    def info(self): return " ".join("%5.2f" % v for v in self.s)
