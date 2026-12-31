# p0：先学会“看”。飞船是最亮的一块：重心给位置，形状的长轴给倾角，和上一帧相减给速度。然后直接套用状态版 v4 的控制规则
import numpy as np
Y, X = np.mgrid[:80, :120]
def see(im):
    w = np.where(im > 180, im - 180.0, 0); n = w.sum() + 1e-9
    cx, cy = (w * X).sum() / n, (w * Y).sum() / n
    dx, dy = X - cx, Y - cy
    a = -0.5 * np.arctan2(2 * (w * dx * dy).sum(), (w * (dx * dx - dy * dy)).sum())   # 逆时针为正
    return cx, cy, a
class make:
    def __call__(self, frames):
        x1, y1, a1 = see(frames[-1]); x0, y0, a0 = see(frames[-2])
        x, y = (x1 - 59.5) / 60, (59.5 - y1) / 40 - 0.09
        vx, vy, ang, w = (x1 - x0) * 0.417, (y0 - y1) * 0.278, a1, (a1 - a0) * 5
        self.s = x, y, vx, vy, ang, w
        if y < 0.03 and abs(vy) < 0.05: return 0
        want = max(-0.4, min(0.4, 0.5 * x + 1.0 * vx))
        tilt = ang - want + 0.5 * w
        fall = -0.1 - 0.3 * max(y, 0) - vy
        if fall > 0 and fall > abs(tilt) - 0.1: return 2
        return 3 if tilt > 0.1 else 1 if tilt < -0.1 else 0
    def info(self): return " ".join("%5.2f" % v for v in self.s)
