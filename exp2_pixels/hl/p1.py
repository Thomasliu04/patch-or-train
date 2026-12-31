# p1：p0 最惨的一局是飞船从画面顶端飞出去，或只露半截，位置和倾角全算错。露不全时先不动作，等两帧都看全再控制
import numpy as np
Y, X = np.mgrid[:80, :120]
def see(im):
    w = np.where(im > 180, im - 180.0, 0); n = w.sum() + 1e-9
    cx, cy = (w * X).sum() / n, (w * Y).sum() / n
    dx, dy = X - cx, Y - cy
    a = -0.5 * np.arctan2(2 * (w * dx * dy).sum(), (w * (dx * dx - dy * dy)).sum())   # 逆时针为正
    return cx, cy, a
class make:
    s = (0,) * 6
    def __call__(self, frames):
        if any(f[0].max() > 180 or f.max() < 180 for f in frames[-2:]): return 0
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
