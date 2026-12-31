# 用模板量飞船的位置和倾角：画一个假飞船去对画面，找最像的（粗找一遍，再细找一遍）
import numpy as np, cv2
BODY = np.array([(-14, 17), (-17, 0), (-17, -10), (17, -10), (17, 0), (14, 17)]) / 30
LEG = np.array([(-2, -8), (2, -8), (2, 8), (-2, 8)]) / 30
def rot(v, a): c, s = np.cos(a), np.sin(a); return v @ np.array([[c, s], [-s, c]])
def fake(px, py, a, leg):                       # px,py 为机身中心的像素坐标
    im = np.zeros((32, 32), np.uint8)
    for q in (*[rot(LEG, i * leg) + [i * 0.67, -0.6] for i in (-1, 1)], BODY):
        v = rot(q, a) * [6, -6] + [px, py]
        cv2.fillPoly(im, [np.round(v * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return im
def fit(im, guess):                             # guess: 倾角的预测值
    r, c = np.nonzero(im > 180); mx, my = c.mean(), r.mean()
    ox, oy = int(mx) - 16, int(my) - 16
    p = np.pad(im, 32)[oy + 32:oy + 64, ox + 32:ox + 64].astype(float); p[p <= 180] = 0
    best = (1e18,)
    def go(xs, ys, As, legs):
        nonlocal best
        for a in As:
            for x in xs:
                for y in ys:
                    for l in legs:
                        t = fake(x, y, a, l).astype(float); t[t <= 180] = 0
                        s = ((t - p) ** 2).sum()
                        if s < best[0]: best = (s, x, y, a, l)
    x, y = mx - ox, my - oy; u = np.array([-0.5, 0, 0.5])
    for a in guess + np.linspace(-0.5, 0.5, 9):                        # 机身中心在整体重心上方约 0.8 像素
        go([x - 0.8 * np.sin(a)], [y - 0.8 * np.cos(a)], [a], [0.6])
    _, x, y, a, l = best; go(x + u, y + u, a + np.array([-0.06, 0, 0.06]), [0.45, 0.8])
    _, x, y, a, l = best; go(x + u / 2, y + u / 2, a + np.array([-0.04, 0, 0.04]), [l])
    return best[1] + ox, best[2] + oy, best[3]
