# g14_v8（重力 -14）：v7 的新规则帮了倒忙：双腿已经落在平台边缘(|x|≈0.15~0.2)，代码却还在开引擎，把自己掀翻。关机范围放宽到 0.22；横向再多一点阻尼
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    if (l or r) and abs(x) < 0.22: return 2 if vy < -0.1 else 0
    want = max(-0.2, min(0.2, 0.25 * x + 0.7 * vx))
    tilt = ang - want + 0.5 * w
    h = y - max(0, abs(x) - 0.1) - 0.5 * max(0, abs(vx) - 0.1)
    fall = -0.1 - 0.25 * h - vy
    if fall > 0 and fall > 2 * (abs(tilt) - 0.1): return 2
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 0
