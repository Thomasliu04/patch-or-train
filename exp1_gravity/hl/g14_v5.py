# g14_v5（重力 -14）：v4 为了横移歪到 0.57 弧度，主引擎竖直分量不够，刹不住。倾角上限 0.4 收到 0.2，刹车提前
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    if l or r: return 2 if vy < -0.1 else 0
    want = max(-0.2, min(0.2, 0.5 * x + 1.0 * vx))
    tilt = ang - want + 0.5 * w
    fall = -0.1 - 0.25 * max(y, 0) - vy
    if fall > 0 and fall > abs(tilt) - 0.1: return 2
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 0
