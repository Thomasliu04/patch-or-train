# v2：v1 不翻了，但初速度带来的横向漂移没人管。让目标倾角跟着位置和横向速度走，朝落点方向歪
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    want = max(-0.4, min(0.4, 0.5 * x + 1.0 * vx))
    tilt = ang - want + 0.5 * w
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 2 if vy < -0.3 else 0
