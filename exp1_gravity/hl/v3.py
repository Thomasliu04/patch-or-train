# v3：v2 横向管住了，9/10 局是触地太快撞毁。允许的下落速度随高度收紧，越低越慢；腿着地后不再扶正
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    if l or r: return 2 if vy < -0.1 else 0
    want = max(-0.4, min(0.4, 0.5 * x + 1.0 * vx))
    tilt = ang - want + 0.5 * w
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 2 if vy < -0.1 - 0.3 * max(y, 0) else 0
