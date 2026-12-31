# g2_v6（重力 -2）：v5 剩下的失败是落在平台外的坡上，再慢慢滑走。
# 离平台中心远时先别下降（按水平距离抬高“地面”），横向修正的触发门槛也放低
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    if (l or r) and abs(x) < 0.2: return 2 if vy < -0.1 else 0
    need = 0.5 * x + 1.0 * vx
    want = max(-0.4, min(0.4, need))
    tilt = ang - want + 0.5 * w
    h = y - max(0, abs(x) - 0.1)
    fall = -0.1 - 0.3 * h - vy
    if fall > 0 and fall > abs(tilt) - 0.1: return 2
    if abs(need) > 0.15 and ang * need > 0 and abs(ang) > 0.1 and vy < 0.1: return 2
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 0
