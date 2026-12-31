# g14_v7（重力 -14）：v6 剩下的失败是带着横向速度落在平台边缘，关机后滑下坡。
# 横向速度没消掉时先别落地（按偏移和横向速度抬高“地面”），滑到平台外也不关机
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    if (l or r) and abs(x) < 0.15: return 2 if vy < -0.1 else 0
    want = max(-0.2, min(0.2, 0.3 * x + 0.6 * vx))
    tilt = ang - want + 0.5 * w
    h = y - max(0, abs(x) - 0.1) - 0.5 * max(0, abs(vx) - 0.1)
    fall = -0.1 - 0.25 * h - vy
    if fall > 0 and fall > 2 * (abs(tilt) - 0.1): return 2
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 0
