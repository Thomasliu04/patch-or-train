# g14_v9（重力 -14）：v8 的失败又是左右摆，加大的横向增益是退步，退回 v7 的增益；只保留“双腿在平台边缘就关机”
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    if (l or r) and abs(x) < 0.22: return 2 if vy < -0.1 else 0
    want = max(-0.2, min(0.2, 0.3 * x + 0.6 * vx))
    tilt = ang - want + 0.5 * w
    h = y - max(0, abs(x) - 0.1) - 0.5 * max(0, abs(vx) - 0.1)
    fall = -0.1 - 0.25 * h - vy
    if fall > 0 and fall > 2 * (abs(tilt) - 0.1): return 2
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 0
