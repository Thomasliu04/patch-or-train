# g14_v6（重力 -14）：v5 剩下的失败是左右来回摆：主引擎几乎一直开着，同样的倾角产生更大的横向加速度，修正过头；
# 同时主引擎抢占了扶正的机会。横向增益调低，扶正的优先级调高
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    if l or r: return 2 if vy < -0.1 else 0
    want = max(-0.2, min(0.2, 0.3 * x + 0.6 * vx))
    tilt = ang - want + 0.5 * w
    fall = -0.1 - 0.25 * max(y, 0) - vy
    if fall > 0 and fall > 2 * (abs(tilt) - 0.1): return 2
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 0
