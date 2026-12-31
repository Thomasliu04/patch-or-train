# g2_v7（重力 -2）：v6 唯一的失败是初始又快又往上飞，“上升时不许开主引擎”的门槛让它错过了修正。横向很急时放宽门槛
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    if (l or r) and abs(x) < 0.2: return 2 if vy < -0.1 else 0
    need = 0.5 * x + 1.0 * vx
    want = max(-0.4, min(0.4, need))
    tilt = ang - want + 0.5 * w
    h = y - max(0, abs(x) - 0.1)
    fall = -0.1 - 0.3 * h - vy
    if fall > 0 and fall > abs(tilt) - 0.1: return 2
    if abs(need) > 0.15 and ang * need > 0 and abs(ang) > 0.1 and vy < (0.4 if abs(need) > 0.6 else 0.1): return 2
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 0
