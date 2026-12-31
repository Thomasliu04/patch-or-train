# v4：扶正总是优先于主引擎，歪着的时候没人刹车，会砸下来。改成比较两件事谁更急，先做更急的
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    if l or r: return 2 if vy < -0.1 else 0
    want = max(-0.4, min(0.4, 0.5 * x + 1.0 * vx))
    tilt = ang - want + 0.5 * w
    fall = -0.1 - 0.3 * max(y, 0) - vy          # >0 表示掉得太快
    if fall > 0 and fall > abs(tilt) - 0.1: return 2
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 0
