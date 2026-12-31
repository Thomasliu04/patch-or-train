# g2_v5（重力 -2）：v4 只在下落太快时才开主引擎；重力小、掉得慢，歪着身子却不喷，横向一路滑出界。
# 横向速度大且机身已经朝回拉的方向歪好时，也开主引擎
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    if l or r: return 2 if vy < -0.1 else 0
    need = 0.5 * x + 1.0 * vx
    want = max(-0.4, min(0.4, need))
    tilt = ang - want + 0.5 * w
    fall = -0.1 - 0.3 * max(y, 0) - vy
    if fall > 0 and fall > abs(tilt) - 0.1: return 2
    if abs(need) > 0.4 and ang * need > 0 and abs(ang) > 0.2 and vy < 0.3: return 2
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 0
