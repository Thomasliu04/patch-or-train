# v1：v0 有 8/10 局越歪越厉害，最后横着飞出界。加姿态控制：歪了就用侧引擎扶正
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    tilt = ang + 0.5 * w
    if tilt > 0.1: return 3
    if tilt < -0.1: return 1
    return 2 if vy < -0.3 else 0
