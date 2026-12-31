# v0：最朴素的想法，掉得太快就开主引擎，别的都不管
def act(s):
    x, y, vx, vy, ang, w, l, r = s
    return 2 if vy < -0.3 else 0
