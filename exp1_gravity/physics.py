from common import *
# 直立时主引擎常开的净竖直加速度（vy 观测值/步），判断各重力下是否飞得动
for g in TEST_G:
    e=make(g);res={}
    for a in (0,2):
        o,_=e.reset(seed=0);v0=o[3]
        for _ in range(15):o,*_=e.step(a)
        res[a]=(o[3]-v0)/15
    print(g,"coast %.4f  main %.4f"%(res[0],res[2]))
