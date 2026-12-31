"""实验二正式测试（每动作 4 帧，测试种子）。python test2.py <选手> <分片> <总片数> [局数]
选手：code-state | code-pixel | ppo-state1..3 | ppo-g99-state1..3 | ppo-pixel1..3 | random-pixel"""
import sys,json,importlib.util,os
from pixenv import *
import torch;torch.set_num_threads(1)
def loadpy(p):
    s=importlib.util.spec_from_file_location("p",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def player(w):
    if w=="random-pixel":
        r=np.random.default_rng(0);return 0,lambda:(lambda o:r.integers(4))
    if w=="code-state": m=loadpy("hl/v4.py");return 0,lambda:m.act
    if w=="code-pixel": m=loadpy("hl/p20.py");return 1,m.make
    from stable_baselines3 import PPO
    import train_pix_net                                       # 自定义 CNN 类
    pix="pixel" in w;f=f"runs/{'pix' if pix else 'sg' if 'g99' in w else 'st'}{w[-1]}/final"
    if not os.path.exists(f+".zip"): f=f"models/{w}"
    m=PPO.load(f,device="cpu",custom_objects=dict(learning_rate=0,lr_schedule=lambda _:0,clip_range=lambda _:0));return int(pix),lambda:(lambda o:m.predict(o,deterministic=True)[0])
if __name__=="__main__":
    w,i,k=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);N=int(sys.argv[4]) if len(sys.argv)>4 else 200
    pix,mk=player(w);e=make(pix,4);out=[]
    for s in range(100000,100000+N)[i::k]:
        a=mk();o,_=e.reset(seed=s);R=0
        while True:
            o,r,t,c,inf=e.step(int(a(o)));R+=r
            if t or c:break
        out.append(dict(who=w,seed=s,R=round(float(R),1),end="land" if t and inf["last_r"]==100 else "timeout" if not t else "crash/out"))
    open("results/test2.jsonl","a").write("".join(json.dumps(d)+"\n" for d in out))
