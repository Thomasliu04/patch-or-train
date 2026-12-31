"""公共部分：环境、种子划分、评测。"""
import warnings; warnings.filterwarnings("ignore")
import gymnasium as gym, numpy as np
TRAIN_G=-10.0
TEST_G=[-2.0,-4.0,-7.0,-10.0,-11.9,-14.0]   # -14 超出 Gymnasium 允许范围，直接改属性实现
TEST_SEEDS=range(100000,100200)             # 只用于最终测试，迭代规则时不许看
VAL_SEEDS=range(50000,50050)                # 只用于画 PPO 学习曲线
def make(g=TRAIN_G):
    e=gym.make("LunarLander-v3"); e.unwrapped.gravity=float(g); return e   # reset() 时按该值重建世界
def episode(e,act,seed,trace=None):
    o,_=e.reset(seed=int(seed)); R=0;n=0
    while True:
        a=int(act(o)); o2,r,term,trunc,_=e.step(a); R+=r;n+=1
        if trace is not None: trace.append((n,a,r,*o.tolist()))
        o=o2
        if term or trunc: break
    # 结局：安全着陆 / 坠毁或出界 / 超时
    end="land" if term and r==100 else ("timeout" if not term else ("out" if abs(o[0])>=1 else "crash"))
    return R,n,end
def evaluate(act,g,seeds,reset=None):
    e=make(g);out=[]
    for s in seeds:
        if reset:reset()
        out.append(episode(e,act,s))
    return out
def summary(out):
    R=np.array([x[0] for x in out]); 
    return dict(mean=round(float(R.mean()),1),min=round(float(R.min()),1),p10=round(float(np.percentile(R,10)),1),
        success=round(float((R>=200).mean()),3),land=round(float(np.mean([x[2]=="land" for x in out])),3),
        crash=sum(x[2]=="crash" for x in out),out=sum(x[2]=="out" for x in out),timeout=sum(x[2]=="timeout" for x in out),
        steps=int(sum(x[1] for x in out)),n=len(out))
