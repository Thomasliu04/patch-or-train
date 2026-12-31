"""实验四，重训小网络的一方。先改一行裁图代码（找暗的飞船，不再找亮的），再从实验三的网络接着训练。规则不动。
训练：python retrain.py train <种子 0-2>      测试：python retrain.py test <种子> <存档步数 k，如 49；0=完全不调整> [局数]
val 同 test，但用验证种子、不记文件。仓库里只留了 49k 的存档，其他步数要先重新训练。"""
import sys,os;H0=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H0,os.path.join(H0,"../exp3_hybrid")]
import hybrid as h
from hybrid import *
from style import make_day
old_crop=h.crop
def crop(o):
    """找最新一张里最暗的一块（先做 5x5 平均，压掉噪声和地面纹理）"""
    x,y=60,0
    for g in o[::-1]:
        lo,_,(a,b),_=cv2.minMaxLoc(cv2.blur(g,(5,5)))
        if lo<60: x,y=a,b;break
    return np.pad(o,((0,0),(16,16),(16,16)))[:,y:y+32,x:x+32],np.array([x/60-1,y/40-1],np.float32)
AT=[3000,6000,12000,24000,49000]
def fit(net,X,Y,steps,lr,rng):
    A,P,Y=torch.from_numpy(np.stack([a for a,_ in X])),torch.from_numpy(np.stack([p for _,p in X])),torch.from_numpy(np.stack(Y)).float()
    opt=torch.optim.Adam(net.parameters(),lr);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps,pct_start=.1);tot=0
    for i in range(steps):
        j=torch.from_numpy(rng.integers(len(A),size=128));l=loss(net(A[j],P[j]),Y[j]);opt.zero_grad();l.backward();opt.step();sch.step();tot+=l.item()*(i>=steps-100)/100
    return tot
def train(k):
    h.crop=crop;torch.manual_seed(k);rng=np.random.default_rng(100+k);net=h.load(k);e=make_day();X,Y=[],[];used=0;ep=k*10000+5000;ep0=ep;T=time.time();log=[]
    for rd,B in enumerate(AT):
        while used<B:
            o,_=e.reset(seed=ep);ep+=1;p0=getattr(e.env,"phys",0);s=truth(e);b=0;t=c=False
            while not(t or c):
                X.append(crop(o));Y.append(s)
                if b:b-=1
                elif rng.random()<(.06 if rd==0 else .02):b=int(rng.integers(1,6));q=int(rng.integers(4))
                o,r,t,c,_=e.step(q if b else rules.act(s if rd==0 else net.state(o)));s=truth(e)
                if used+e.env.phys-p0>=B:break                     # 预算用完就停，不超
            used+=e.env.phys-p0
        l=fit(net,X,Y,3000 if rd==len(AT)-1 else 1200,1e-3,rng);torch.save(net.state_dict(),f"{H0}/models/day{k}_{B//1000}k.pt")
        log.append(dict(seed=k,phys=used,decisions=len(X),episodes=ep-ep0,loss=round(l,4),sec=round(time.time()-T)));print(log[-1],flush=True)
    open(f"{H0}/results/retrain{k}.jsonl","w").write("".join(json.dumps(d)+"\n" for d in log))
if __name__=="__main__":
    m,k=sys.argv[1],int(sys.argv[2])
    if m=="train": train(k)
    else:
        a=int(sys.argv[3]);N=int(sys.argv[4]) if len(sys.argv)>4 else 200;h.crop=crop if a else old_crop;net=h.load(k)
        if a: net.load_state_dict(torch.load(f"{H0}/models/day{k}_{a}k.pt"))
        h.make=lambda *_:make_day();R=h.run(f"retrain{k}@{a}k",100000 if m=="test" else 50000,N,net)
        if m=="test": open(f"{H0}/results/test4.jsonl","a").write("".join(json.dumps(d)+"\n" for d in R))
