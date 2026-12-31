"""已停掉的第一版：网络看整张图，CPU 上学得太慢。保留作记录。
实验三：小网络看画面、报出 8 个状态量；实验一的 v4 规则（rules.py，一字未改）决定动作。
训练：python hybrid.py train <种子 0-2> [物理步预算]
检查：python hybrid.py val <种子> [局数]      （验证种子 50000 起）
测试：python hybrid.py test <种子> [局数]     （测试种子 100000 起，结果追加到 results/test3.jsonl）"""
import sys,os,json,time
HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[HERE,os.path.join(HERE,"../exp2_pixels")]
from pixenv import *
import torch;from torch import nn;torch.set_num_threads(1)
import rules
S=torch.tensor([.5,.5,.3,.3,.2,.3])                        # x y vx vy 倾角 角速度 的大致尺度，只用于平衡损失
class Eye(nn.Module):
    """输入与画面版 PPO 相同：最近 4 帧 120x80 灰度图。输出 6 个连续量和 2 个着地判断。"""
    def __init__(s):
        super().__init__();c=lambda i,o,k:[nn.Conv2d(i,o,k,2,k//2),nn.ReLU()]
        s.n=nn.Sequential(*c(4,16,5),*c(16,32,3),*c(32,32,3),*c(32,32,3),nn.Flatten(),nn.Linear(32*5*8,128),nn.ReLU(),nn.Linear(128,8))
    def forward(s,x): return s.n(x.float()/255)
    @torch.no_grad()
    def state(s,o):
        z=s(torch.from_numpy(o)[None])[0];return np.r_[(z[:6]*S).numpy(),(z[6:]>0).numpy().astype(float)]
def loss(z,y): return nn.functional.smooth_l1_loss(z[:,:6],y[:,:6]/S,beta=.1)+.1*nn.functional.binary_cross_entropy_with_logits(z[:,6:],y[:,6:])
def fit(net,X,Y,ep,lr,rng):
    X,Y=torch.from_numpy(np.stack(X)),torch.from_numpy(np.stack(Y)).float();n=len(X)//128;opt=torch.optim.Adam(net.parameters(),lr)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=ep*n,pct_start=.1)
    for _ in range(ep):
        p=torch.from_numpy(rng.permutation(len(X)));tot=0
        for i in range(n):
            j=p[i*128:(i+1)*128];l=loss(net(X[j].contiguous(memory_format=torch.channels_last)),Y[j]);opt.zero_grad();l.backward();opt.step();sch.step();tot+=l.item()
    return tot/n
def train(seed,budget):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Eye().to(memory_format=torch.channels_last);e=make(1,4);X,Y=[],[];used=0;ep=seed*10000;T=time.time();log=[]
    for rd in range(4):                                    # 第 0 轮由规则看真实状态开；之后由混合系统自己开，补上它自己会遇到的画面
        R=[]
        while used<budget*(rd+1)/4:
            o,_=e.reset(seed=ep);ep+=1;p0=getattr(e.env,"phys",0);ret=0;burst=0;t=c=False
            s=truth(e)
            while not(t or c):
                X.append(o);Y.append(s)
                if burst: burst-=1                         # 偶尔连续几步乱按，让数据里有歪斜、偏离的情况
                elif rng.random()<(.06 if rd==0 else .02): burst=int(rng.integers(1,6));b=int(rng.integers(4))
                a=b if burst else rules.act(s if rd==0 else net.state(o))
                o,r,t,c,_=e.step(a);ret+=r;s=truth(e)
            used+=e.env.phys-p0;R.append(ret)
        l=fit(net,X,Y,25 if rd==3 else 8,1e-3,rng)
        log.append(dict(seed=seed,round=rd,phys=used,decisions=len(X),episodes=ep-seed*10000,ret=round(float(np.mean(R)),1),loss=round(l,4),sec=round(time.time()-T)));print(log[-1],flush=True)
    torch.save(net.state_dict(),f"{HERE}/models/eye{seed}.pt");open(f"{HERE}/results/train{seed}.jsonl","w").write("".join(json.dumps(d)+"\n" for d in log))
def truth(e):
    """与 Gymnasium 观测同一公式的真实状态。只在训练和误差统计时用。"""
    u=e.unwrapped;p,v=u.lander.position,u.lander.linearVelocity
    return np.array([(p.x-10)/10,(p.y-(u.helipad_y+18/30))/(400/30/2),v.x*10/50,v.y*(400/30/2)/50,u.lander.angle,20*u.lander.angularVelocity/50,float(u.legs[0].ground_contact),float(u.legs[1].ground_contact)])
def run(who,base,N,net,oracle=()):
    """oracle：换成真实值的分量编号，用来查哪个量看不准最伤成绩"""
    e=make(1,4);out=[];E=[]
    for s in range(base,base+N):
        o,_=e.reset(seed=s);R=0;t=c=False
        while not(t or c):
            z=net.state(o);g=truth(e);E.append(z-g)
            for i in oracle: z[i]=g[i]
            o,r,t,c,inf=e.step(rules.act(z));R+=r
        out.append(dict(who=who,seed=s,R=round(float(R),1),end="land" if t and inf["last_r"]==100 else "timeout" if not t else "crash/out"))
    R=np.array([d["R"] for d in out]);print(who,f"n={N} mean={R.mean():.1f} succ={(R>=200).mean():.3f}",{k:sum(d["end"]==k for d in out) for k in("land","crash/out","timeout")},"mae",np.abs(E).mean(0).round(3),flush=True);return out
def load(seed): n=Eye();n.load_state_dict(torch.load(f"{HERE}/models/eye{seed}.pt"));return n
if __name__=="__main__":
    m,seed=sys.argv[1],int(sys.argv[2]);k=int(sys.argv[3]) if len(sys.argv)>3 else None
    if m=="train": train(seed,k or 147000)
    if m=="val": run(f"hybrid{seed}",50000,k or 60,load(seed))
    if m=="test": open(f"{HERE}/results/test3.jsonl","a").write("".join(json.dumps(d)+"\n" for d in run(f"hybrid{seed}",100000,k or 200,load(seed))))
