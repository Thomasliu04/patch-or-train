"""实验四正式测试（测试种子，结果追加到 results/test4.jsonl）。
python code_test.py d4 [局数]      改过的纯代码画面版（d0 = 实验二的 p20，完全没改）
python code_test.py eye0 [局数]    附加：实验三的混合版，网络和裁图都不改，只在前面加上 d4 里的“翻译”"""
import sys,json,importlib.util;from style import *
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"../exp3_hybrid"));import torch;torch.set_num_threads(1)
def L(p): s=importlib.util.spec_from_file_location("p",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
w=sys.argv[1];N=int(sys.argv[2]) if len(sys.argv)>2 else 200
if w[0]=="d": m=L(f"hl/{w}.py");mk=m.make;who="code-"+w
else:
    import hybrid as h;C=L("hl/d4.py").Clean;net=h.load(int(w[-1]));who="translate+"+w
    class mk:
        q=None
        def __call__(s,o):
            if s.q is None: s.c=C(o[-1]);s.q=deque([s.c(o[-1])]*4,4)
            else: s.q.append(s.c(o[-1]))
            return h.rules.act(net.state(np.stack(s.q)))
e=make_day();out=[]
for s in range(100000,100000+N):
    a=mk();o,_=e.reset(seed=s);R=0;t=c=False
    while not(t or c): o,r,t,c,i=e.step(int(a(o)));R+=r
    out.append(dict(who=who,seed=s,R=round(float(R),1),end="land" if t and i["last_r"]==100 else "timeout" if not t else "crash/out"))
R=np.array([d["R"] for d in out]);print(who,N,"mean %.1f succ %.3f"%(R.mean(),(R>=200).mean()),{k:sum(d["end"]==k for d in out) for k in("land","crash/out","timeout")},flush=True)
open("results/test4.jsonl","a").write("".join(json.dumps(d)+"\n" for d in out))
