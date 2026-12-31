"""规则代码的一次迭代：在训练种子上跑，记账，打印失败记录。python iterate.py hl/v0.py [g] [局数] [账本]"""
import sys,json,importlib.util,os
from common import *
p=sys.argv[1];g=float(sys.argv[2]) if len(sys.argv)>2 else TRAIN_G;n=int(sys.argv[3]) if len(sys.argv)>3 else 10
ledger=sys.argv[4] if len(sys.argv)>4 else "hl/ledger.jsonl"
s=importlib.util.spec_from_file_location("p",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
L=[json.loads(l) for l in open(ledger)] if os.path.exists(ledger) else []
used=sum(x["steps"] for x in L);first=sum(x["n"] for x in L)   # 每次用新的训练种子，从 0 往后排
e=make(g);out=[];tr=[]
for k in range(n):
    t=[];out.append(episode(e,m.act,first+k,t));tr.append(t)
S=summary(out);S.update(version=os.path.basename(p),g=g,cum_steps=used+S["steps"],bytes=os.path.getsize(p))
open(ledger,"a").write(json.dumps(S)+"\n");print(S)
for k,o in enumerate(out):print(first+k,"R=%.0f n=%d %s"%o,"x0v=%.2f"%tr[k][3][5])
w=min(range(n),key=lambda i:out[i][0]);t=tr[w];print("worst seed",first+w)
print("  n a  x     y     vx    vy    ang   w    legs")
for r in t[::max(1,len(t)//18)]+t[-4:]:print("%4d %d "%r[:2]+" ".join("%5.2f"%z for z in r[3:9]),int(r[9]),int(r[10]))
