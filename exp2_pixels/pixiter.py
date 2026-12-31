"""画面版规则代码的一次迭代。python pixiter.py 文件 局数 [看哪一局的轨迹]。策略接口：make() 返回 act(frames)。
给编程者看的只有：画面、动作、每步奖励。真实状态不打印（保证没有偷看 8 个状态量）。"""
import sys,json,importlib.util,os
from pixenv import *
p,n=sys.argv[1],int(sys.argv[2]);show=int(sys.argv[3]) if len(sys.argv)>3 else None;L="hl/ledger_pix.jsonl"
s=importlib.util.spec_from_file_location("p",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
D=[json.loads(l) for l in open(L)] if os.path.exists(L) else [];first=show if show is not None else sum(x["n"] for x in D);used=sum(x["phys"] for x in D)
e=make(1,4);res=[];keep=[]
for k in range(n):
    act=m.make();o,_=e.reset(seed=first+k);e.env.phys=0;R=0;T=[]
    while True:
        a=int(act(o));T.append((act.info() if hasattr(act,"info") else "",a,o[-1]));o,r,t,c,i=e.step(a);R+=r
        if t or c:break
    end="land" if t and i["last_r"]==100 else "timeout" if not t else "crash/out";res.append((R,e.env.phys,end));keep.append(T)
S=dict(version=os.path.basename(p)+(":重看" if show is not None else ""),n=n if show is None else 0,mean=round(float(np.mean([r[0] for r in res])),1),success=round(float(np.mean([r[0]>=200 for r in res])),3),land=round(float(np.mean([r[2]=="land" for r in res])),3),phys=sum(r[1] for r in res));S["cum"]=used+S["phys"];S["bytes"]=os.path.getsize(p)
open(L,"a").write(json.dumps(S)+"\n");print(S)
for k,r in enumerate(res):
    if r[0]<200:print(first+k,"R=%.0f n=%d %s"%r)
w=min(range(n),key=lambda i:res[i][0]);print("worst",first+w);T=keep[w]
for j in range(0,len(T),max(1,len(T)//20)):print(j,T[j][1],T[j][0])
fr=[T[j][2] for j in np.linspace(0,len(T)-1,6).astype(int)];cv2.imwrite("/tmp/worst.png",cv2.resize(np.vstack([np.hstack(fr[:3]),np.hstack(fr[3:])]),None,fx=4,fy=4,interpolation=0))
