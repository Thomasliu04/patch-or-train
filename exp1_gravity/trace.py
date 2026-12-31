"""看某一局的轨迹（步数也记账）：python trace.py 文件 g 种子 账本"""
import sys,json;from common import *;from zeroshot import load
p,g,k,L=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4];t=[];o=episode(make(g),load(p),k,t)
c=sum(json.loads(l)["steps"] for l in open(L));open(L,"a").write(json.dumps(dict(version="trace:"+p,steps=o[1],n=0,cum_steps=c+o[1]))+"\n");print(o)
for r in t[::max(1,len(t)//22)]:print("%4d %d "%r[:2]+" ".join("%5.2f"%z for z in r[3:9]),int(r[9]),int(r[10]))
