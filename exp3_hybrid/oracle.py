"""哪个量读不准最伤成绩：在验证种子上把某几个分量换成真实值再玩。python oracle.py <种子> [局数]"""
import sys
from hybrid import *
k=int(sys.argv[1]);n=int(sys.argv[2]) if len(sys.argv)>2 else 100;net=load(k);out=[]
for name,c in dict(none=(),position=(0,1),velocity=(2,3),tilt=(4,),spin=(5,),contact=(6,7),all=range(8)).items(): out+=run(f"eye{k}+true-{name}",50000,n,net,c)
open(f"{HERE}/results/oracle.jsonl","a").write("".join(json.dumps(d)+"\n" for d in out))
