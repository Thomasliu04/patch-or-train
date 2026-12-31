"""PPO 学习曲线：python curve.py <seed> <分片> <总片数>，每个存档在验证种子上跑 50 局"""
import sys,glob,re,json
from zeroshot import load
from common import *
s,i,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
F=sorted(glob.glob(f"runs/ppo{s}/m_*.zip"),key=lambda f:int(re.findall(r"_(\d+)_",f)[0]))[i::n]
for f in F:
    S=summary(evaluate(load(f),TRAIN_G,VAL_SEEDS));S.update(seed=int(s),at=int(re.findall(r"_(\d+)_",f)[0]))
    open("results/curve.jsonl","a").write(json.dumps(S)+"\n")
