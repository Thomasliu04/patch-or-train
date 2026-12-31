"""python train_pix.py <pix 0/1> <seed> <决策次数>。每次决策 = 4 个物理步。"""
import sys,torch,time,json,os;torch.set_num_threads(1)
from pixenv import *
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
pix,seed,N=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]);name=f"runs/{'pix' if pix else 'st'}{seed}";os.makedirs(name,exist_ok=True)
class SmallCNN(BaseFeaturesExtractor):
    """Nature CNN 的缩小版（通道 16/32/32，全连接 128），CPU 上快约 5 倍。"""
    def __init__(s,sp):
        super().__init__(sp,128);n=torch.nn
        s.c=n.Sequential(n.Conv2d(4,16,8,4),n.ReLU(),n.Conv2d(16,32,4,2),n.ReLU(),n.Conv2d(32,32,3,1),n.ReLU(),n.Flatten())
        with torch.no_grad(): k=s.c(torch.zeros(1,*sp.shape)).shape[1]
        s.f=n.Sequential(n.Linear(k,128),n.ReLU())
    def forward(s,x): return s.f(s.c(x))
class CB(BaseCallback):
    """记录训练回报（未缩放）；每 10 万次决策存档"""
    n=0
    def _on_step(s): return True
    def _on_rollout_end(s):
        b=s.model.ep_info_buffer
        open(name+"/log.jsonl","a").write(json.dumps(dict(dec=s.num_timesteps,sec=round(time.time()-T),ret=float(np.mean([e["r"] for e in b])) if b else None,len=float(np.mean([e["l"] for e in b])) if b else None))+"\n")
        if s.num_timesteps//100000>s.n: s.n=s.num_timesteps//100000;s.model.save(f"{name}/m_{s.n*100}k")
if pix:   # Zoo 的 Atari 配置（lr/clip 线性衰减），加奖励归一化（奖励上百分，和卷积特征共享会不稳）
    v=VecNormalize(DummyVecEnv([lambda:Monitor(make(1,4)) for _ in range(8)]),norm_obs=False,gamma=.99)
    m=PPO("CnnPolicy",v,policy_kwargs=dict(features_extractor_class=SmallCNN),n_steps=128,batch_size=256,n_epochs=4,learning_rate=lambda p:2.5e-4*p,clip_range=lambda p:.1*p,ent_coef=.01,vf_coef=.5,gamma=.99,seed=seed,device="cpu")
elif len(sys.argv)>4:   # 补充：状态版，但折扣率与画面版相同（0.99）。原配置的 0.999 按“每决策 4 帧”算偏长
    name=name.replace('st','sg');os.makedirs(name,exist_ok=True)
    m=PPO("MlpPolicy",DummyVecEnv([lambda:Monitor(make(0,4)) for _ in range(16)]),n_steps=1024,batch_size=64,gae_lambda=.98,gamma=.99,n_epochs=4,ent_coef=.01,seed=seed,device="cpu")
else:     # 与实验一相同的 LunarLander 配置
    m=PPO("MlpPolicy",DummyVecEnv([lambda:Monitor(make(0,4)) for _ in range(16)]),n_steps=1024,batch_size=64,gae_lambda=.98,gamma=.999,n_epochs=4,ent_coef=.01,seed=seed,device="cpu")
T=time.time();m.learn(N,callback=CB());m.save(name+"/final");json.dump(dict(sec=time.time()-T,dec=m.num_timesteps),open(name+"/time.json","w"))
