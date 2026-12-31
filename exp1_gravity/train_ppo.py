"""PPO 标准训练：python train_ppo.py <seed> <steps>。超参取 RL Baselines3 Zoo 的 LunarLander 配置。"""
import sys,torch,time,json;torch.set_num_threads(1)
from common import *
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
seed,steps=int(sys.argv[1]),int(sys.argv[2])
v=DummyVecEnv([lambda:Monitor(make()) for _ in range(16)])
m=PPO("MlpPolicy",v,n_steps=1024,batch_size=64,gae_lambda=.98,gamma=.999,n_epochs=4,ent_coef=.01,seed=seed,device="cpu")
t=time.time()
m.learn(steps,callback=CheckpointCallback(3072,f"runs/ppo{seed}",name_prefix="m"))   # 每 3072*16≈49k 步存一次
m.save(f"runs/ppo{seed}/final");json.dump(dict(sec=time.time()-t,steps=m.num_timesteps),open(f"runs/ppo{seed}/time.json","w"))
