"""PPO 再适应：python finetune.py <seed> <g>。从 100 万步的模型接着训；4 个环境，让 5 万步里有 12 次更新"""
import sys,torch;torch.set_num_threads(1)
from common import *
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
s,g=int(sys.argv[1]),float(sys.argv[2])
v=DummyVecEnv([lambda:Monitor(make(g)) for _ in range(4)])
m=PPO.load(f"runs/ppo{s}/final",env=v,device="cpu",n_steps=1024,seed=1000+s)
m.learn(200704,callback=CheckpointCallback(4096,f"runs/ft{s}_{g}",name_prefix="m"))  # 每 16384 步存一次
