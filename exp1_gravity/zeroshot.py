"""冻结后测试：python zeroshot.py <选手>。选手：random | builtin | hl/xxx.py | ppo1..3 或模型路径"""
import sys,json,importlib.util,torch;torch.set_num_threads(1)
from common import *
def load(p):
    if p=="random":
        r=np.random.default_rng(0);return lambda s:r.integers(4)
    if p=="builtin":
        from gymnasium.envs.box2d.lunar_lander import heuristic
        class E:continuous=False
        E.unwrapped=E;return lambda s:heuristic(E,s)
    if p.endswith(".py"):
        s=importlib.util.spec_from_file_location("p",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m.act
    from stable_baselines3 import PPO
    m=PPO.load(f"runs/{p}/final" if p.startswith("ppo") else p,device="cpu")
    f=m.policy.mlp_extractor.policy_net;h=m.policy.action_net
    def act(s):
        with torch.no_grad():return int(h(f(torch.as_tensor(s)[None])).argmax())
    return act
if __name__=="__main__":
    p=sys.argv[1];gs=[float(x) for x in sys.argv[2].split(",")] if len(sys.argv)>2 else TEST_G
    a=load(p)
    for g in gs:
        S=summary(evaluate(a,g,TEST_SEEDS));S.update(who=p,g=g);print(json.dumps(S),flush=True)
        open("results/test.jsonl","a").write(json.dumps(S)+"\n")
