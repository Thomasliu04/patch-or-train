"""Redraw every figure from the result files. 从结果文件重画所有图。"""
import json,collections,re
import numpy as np,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":["DejaVu Sans","WenQuanYi Zen Hei","Noto Sans CJK SC","PingFang SC","Microsoft YaHei"],"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#b9b8b2","axes.grid":True,"grid.color":"#e8e7e2","axes.axisbelow":True,"font.size":10,"axes.titlesize":12,"axes.titlelocation":"left","figure.dpi":160,"savefig.bbox":"tight"})
CODE,NN,REF="#257de0","#f47230","#9a9991"
J=lambda p:[json.loads(l) for l in open(p)]
def T_(s):
    """'English / 中文' -> the current language / 取当前语言"""
    if s is None or not re.search("[\u4e00-\u9fff]",s): return s
    a,b=re.split(r" / |\n",s,maxsplit=1) if (" / " in s or "\n" in s) else (s,s);return (a,b)[LANG=="zh"]
def save(n):
    import os
    os.makedirs(f"figures/{LANG}",exist_ok=True);plt.savefig(f"figures/{LANG}/{n}.png");plt.close()
def draw():
    # 1 learning speed
    C=J("exp1_gravity/results/curve.jsonl");L=J("exp1_gravity/hl/ledger.jsonl")
    at=sorted({c["at"] for c in C});V=np.array([[c["mean"] for c in C if c["at"]==a] for a in at])
    fig,ax=plt.subplots(figsize=(7.5,3.8))
    ax.fill_between(at,V.min(1),V.max(1),color=NN,alpha=.18,lw=0);ax.plot(at,V.mean(1),color=NN,lw=2,marker="o",ms=4,label=T_("PPO (mean and range of 3 seeds) / PPO（三个种子的平均和范围）"))
    S=L[:4]+[L[6]];ax.plot([s["cum_steps"] for s in S],[s["mean"] for s in S],color=CODE,lw=2,marker="o",ms=6,label=T_("Rule code / 规则代码"))
    for s in S: ax.annotate(s["version"][:2],(s["cum_steps"],s["mean"]),(6,-12),textcoords="offset points")
    ax.set_xscale("log");ax.set_xlabel(T_("Environment steps (log) / 环境步数（对数）"));ax.set_ylabel(T_("Mean score / 平均得分"));ax.legend(frameon=False,loc="lower left",fontsize=9);ax.set_title(T_("Learning speed at gravity -10 / 标准重力下的学习速度"));save("1_learning")
    # 2 zero-shot
    T=J("exp1_gravity/results/test.jsonl");G=[-2,-4,-7,-10,-11.9,-14]
    def z(f): return [100*np.mean([d["success"] for d in T if f(d["who"]) and d["g"]==g]) for g in G]
    fig,ax=plt.subplots(figsize=(7.5,3.8));X=[-g for g in G]
    for f,c,n,ls in((lambda w:re.fullmatch(r"ppo\d",w),NN,"PPO","-"),(lambda w:"v4_frozen" in w,CODE,"Rule code v4 / 规则代码 v4","-"),(lambda w:w=="builtin",REF,"Built-in human controller / 自带人写程序",":")):
        y=z(f);ax.plot(X,y,color=c,ls=ls,lw=2,marker="o",label=T_(n));ax.annotate(f"{y[-1]:.1f}%",(X[-1],y[-1]),(8,-4),textcoords="offset points")
    ax.axvline(10,color=REF,ls="--",lw=1);ax.text(9.9,58,T_("training / 训练时"),ha="right",color="#6b6a64")
    ax.set_xticks(X,[str(g) for g in G]);ax.set_ylim(-3,106);ax.set_xlabel(T_("Gravity / 重力"));ax.set_ylabel(T_("Success rate (%) / 成功率（%）"));ax.legend(frameon=False,loc="lower left");ax.set_title(T_("Gravity changed, no adaptation / 改重力，不调整"));save("2_zero_shot")
    # 3 adaptation
    def s1(f,g): return 100*np.mean([d["success"] for d in T if f(d["who"]) and d["g"]==g])
    fig,ax=plt.subplots(figsize=(7.5,3.4));P=0;tk=[]
    for g,code in((-14,"g14_v9"),(-2,"g2_v7")):
        for n,c,a,b in(("PPO",NN,s1(lambda w:re.fullmatch(r"ppo\d",w),g),s1(lambda w:f"_{g}.0/m_49152" in w,g)),("Rule code\n规则代码",CODE,s1(lambda w:"v4_frozen" in w,g),s1(lambda w:code in w,g))):
            for dx,v,al in((-.2,a,.4),(.2,b,1)):ax.bar(P+dx,v,.36,color=c,alpha=al);ax.text(P+dx,v+1.5,f"{v:.1f}",ha="center")
            tk.append((P,T_(n)));P+=1
        P+=.5
    ax.set_xticks([t[0] for t in tk],[t[1] for t in tk]);ax.set_ylim(0,112);ax.grid(axis="x",visible=False);ax.text(.5,106,T_("Gravity -14 / 重力 -14"),ha="center");ax.text(3,106,T_("Gravity -2 / 重力 -2"),ha="center");ax.set_ylabel(T_("Success rate (%) / 成功率（%）"))
    ax.set_title(T_("Before (light) and after (dark) ~49k steps of adaptation\n浅色：调整前；深色：再给约 4.9 万步后"),pad=8);save("3_adaptation")
    # 4 state vs pixels
    D=collections.defaultdict(list)
    for d in J("exp2_pixels/results/test2.jsonl"): D[d["who"]].append(d["R"]>=200)
    r=lambda k:[100*np.mean(v) for w,v in sorted(D.items()) if w.startswith(k)]
    fig,ax=plt.subplots(figsize=(7.5,3.4))
    for i,(n,c,k) in enumerate((("Rule code / 规则代码",CODE,"code"),("PPO",NN,"ppo"))):
        for j,o in enumerate(("state","pixel")):
            v=r("ppo-g99-state" if (k,o)==("ppo","state") else f"{k}-{o}")
            if not v: continue
            x=j+(i-.5)*.4;ax.bar(x,np.mean(v),.36,color=c,label=T_(n) if j==0 else None);ax.text(x,max(v)+2.5,f"{np.mean(v):.1f}",ha="center")
            if len(v)>1:ax.scatter([x]*len(v),v,s=16,color="#333",zorder=3)
    ax.set_xticks([0,1],[T_("8 state numbers / 8 个状态量"),T_("120x80 image / 只看画面")]);ax.set_ylim(0,118);ax.grid(axis="x",visible=False);ax.set_ylabel(T_("Success rate (%) / 成功率（%）"));ax.legend(frameon=False,loc="upper right",ncols=2);ax.set_title(T_("Same physics, different inputs (dots: PPO seeds)\n同一套物理，不同输入（黑点：PPO 各种子）"));save("4_state_vs_pixels")
    # 5 rule-code iterations on pixels
    L=[d for d in J("exp2_pixels/hl/ledger_pix.jsonl") if d["n"]>=10];A=collections.OrderedDict()
    for d in L:A.setdefault(d["version"][:-3],[]).append(d)
    k=sorted(A,key=lambda s:int(s[1:]));y=[100*sum(d["success"]*d["n"] for d in A[v])/sum(d["n"] for d in A[v]) for v in k]
    fig,ax=plt.subplots(figsize=(7.5,3.2));ax.plot(range(len(k)),y,color=CODE,lw=2,marker="o");ax.set_xticks(range(len(k)),k,fontsize=8);ax.set_ylim(-3,100);ax.set_ylabel(T_("Training success (%) / 训练局成功率（%）"));ax.set_title(T_("Pixel rule code, version by version / 画面版规则代码每一版"));save("5_pixel_versions")
    # 6 hybrid
    for d in J("exp3_hybrid/results/test3.jsonl"): D[d["who"]].append(d["R"]>=200)
    fig,ax=plt.subplots(figsize=(7.5,3.4));ref=r("code-state")[0]
    for x,(n,c,k) in enumerate((("PPO",NN,"ppo-pixel"),("Rule code / 规则代码",CODE,"code-pixel"),("Hybrid / 混合版","#1a9e77","hybrid"))):
        v=r(k);ax.bar(x,np.mean(v),.5,color=c);ax.text(x,np.mean(v)/2,f"{np.mean(v):.1f}",ha="center",color="white",fontsize=12,weight="bold")
        if len(v)>1:ax.scatter([x]*len(v),v,s=16,color="#333",zorder=3)
        ax.text(x,-9,T_(n),ha="center")
    ax.axhline(ref,color="#6b6a64",ls="--",lw=1.2);ax.text(-.25,ref+5,T_(f"Same rules with exact state: {ref:.1f} / 同一套规则拿到准确状态量：{ref:.1f}"),color="#52514c")
    ax.set_xticks([]);ax.set_ylim(0,112);ax.set_ylabel(T_("Success rate (%) / 成功率（%）"));ax.set_title(T_("All three see only the image (dots: random seeds) / 三者都只看画面（黑点：各随机种子）"));save("6_hybrid")
    # 7 recovery on the new style; a code version is placed at the steps spent before it was written / 代码版本画在“写它之前用掉的步数”处
    Q=collections.defaultdict(list)
    for d in J("exp4_style/results/test4.jsonl"): Q[d["who"]].append(100*(d["R"]>=200))
    at=[3,6,12,24,49];V=np.array([[np.mean(Q[f"retrain{k}@{a}k"]) for k in range(3)] for a in at]);cum={};last=0;xs=[]
    for d in J("exp4_style/hl/ledger_day.jsonl"):
        v=d["version"][:2]
        if v not in cum: cum[v]=last
        last=d["cum"]
    vs=["d1","d2","d3","d4"];ys=[np.mean(Q["code-"+v]) for v in vs];xs=[cum[v]/1000 for v in vs]
    fig,ax=plt.subplots(figsize=(7.5,3.8));G="#1a9e77"
    ax.fill_between(at,V.min(1),V.max(1),color=G,alpha=.18,lw=0);ax.plot(at,V.mean(1),color=G,lw=2,marker="o",ms=5,label=T_("Retrain the hybrid's network (mean and range of 3 seeds) / 重训混合版的网络（三个种子的平均和范围）"))
    ax.plot(xs,ys,color=CODE,lw=2,marker="o",ms=6,label=T_("Edit the pure pixel code / 修改纯代码画面版"))
    for v,x,y in zip(vs,xs,ys): ax.annotate(v,(x,y),(0,8),textcoords="offset points",ha="center")
    ax.set_xscale("log");tk=[1,3,6,12,24,49];ax.set_xticks(tk,[f"{t}k" for t in tk] if LANG=="en" else [f"{t} 千" for t in tk]);ax.minorticks_off();ax.set_ylim(0,104)
    ax.set_xlabel(T_("Physics steps used on the new style (log) / 在新画面上用掉的物理步数（对数）"));ax.set_ylabel(T_("Success rate (%) / 成功率（%）"));ax.legend(frameon=False,loc="lower right",fontsize=9);ax.set_title(T_("New picture style: both start from 0% / 换画面风格：两边都从 0% 开始"));save("7_style_recovery")
for LANG in ("en","zh"): draw()
