# patch-or-train

**Patch the code, or train the network? / 改代码，还是训练网络？**

Two small experiments on LunarLander. One policy is a neural network trained with PPO. The other is a short program that an AI coding agent rewrites after reading its own failures, with no gradients.
两个 LunarLander（登月着陆）小实验。一种策略是用 PPO 训练的神经网络；另一种是一小段程序，由 AI 编程助手看着自己的失败记录反复改写，不用梯度。

> Experiment 1 is complete. In experiment 2, PPO is still training, so its scores are missing.
> 实验一已完成。实验二的 PPO 还在训练，暂时没有它的成绩。

## Summary / 结论

- **Gravity changed, no adaptation:** PPO held up better under heavier gravity (65.5% against 46.0% success at -14).
- **After about 49k steps of adaptation:** the rule code recovered better (95.0% against 78.0% at -14; 98.5% against 68.2% at -2).
- **Images instead of numbers:** the rule code dropped from 97.0% to 87.0%, and took far more work to write.

- **改重力、不调整：** 重力变大时 PPO 更稳（-14 下成功率 65.5% 对 46.0%）。
- **再给约 4.9 万步：** 规则代码恢复得更好（-14 下 95.0% 对 78.0%；-2 下 98.5% 对 68.2%）。
- **只给画面：** 规则代码从 97.0% 降到 87.0%，而且难写得多。

## Motivation / 动机

Jiayi Weng's [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) argues that a coding agent can improve a policy by editing its source code, a loop he calls *Heuristic Learning*. In a reinforcement learning course, policy iteration is "evaluate, improve, repeat". Both methods here follow that loop; they differ in what gets changed, network weights or source code. We wanted to know when each one is the better choice.

翁家翌在 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) 里提出，编程助手可以直接改源代码来改进策略，他称之为 *Heuristic Learning*。强化学习课上的策略迭代是“评估、改进、再重复”。这里的两种方法都是这个循环，区别只在于改的是网络权重还是源代码。我们想知道：什么情况下该选哪一种？

| | Question / 问题 |
|---|---|
| **Experiment 1 / 实验一** | When gravity changes, which one copes better, before and after a little adaptation? / 重力变了，谁更扛得住？允许少量调整后呢？ |
| **Experiment 2 / 实验二** | Does the code's advantage survive when it sees only an image instead of 8 clean numbers? / 只给画面、不给 8 个状态量时，规则代码的优势还在吗？ |

## Design / 实验设计

**Players / 选手**

- **PPO**: Stable-Baselines3, 3 random seeds. / 用 Stable-Baselines3 训练，3 个随机种子。
- **Rule code / 规则代码**: written and revised by Claude (Opus 5.6) acting as the coding agent. Each version's first comment line says which failure it fixes (in Chinese). / 由 Claude（Opus 5.6）担任编程助手编写和修改，每一版的第一行注释写了它在修哪个失败。
- **References / 参照**: a random policy, and the human-written controller that ships with Gymnasium. / 随机策略，以及 Gymnasium 自带的人写控制程序。

**Rules / 规则**

- Success means a score of at least 200 in one episode. / 单局得分至少 200 算成功。
- Iteration used training seeds from 0 up. Final scores use 200 unseen episodes, seeds 100000–100199. / 迭代只用从 0 开始的训练种子；最终成绩用 200 局没见过的测试种子（100000–100199）。
- Every environment step spent on the rule code is logged in `hl/ledger*.jsonl`. / 规则代码用掉的每一步环境交互都记在 `hl/ledger*.jsonl` 里。

**Experiment 1 / 实验一.** Learn at gravity -10. Then test at six gravities with no changes. Then give each side about 49k steps in the new gravity (-14 and -2) and test again.
先在重力 -10 下学习；再在六种重力下直接测试；最后在新重力（-14 和 -2）下各给约 4.9 万步调整，再测一次。

**Experiment 2 / 实验二.** Same physics, with each action held for 4 frames. One group sees the 8 state numbers. The other sees only the last four 120×80 grayscale images, so position, tilt, speed and ground contact must be worked out from pixels.
同一套物理，每个动作保持 4 帧。一组看 8 个状态量；另一组只看最近四张 120×80 的灰度图，位置、倾角、速度、是否着地都要自己从像素里看出来。

<p align="center"><img src="figures/pixel_sample.png" width="420" alt="The 120x80 image, enlarged / 放大后的 120×80 画面"></p>

## Results 1: gravity / 结果一：改重力

At the training gravity both succeed: rule code 100%, PPO 99.0%. The code passed 200 points after about 8k steps, PPO after about 690k on average.
在训练时的重力下两边都学会了：规则代码 100%，PPO 99.0%。规则代码约 8 千步就超过 200 分，PPO 平均要约 69 万步。

![Learning speed / 学习速度](figures/1_learning.png)

**Without adaptation, PPO was sturdier under heavier gravity.** At -14 it kept 65.5%, against 46.0% for the code. At -2 they tied at about 71%.
**不调整时，重力变大后 PPO 更稳。** 在 -14 下 PPO 还有 65.5%，规则代码是 46.0%；在 -2 下两者都约 71%。

![No adaptation / 不调整](figures/2_zero_shot.png)

**With a little adaptation, the code recovered better**, to 95.0% and 98.5%. PPO reached 78.0% and 68.2%.
**允许少量调整后，规则代码恢复得更好**，到 95.0% 和 98.5%；PPO 是 78.0% 和 68.2%。

![After adaptation / 调整后](figures/3_adaptation.png)

## Results 2: numbers or pixels / 结果二：状态量还是画面

The rule code dropped from 97.0% to 87.0%. PPO results will be added when training ends.
规则代码从 97.0% 降到 87.0%。PPO 训练完后补上成绩。

![State vs pixels / 状态量对画面](figures/4_state_vs_pixels.png)

**Seeing was the hard part.** The state version took 4 revisions; the pixel version took 21 and grew from 503 to about 4,700 bytes. Most of that code only measures where the lander is and how far it tilts. Success jumped only after the tilt estimate improved (p18), and then the original control rules worked almost unchanged (p19, p20).
**难的是“看”。** 状态版改了 4 次；画面版改了 21 次，代码从 503 字节长到约 4,700 字节，其中大部分只是在量飞船在哪、歪了多少。直到倾角量准了（p18），成功率才跳上去，原来的控制规则几乎不用改（p19、p20）。

![Versions / 每一版](figures/5_pixel_versions.png)

Progress was not steady. p8 looked like 18/20, but a further 40 episodes gave 27/40, so later versions were checked on 40 or more episodes before one was chosen.
进步并不平稳。p8 一开始是 18/20，再测 40 局只有 27/40，所以后来选定版本前都至少测 40 局。

## How far to trust this / 可信度

- **One rule-code run.** PPO has 3 seeds; the code has a single history. Another run could turn out differently. / **规则代码只有一条迭代记录。** PPO 有 3 个种子，规则代码没有重复，换一次结果可能不同。
- **The agent had prior knowledge.** Claude knew this environment and control basics beforehand, so 8k against 690k steps is not a fair from-scratch comparison. The built-in human controller's source was not opened. / **编程助手有先验知识。** Claude 事先了解这个环境和控制常识，所以 8 千步对 69 万步不是公平的“从零学习”对比。自带人写程序的源码没有打开看。
- **The pixel code had extra help.** It started from the state version's rules and used known physics constants and the lander's outline. While debugging, true positions were printed once to check that the renderer was correct, and that check exposed the tilt error. PPO got none of this. / **画面版规则代码有额外帮助。** 它从状态版的规则出发，用了已知的物理常数和飞船外形。调试时为检查画面是否画对，打印过一次真实位置，也因此发现了倾角误差。PPO 没有这些帮助。
- **The images are simple.** One bright lander on a dark background is far easier than a photo. / **画面很简单。** 深色背景上一个亮的飞船，远比照片容易。
- **PPO was barely tuned.** It used standard settings; the pixel version used a small network because only a 4-core CPU was available. / **PPO 几乎没有调参。** 用的是常见配置；因为只有 4 核 CPU，画面版用了较小的网络。
- **-14 and -2 were picked after seeing the no-adaptation test scores**, because both sides dropped there. -14 is outside Gymnasium's allowed range and was set directly. / **-14 和 -2 是看过“不调整”的测试成绩后选的**，因为双方在那里都掉分。-14 超出 Gymnasium 允许的范围，是直接设置的。
- **Only environment steps are counted.** The agent's tokens were not measured. / **只统计了环境步数**，没有计量编程助手用掉的 token。

## Run it / 如何复现

Python 3.13, CPU only. / Python 3.13，只需要 CPU。

```sh
pip install -r requirements.txt
python make_figures.py                       # redraw figures / 重画图

cd exp1_gravity && mkdir -p runs
python zeroshot.py hl/v4.py -10,-14          # test rule code / 测规则代码
python zeroshot.py models/ppo1.zip -14       # test PPO / 测 PPO
python train_ppo.py 1 1000000                # train PPO / 训练 PPO

cd ../exp2_pixels
python test2.py code-pixel 0 1 20            # 20 test episodes / 测 20 局
python train_pix.py 1 1 1000000              # train pixel PPO, about 1-2 h / 训练画面版 PPO，约 1–2 小时
```

The test scripts append to `results/*.jsonl`. / 测试脚本会把结果追加到 `results/*.jsonl`。

| Path / 路径 | Contents / 内容 |
|---|---|
| `exp1_gravity/hl/` | `v0`–`v4` at -10; `g14_v5`–`v9` and `g2_v5`–`v7` after the change / 标准重力 5 版，两种新重力的后续版本 |
| `exp2_pixels/hl/` | `p0`–`p21`; `p20` is the one tested / 画面版 22 个版本，最终测的是 `p20` |
| `*/results/`, `*/models/` | raw scores and trained networks / 原始成绩和训练好的网络 |

## Credits / 致谢

The idea comes from Jiayi Weng's blog post, linked above. Environment: [Gymnasium](https://github.com/Farama-Foundation/Gymnasium). PPO: [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3). Code, experiments and write-up by Claude, directed by [@Thomasliu04](https://github.com/Thomasliu04).
想法来自上面链接的翁家翌博客。环境用 Gymnasium，PPO 用 Stable-Baselines3。代码、实验和文字由 Claude 完成，方向由 [@Thomasliu04](https://github.com/Thomasliu04) 决定。
