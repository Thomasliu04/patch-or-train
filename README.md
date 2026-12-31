# patch-or-train

**English** | [简体中文](README.zh-CN.md)

**Patch the code, or train the network?** Four small experiments on LunarLander compare two ways to improve a policy:

- **PPO** trains a neural network with gradients.
- **Rule code** is a short program. An AI coding agent reads its failures and rewrites it, with no gradients.
- **Hybrid** (experiments 3 and 4) uses a small network to read the image and rule code to decide.

## Summary

- **Gravity changed, no adaptation:** PPO was sturdier under heavier gravity (65.5% against 46.0% success at -14).
- **After about 49k steps of adaptation:** the rule code recovered better (95.0% against 78.0% at -14, 98.5% against 68.2% at -2).
- **Images instead of numbers:** both got worse, and the code stayed ahead (87.0% against 56.5%). We had guessed its advantage would disappear. On these simple images it did not, but the code took far more work to write.
- **A network to see, code to decide:** this hybrid reached 95.3% from images, close to the 97.0% the same rules get from exact numbers. Its network was trained on the simulator's true state, help the other two did not have.
- **New picture style:** both image systems fell to 0%. Editing code recovered with far fewer steps (76.5% after about 1k steps, against 41.8% for retraining after 3k). By about 49k steps they were level (84.0% and 82.7%).

These are small experiments on one simple environment, with a single rule-code run. Treat them as a hint, not a general result.

## Motivation

Jiayi Weng's [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) argues that a coding agent can improve a policy by editing its source code, a loop he calls *Heuristic Learning*.

A reinforcement learning course describes policy iteration as "evaluate, improve, repeat". Both methods here follow that loop. They differ in what gets changed: network weights or source code. These experiments ask when each one is the better choice.

1. **Gravity:** when the physics changes, which one copes better, before and after a little adaptation?
2. **Pixels:** does the code's advantage survive when it sees only an image instead of 8 clean numbers?
3. **Hybrid:** if a small network does the seeing, can the simple rules get back to their original score?
4. **New style:** when the picture changes, is it faster to retrain the network or edit the code?

## Design

| Player | How it is made |
|---|---|
| PPO | Stable-Baselines3, 3 random seeds |
| Rule code | Written and revised by Claude (Opus 5.6) acting as the coding agent |
| References | A random policy, and the human-written controller that ships with Gymnasium |

- **Success** means a score of at least 200 in one episode.
- **Seeds are separate.** Iteration used training seeds from 0 up. Final scores use 200 unseen episodes (seeds 100000–100199).
- **Every environment step** spent on the rule code is logged in `hl/ledger*.jsonl`.

**Experiment 1.** Learn at gravity -10, then test at six gravities with no changes. Then give each side about 49k steps at the new gravity (-14 or -2) and test again.

**Experiment 2.** Same physics, with each action held for 4 frames. One group sees the 8 state numbers. The other sees only the last four 120×80 grayscale images, and has to work out position, tilt, speed and ground contact from pixels.

<p align="center"><img src="figures/pixel_sample.png" width="420" alt="The 120x80 image, enlarged"><br><em>What the pixel group sees, enlarged</em></p>

**Experiment 3.** Same images and physics as experiment 2. A small network (about 404k parameters) turns the last four images into the 8 state numbers. The 503-byte rules from experiment 1 then choose the action, unchanged.

- **Training:** the network learns by supervised learning, with the simulator's true state as the answer. The rules fly the first quarter of the data using the true state. The hybrid flies the rest itself, so the network also sees the situations its own mistakes lead to.
- **Budget:** about 147k physics steps per network, the same as the pixel rule code used in total. There are 3 random seeds.
- **One hand-written step:** the network sees a 32×32 window around the brightest pixels, not the full image.

**Experiment 4.** Same physics, new picture: bright sky, random clouds, textured ground, a dark lander and noise in every frame. The style was fixed before either side began adapting. Each side may use up to about 49k physics steps.

- **Editing code:** the agent revises the pure pixel code from experiment 2.
- **Retraining:** the hybrid's network from experiment 3 is trained further on the new images, again with the simulator's true state as the answer. Its hand-written window step looked for bright pixels, so one edit made it look for dark ones. The decision rules stay the same. There are 3 seeds.

<p align="center"><img src="figures/style_change.png" width="480" alt="Old style above, new style below"><br><em>Old style (top) and new style (bottom), same moments</em></p>

## Results 1: changing gravity

**Both learned the original task.** At gravity -10 the rule code succeeded 100% of the time and PPO 99.0%. The code passed 200 points after about 8k steps, PPO after about 690k on average.

![Learning speed](figures/en/1_learning.png)

**Without adaptation, PPO was sturdier under heavier gravity.** At -14 it kept 65.5%, against 46.0% for the code. At -2 they tied at about 71%.

![No adaptation](figures/en/2_zero_shot.png)

**With a little adaptation, the code recovered better.** It reached 95.0% at -14 and 98.5% at -2. PPO reached 78.0% and 68.2%.

![After adaptation](figures/en/3_adaptation.png)

## Results 2: numbers or pixels

**Both got worse with images, and the rule code stayed ahead.** We had guessed the code's advantage would disappear here. It did not.

| Success over 200 test episodes | 8 state numbers | 120×80 image |
|---|---:|---:|
| Rule code | 97.0% | 87.0% |
| PPO, mean of 3 seeds | 79.3% | 56.5% |
| PPO, each seed | 60.5%, 78.5%, 99.0% | 54.0%, 57.0%, 58.5% |

Each PPO run made 1M decisions, up to 4M physics steps. The pixel code used about 147k physics steps across all its versions.

**State PPO was run twice.** With experiment 1's discount of 0.999 it scored 54.0%, 100% and 27.0% (mean 60.3%), often hovering until time ran out. Because each decision now spans 4 frames, we then reran it with 0.99, the value the pixel version uses. The table and chart show that second run, which is the more favourable one for PPO.

![State vs pixels](figures/en/4_state_vs_pixels.png)

**For the code, seeing was the hard part.** The state version took 4 revisions. The pixel version took 21 and grew from 503 to about 4,700 bytes, most of it spent measuring where the lander is and how far it tilts. Success jumped once the tilt estimate improved (p18). After that, the original control rules worked almost unchanged (p19, p20).

![Pixel versions](figures/en/5_pixel_versions.png)

**Progress was not steady.** p8 looked like 18/20, but 40 more episodes gave 27/40. The final candidates were therefore checked on at least 40 episodes each.

## Results 3: a network to see, code to decide

**The hybrid recovered most of what the rule code lost.** It reached 95.3% on the 200 test episodes, against 87.0% for pure code on the same images.

| Success over 200 test episodes | Input | Success |
|---|---|---:|
| PPO, mean of 3 seeds | image | 56.5% |
| Rule code | image | 87.0% |
| **Hybrid, mean of 3 seeds** | image | **95.3%** (95.5%, 94.0%, 96.5%) |
| Rule code | 8 state numbers | 97.0% |

![Hybrid](figures/en/6_hybrid.png)

**This suggests the pure code's weak spot was seeing, not deciding.** The decision rules are the original ones from experiment 1, and a better reading of the image was enough to bring most of the score back.

**The small remaining gap seems to come from motion and tilt.** On 100 validation episodes per network, we replaced one reading at a time with its true value. Success went from 93.3% to 96.7% with true velocity, 96.0% with true tilt and 95.7% with true spin. True position or ground contact changed little. These differences are only a few points, so treat them as a hint.

**The first network failed to learn in time.** It read the full image, and training was too slow on this CPU, so we stopped it before it finished. The 32×32 window made the readings far more accurate for the same training time.

## Results 4: a new picture style

**Editing code recovered with far fewer steps, then the two ended level.** With no changes, both scored 0%.

![Recovery](figures/en/7_style_recovery.png)

| Success over 200 test episodes | Old style | New style, unchanged | After up to 49k steps |
|---|---:|---:|---:|
| Pure pixel code | 87.0% | 0% | 84.0% |
| Hybrid, mean of 3 seeds | 95.3% | 0% | 82.7% (85.0%, 81.5%, 81.5%) |

**One edit did most of the work.** The first revision (`d1`) was written after watching about 1,100 steps of failure and reached 76.5%. It adds a "translation" step that turns each new frame back into the old style, and leaves the rest of the code alone. Three later revisions scored between 84.0% and 88.5%, too close together to rank. `d4`, the last one, was chosen as the final version before any testing.

**The network improved steadily but slowly.** It went from 41.8% at 3k steps to 73.5% at 24k and 82.7% at 49k. It was still rising, so more steps might bring it closer to its old 95.3%.

**The same translation also rescued the hybrid without any retraining.** Placed in front of the unchanged experiment 3 network, it gave 81.3% (80.0%, 82.5%, 81.5%), about the same as 49k steps of retraining.

## Discussion: what belongs in code, and what belongs in a model

This section comes from discussing the results afterwards. It is our reading, not something the experiments prove, and untested points are marked.

**1. Fixed things suit code.** In a Moon landing, gravity, thrust, the lander's shape and the target are mostly known, so a network need not rediscover them by trial and error. [Apollo's descent guidance](https://www.nasa.gov/wp-content/uploads/static/history/alsj/ApolloDescentGuidnce.pdf) used explicit equations, with targets loaded into the onboard computer before launch. This setting therefore favours rule code from the start.

**2. "Fixed" assumes the author foresaw everything that can change.** Here, a gravity change took the rules from 100% to 46%, and a new picture style took them to 0%. In real life, [HAKUTO-R](https://www.space.com/moon-lander-ispace-hakuto-r-crash-lunar-terrain) passed over a crater rim, its software judged the altitude reading to be wrong, and it crashed after believing it had reached the surface while still about 5 km up.

**3. Write down what you can explain, and learn what you cannot.** Which part is larger depends on the task. There are at least two ways to mix them:

| Mix | Code does | Network does | Status |
|---|---|---|---|
| Network sees | Decisions | Reads the state from the image | Experiment 3, 95.3% |
| Network fine-tunes (residual RL) | Main decision framework | Small corrections to the code's actions | Not tried |

**4. When the rules are clear, a large model mainly adds speed, not intelligence.** Once written, the rules run without any large model. Intelligence more likely matters when rules fail. Finding that the pixel code's real problem was its tilt estimate, or thinking to "translate" the new images back to the old style, took diagnosis rather than copying known rules.

| Stage | How strong a model it may need |
|---|---|
| Running finished rules | No large model |
| Turning clear rules into code | A small model may be enough (untested) |
| Finding causes of failure and new ideas | A stronger model may help (untested) |

**Worth testing next:**

- Give a small and a strong model the same two jobs: write the state rules, and repair the code after the style change. Compare success, number of revisions and token cost. All code here came from one model, so no conclusion is possible yet.
- Add random wind and thrust errors, then compare pure rules, pure PPO, and rules plus small learned corrections.

## Limitations

- **In experiment 4, one agent played every part.** Claude designed the new style and wrote both fixes, so it already knew how the images were drawn, including the lander's colours. A less familiar change could be harder to fix in code.
- **"Faster" means fewer environment steps.** Retraining took about 10 minutes of computing per network. The agent's own time and tokens were not measured. The code side also looked at a few preview episodes that are not in its step log (at most about 1,100 steps, mostly before `d1`); including them it stays within the 49k budget. The style is just one example.

- **The hybrid had the most help.** Its network was trained on the simulator's true state, which neither PPO nor the pure pixel code learned from. A real robot would need sensors or labelled images for this. So 95.3% against 56.5% does not show that hybrids beat PPO in general.
- **The hybrid's 147k steps leave out design work.** The stopped first version and the comparison of network designs used roughly another 300k steps.

- **One rule-code run.** PPO has 3 seeds; the code has a single history, so another run could turn out differently.
- **The agent had prior knowledge.** Claude knew this environment and control basics beforehand, so 8k against 690k steps is not a fair from-scratch comparison. It did not open the built-in controller's source.
- **The pixel code had extra help.** It started from the state version's rules and used known physics constants and the lander's outline. True positions were also printed once to check the renderer, which exposed the tilt error. PPO got none of this.
- **The images are simple.** One bright lander on a dark background is far easier than a photo.
- **PPO was barely tuned, and its seeds vary a lot in experiment 2.** The pixel version used a small network, because only a 4-core CPU was available, and its training scores rose slowly to the end. More training or tuning could raise it.
- **-14 and -2 were chosen after seeing the no-adaptation scores**, because both sides dropped there. -14 is outside Gymnasium's allowed range and was set directly.
- **Only environment steps are counted.** The agent's tokens were not measured.

## Run it

Python 3.13, CPU only.

```sh
pip install -r requirements.txt
python make_figures.py                   # redraw all figures

cd exp1_gravity && mkdir -p runs
python zeroshot.py hl/v4.py -10,-14      # test the rule code
python zeroshot.py models/ppo1.zip -14   # test PPO
python train_ppo.py 1 1000000            # train PPO

cd ../exp2_pixels
python test2.py code-pixel 0 1 20        # 20 test episodes from pixels
python train_pix.py 1 1 1000000          # pixel PPO, about 80 minutes on 4 cores with 3 seeds in parallel
python train_pix.py 0 1 1000000 g99      # state PPO, discount 0.99

cd ../exp3_hybrid
python hybrid.py val 0 20                # hybrid, 20 validation episodes
python hybrid.py train 0                 # train its network, about 15 minutes

cd ../exp4_style
python code_test.py d4 20                # edited code on the new style, 20 test episodes
python retrain.py val 0 49 20            # retrained hybrid, 20 validation episodes
```

Test scripts append to `results/*.jsonl`.

| Path | Contents |
|---|---|
| `exp1_gravity/hl/` | `v0`–`v4` at gravity -10; `g14_v5`–`v9` and `g2_v5`–`v7` after the change |
| `exp2_pixels/hl/` | `p0`–`p21`; `p20` is the version tested |
| `exp3_hybrid/` | `hybrid.py` is the whole system, `rules.py` the unchanged rules, `oracle.py` the true-value check, `full_image_attempt.py` the stopped first version |
| `exp4_style/` | `style.py` draws the new style, `hl/d0`–`d4` are the code versions (`d0` is `p20`), `retrain.py` is the network side |
| `*/results/`, `*/models/` | Raw scores and trained networks |

The first comment line of each rule-code version says which failure it fixes. Code comments are in Chinese.

## Credits

The idea comes from Jiayi Weng's post, linked above. Built with [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3). Code, experiments and write-up by Claude, directed by [@Thomasliu04](https://github.com/Thomasliu04).
