# Reinforcement Learning with Adversarial Co-Evolution
### A predator–prey ecosystem where two neural networks learn to outsmart each other

**Student:** 22100077 Kim, Dogyung
**Course:** Deep Learning — Term Project

▶️ **Presentation video (~7 min):** [Watch on YouTube](https://youtu.be/9VSJ5kDQ5X0)

---

## Abstract

This project explores co-evolution in reinforcement learning using a predator-prey setup. A deer and a tiger are each controlled by a separate neural network and trained at the same time in Unity ML-Agents. The core components, Actor-Critic, PPO, and GAE, are all built from scratch in PyTorch. No pre-built RL library is used. After about 2 million steps, a real back-and-forth competition develops. Neither side wins permanently. Each time one side improves, the other side adjusts. The two agents also develop in opposite directions. The deer gets more unpredictable because being predictable means getting caught. The tiger gets more decisive because it needs to commit to a target. Two regularization methods are tested as well, L2 weight decay and Critic dropout. Neither improves the overall performance. The only effect is that the tiger explores less. The baseline was already sufficient without any regularization.

---

## 1. Introduction

Reinforcement Learning is one of the widely used methods in Physical AI fields nowadays. Through this project, this paper introduces what reinforcement learning is and what concepts are used for it. To show what reinforcement learning is, this project trains two neural networks at the same time where each tries to beat the other. A deer and a tiger are placed in a Unity ML-Agents ecosystem and both are trained simultaneously with PPO implemented from scratch in PyTorch. Each agent is part of the other's environment. So when one side gets better, the other side faces a harder problem. This back-and-forth improvement is called co-evolution. This project has two goals. First, to implement the core components from scratch including the policy network, value network, PPO, and GAE to truly understand how they work. Second, to study how design choices like architecture, initialization, and regularization change the way two competing networks learn.

---

## 2. Task and Environment

The deer is faster but sees less. It has speed 6.5, FOV 60°, range 6, and 72-dim observation. The tiger is slower but sees more. It has speed 6.0, FOV 70°, range 10, and 50-dim observation. Both output 2 continuous actions which are move and turn. Each episode is 30 seconds which equals 300 steps. Reward is a tug-of-war. The deer earns reward for every moment it survives, and the tiger is penalized until it makes a catch. So one side's gain is the other's loss. Unity ML-Agents is used for simulation and rendering, and PyTorch is used for learning.

---

## 3. Method

**3.1 Actor-Critic networks.** Each agent has two networks sharing an MLP body. The Actor maps an observation to a Gaussian over the two actions with a mean and a learnable log-std. Sampling from it is the exploration. Tanh activations add the nonlinearity needed for complex behavior and keep training stable. Orthogonal initialization keeps activation magnitudes stable across layers, and the action head starts tiny with std 0.01 for a gentle start. The Critic maps an observation to a single scalar value V(s). It is trained by MSE regression and serves as the baseline for the advantage.

**3.2 PPO objective.** PPO updates the policy a little at a time. It compares new and old policies via the probability ratio and clips it to [1−ε, 1+ε], taking the minimum. The loss is clipped policy loss plus value loss plus entropy bonus. The entropy bonus keeps the policy exploring.

**3.3 GAE.** The advantage is how much better an action did than the Critic expected. It is estimated with GAE by blending short and long-horizon estimates via one λ knob, computed in a single backward pass per rollout.

**Hyperparameters:** Adam, lr 3e-4, clip ε 0.2, value coef 0.5, entropy coef 0.01, update epochs 4, minibatch 256, max grad norm 0.5, γ 0.99, λ 0.95, hidden 256, rollout 1000 steps per iter, total 2000 iterations which is about 2,000,000 steps.

---

## 4. Experiments

Two experiments are conducted. First is the baseline where both agents are trained simultaneously for 2000 iterations, logging reward and policy entropy. Second is the regularization study with three runs under identical settings which are baseline with none, L2 weight decay with wd 1e-3, and Critic dropout with p 0.2 applied to the value network only. Metrics are average return and policy entropy as a proxy for remaining exploration.

---

## 5. Results and Analysis

### 5.1 Baseline

![Baseline learning curve — deer vs tiger average reward](my_drl/plots/reward.png)

The deer and tiger rewards move in opposite directions and neither side wins permanently. At iter 20, the deer is +0.15 and the tiger is −0.05 because the tiger has not learned to catch yet. At iter 100, both sides are roughly even and mostly just circling each other. At iter 400, the tiger starts to hunt and reaches +0.08. At iter 1000, the deer learns to dodge and recovers to +0.10. At iter 2000, both sides are balanced again. The tiger's biggest moment is around iter 1450 where it reaches +0.21, but then the deer adapts and brings it back down. Exploration also changes differently for each agent. The deer's entropy rises from 2.84 to 3.87. Being predictable means getting caught, so it becomes more random. The tiger's entropy falls from 2.84 to 2.64. It becomes more decisive because it needs to commit to a target.

### 5.2 Behavior over training

Watching the replays shows how behavior develops from just reward signals. At the start, both agents move randomly. Around iter 100, they start circling each other. Around iter 400, the tiger begins actually chasing the deer. Around iter 1000, the deer learns to escape. By iter 2000, both sides are in a balanced competition.

### 5.3 Regularization

![Experiment comparison — baseline vs L2 vs Critic dropout](my_drl/plots/cmp_all3.png)

All three runs show similar rewards. Regularization does not improve performance. The only difference is the tiger explores less. Baseline entropy is about 2.65, dropout is about 2.45, and L2 is about 2.30. The deer shows no difference at all. This means regularization only makes the tiger more conservative, and the baseline was already good enough without it.

---

## 6. Conclusion

Training two networks against each other from scratch produced a real competition. Neither side wins permanently and each side forces the other to improve. The most clear result is that policy entropy splits by role. The deer becomes more random and the tiger becomes more decisive. Regularization does not change the performance and only makes the tiger explore less. Implementing Actor-Critic, PPO, and GAE from scratch made it possible to understand how each part actually works instead of just using it as a black box.

---

## 7. Future Work

Several things were planned but cut for scope. These include a CNN policy on camera-image input with filter and feature-map visualization, a mode-collapse study, and Batch Normalization and generalization tests. For a more realistic ecosystem, a tiger that ambushes rather than only chasing and a deer that must pause to graze as a risk and reward trade-off are considered. Also, fixing cases where agents get stuck against walls is needed.

---

## References

1. R. S. Sutton & A. G. Barto, *Reinforcement Learning: An Introduction* (2nd ed.), MIT Press.
2. J. Schulman et al., "Proximal Policy Optimization Algorithms," 2017.
3. J. Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation," 2016.
4. Unity ML-Agents Toolkit.

---

## Code

```
my_drl/
  networks.py   # Actor (Gaussian policy) & Critic (value) — MLP, Tanh, orthogonal init
  ppo.py        # PPO agent: clipped objective, value + entropy loss, Adam update
  buffer.py     # rollout buffer + GAE (backward pass)
  train.py      # simultaneous deer/tiger training loop (on-policy)
  play.py       # replay a checkpoint in Unity (for demo videos)
  plot.py       # learning curves (reward.png, overview.png)
  compare.py    # multi-run comparison (cmp_all3.png)
```

```bash
conda activate mlagents
cd my_drl
python train.py                 # train
python plot.py --smooth 15      # plot learning curves
python play.py --tag iter2000 --steps 600 --wait   # replay final policy
```
