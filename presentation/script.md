# Presentation Script — Reinforcement Learning with Adversarial Co-Evolution

**Speaker:** 22100077 Kim, Dogyung
**Target length:** ~6–7 minutes at a natural pace. **Concept-only throughout** — no equations in the script *or* on the slides. Explain the ideas in plain language; the code slides still show the real code, which is where any curious viewer can see the math.
**How to use:** Each section maps to one slide. `[→]` marks an arrow-key step / animation. Numbers in `(~Xs)` are rough cumulative timings.

---

## 1 — Title  (~0:15)
Hello, my name is Dogyung Kim. My project is called **Reinforcement Learning with Adversarial Co-Evolution**. The big question is simple: what happens when two neural networks — a predator and its prey — learn at the same time, each one trying to beat the other?

## 2 — What is RL?  (~0:45)
First, a quick reminder of what reinforcement learning is. `[→]` Instead of showing the network the right answer, we let an **agent act**, give it a **reward** when it does well, and let it **figure out the behavior on its own** — the same way you'd train a dog with treats. Nobody tells it *how* to move; it discovers that from reward alone.

## 3 — References  (~1:05)
The project builds on three sources: **Sutton & Barto's** reinforcement-learning textbook for the fundamentals, the **PPO** paper for the learning algorithm, and the **GAE** paper for how we estimate whether an action was good. I implemented the core of these myself in PyTorch rather than using a black-box library.

## 4 — A predator and its prey  (~1:25)
Here's the setup. A **tiger** is the predator, and a **deer** is the prey. `[→]` They share one arena. The tiger wants to catch the deer; the deer wants to survive. Both are neural networks, and — this is the key — **they learn at the same time**, so each one is a moving target for the other.

## 5 — The chase  (~1:40)
This is a live 3D view of that chase. The deer weaves and flees, the tiger pursues. Everything you see here is **learned behavior**, not scripted.

## 6 — Vision, range & speed  (~2:00)
The two animals are deliberately **asymmetric** — a tradeoff between speed and sight. The **deer is faster** (speed 6.5), but it sees **less**: a narrow 60-degree cone with short range. The **tiger is slower** (6.0) but **sees more** — a wider 70-degree cone with longer range, for locking onto prey. Each one outputs just two continuous actions: **move and turn**.

## 7 — What is a reward function?  (~2:20)
So how do they learn? Through the **reward function** — the single signal that says "that was good" or "that was bad." It's the only thing we control. Everything the agents do emerges from chasing this number.

## 8 — Our reward design  (~2:40)
Our design is a tug-of-war. Every moment it survives, the **deer earns reward**; the **tiger is penalized** until it makes a catch. And each episode has a **30-second time limit** — so the deer wins by running out the clock, and the tiger wins by catching first. One animal's gain is the other's loss.

## 9 — Actor & Critic  (~3:10)
Each brain has **two parts**. `[→]` The **Actor** is the *driver* — it decides what action to take. `[→]` The **Critic** is the *coach* — it doesn't act, it just judges how good the current situation is. The Actor acts, the Critic evaluates, and the gap between them is what drives learning.

## 10 — Advantage, an example  (~3:30)
That gap has a name: **advantage** — how much better an action did than the Critic **expected**. `[→]` Here the Critic expected **+0.1**. `[→]` The deer dodged the tiger, so the actual outcome was **+0.4** — better than expected. `[→]` Better than expected, so we **reinforce that move** and make it more likely; if it were worse, we'd discourage it. Subtracting the Critic's expectation as a **baseline** is what makes the learning signal **steady** instead of noisy.

## 11 — Actor (the code)  (~4:00)
This is the policy network. Since the actions are continuous, the policy is **probabilistic** — the network outputs a typical action and then **samples around it**, and that randomness is how the agent **explores**. `[→]` A shared body of two **Linear-then-Tanh** layers turns the observation into features. `[→]` **Tanh** matters because, without a nonlinearity, stacked layers collapse into one straight line — Tanh adds the curve, and its smooth, bounded shape keeps training stable. `[→]` The weights use **orthogonal initialization**, which keeps the signal a steady size as it flows through the layers, so it neither blows up nor fades — and the action head starts **tiny**, so the agent begins with gentle, near-zero moves. `[→]` Two heads come out: the **average action**, and a learnable **exploration width**. `[→]` Together they form the distribution the agent samples from, `[→]` and the same network is used three ways — sample to explore, re-score old actions for the update, and take the average for clean playback. *(last cue spans the three usage steps — press → through them)*

## 12 — Critic (the code)  (~4:20)
The Critic estimates **how good a state is** — the reward it expects to collect from here on. `[→]` It shares the same Linear-Tanh body, `[→]` but ends in a **single number** instead of two heads. `[→]` It learns by simple **regression** — nudging that number toward what actually happened — and it's exactly the **baseline** the advantage subtracts. No distribution, no sampling, just "how good is this state?"

## 13 — PPO, a little at a time  (~4:40)
The update rule is **PPO**, and its one idea is **change the policy only a little at a time**. We look at how much **more or less likely** an action became after an update — and if that change is too big, a single step can **wreck** the policy. So PPO **caps** that change to a small range and ignores anything beyond it — a simple safety rail that keeps every step small and stable.

## 14 — Where PPO fits  (~5:00)
And to be clear about *where* PPO lives: you already know the deep-learning loop — input, network, **loss**, backprop. PPO only changes **one box: the loss**. Normal deep learning has a label to copy; reinforcement learning has none — so PPO *builds* the loss for us, out of the reward and the advantage.

## 15 — The PPO update (code)  (~5:25)
In code the loss has three parts. `[→]` Re-score the old actions with the current policy, `[→]` measure how much the probability changed, `[→]` and **cap** that change so the step stays small — that cap is the heart of PPO. `[→]` Add a **value loss** so the Critic's predictions get more accurate, `[→]` and an **entropy bonus** that keeps the agent a little uncertain, so it **keeps exploring** instead of locking in too early. `[→]` Then it's ordinary deep learning — backprop and one **Adam** step downhill.

## 16 — GAE  (~5:45)
How do we estimate the advantage? Looking only **one step ahead** is steady but short-sighted; waiting until the **end of the episode** is accurate but very noisy. **GAE** blends the two — it looks several steps ahead and gives nearer steps more weight, fading out the far future. A single knob controls that blend, trading off **noise versus bias**.

## 17 — GAE in code  (~6:00)
It's computed in a single **backward pass** — from the last step to the first, carrying a running total. `[→]` Each step adds its own little surprise and fades the future. `[→]` Out come two things: the **advantage** to train the Actor, and the **target value** to train the Critic.

## 18a — Before training (random)  (~6:10)
Let's actually watch them learn. First — before any training at all — the networks are **completely random**. See how the deer and the tiger just **twitch and drift in place**, barely moving? There's no chase and no fleeing; they don't know anything yet. This is our **zero point**.

## 18b — Learning over time (split: 20 · 100 · 400 · 1000)  (~6:40)
Now four snapshots side by side as training goes on — all playing at once. *(point to each panel in turn)* At **iteration 20 — about twenty thousand steps in** — it's still almost random, just small drifting moves. By **100 iterations, a hundred thousand steps**, the deer and the tiger move more purposefully, but they mostly just **go in circles** — no real chase yet. By **400 — four hundred thousand steps** — a clear **chase-and-flee** appears, and here the **tiger has the upper hand**, hunting well. And by **1000 iterations — a million steps** — the **deer has learned how to escape**, dodging and slipping away. So the rough trend is: **random → circling → the tiger learns to hunt → the deer learns to escape.**

*(Note: 1 iteration = 1,000 environment steps, so 20 / 100 / 400 / 1000 iters ≈ 20k / 100k / 400k / 1M steps.)*

## 18c — Final policy (iteration 2000, full screen)  (~7:10)
And here's the final result — **iteration 2000, about two million steps**, full screen. This is the balance the two settled into after all that back-and-forth. Watch the deer **weave unpredictably** to keep its distance, while the tiger **commits decisively** to the chase. Neither one wins for good: some rounds the deer runs out the clock, some rounds the tiger makes the catch. That endless **co-adaptation** — two neural networks forcing each other to get better — is exactly what this project set out to show.

## 19 — The graph & the numbers  (~6:45)
The learning curve tells the story numerically. Early on the deer dominates because the tiger is clueless. Then the tiger learns to hunt — its biggest surge is around iteration 1450, where it briefly overtakes the deer — and then the **deer counter-adapts and recovers**. The two rewards always move **opposite**: that back-and-forth is a genuine **arms race**, with no permanent winner.

## 20 — Does regularization help?  (~7:05)
I also tested two regularizers — **L2 weight decay** and **Critic dropout** — against the plain baseline. The result was interesting: **performance didn't change at all**. The only measurable effect was that regularization made the **tiger explore less**, while the deer was completely unaffected. For this task, the simple baseline was already enough.

## 21 — What I'd explore next  (~7:25)
If I had more time: I originally planned a **CNN policy** on camera images with filter visualization, and a **mode-collapse study** mirroring GAN-style training failure — but I cut those to keep the scope realistic. Going forward, I'd make the world more lifelike: a tiger that **ambushes** instead of only chasing, a deer that must **pause to graze**, and fixing cases where agents get **stuck against walls**.

## 22 — Thank you  (~7:35)
So that's the journey — from a single reward function to a living arms race between two neural networks. Thank you, and I'm happy to take any questions.

---

### Timing notes
- A natural read lands around **6–7 minutes**.
- **No equations anywhere** — neither slides nor script. Keep it conceptual; if someone wants the math, the **code slides** (Actor / Critic / PPO / GAE) show the real implementation.
- The code slides (11 and 15) have the most `[→]` steps — pace your arrow presses with the sentences so each diagram animates as you say it.
- Rehearse the transitions at **9→10** (Actor/Critic → advantage) and **13→14→15** (PPO concept → where it fits → code); those three carry the core idea.
