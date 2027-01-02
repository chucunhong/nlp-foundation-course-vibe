---
title: RL with verifiable rewards and reasoning models: GRPO, DAPO, GSPO
---
Since o1 (September 2024) and DeepSeek-R1 (January 2025), models learn to **think at length** before answering. The reward is no longer human preference but **right or wrong, checked by a machine**: maths answers, code tests. That is **RLVR**.

## From REINFORCE to PPO

To raise the probability of good answers:

$$\nabla J=\mathbb E_{y\sim\pi}\big[A(y)\,\nabla\log\pi(y)\big],\qquad A=R-\text{baseline}$$

::math::
**Meaning.** $\nabla\log\pi(y)$ is the direction that makes answer $y$ more likely. $A(y)$ is the force: positive lifts the answer, negative pushes it down. $\mathbb E$ is the average over answers the model writes itself.

**Why.** Common answers are sampled often, so they would collect rewards many times. $\nabla\log\pi=\nabla\pi/\pi$ contains a division by $\pi$ that exactly offsets this. We subtract a baseline because the lesson is "better than usual", not "scored something".

**Example.** A question the model usually gets right 60% of the time. A right answer: $A=1-0.6=+0.4$. A wrong one: $A=0-0.6=-0.6$. On an easy question (right 90%), a right answer earns only $+0.1$, since there is little new to learn.
::endmath::

Subtracting a baseline does not bias the gradient but reduces its variance: reward what is **better than expected**, not whatever scores above zero.

**PPO** reuses a batch of samples for several updates, so it needs a correction factor $\rho=\pi/\pi_{old}$ and clips it: $\min(\rho A,\ \text{clip}(\rho,1-\epsilon,1+\epsilon)A)$. PPO's baseline is a value network as large as the model itself.

## GRPO: the baseline is your own group

For each question draw $G$ answers, score them, and normalize **within the group**:

$$A_i=\frac{R_i-\text{mean}(R)}{\text{std}(R)}$$

::math::
**Meaning.** Compare each answer with **the others in its group** for the same question: above average is positive, below is negative.

**Why.** Subtracting the mean is fair to both easy and hard questions. Dividing by the standard deviation (std) gives every question a push of similar size.

**Example.** A hard question with one right answer out of 4: $(1,0,0,0)$, mean 0.25, std 0.433. The right answer gets $+1.73$, each wrong one $-0.58$. The rarer the right answer, the harder it is pushed up.
::endmath::

No value network.

**By hand:** 4 answers with scores $(1,0,0,1)$: mean 0.5, standard deviation 0.5, so $A=(+1,-1,-1,+1)$. If all 4 are right, $A=0$: a question that is too easy (or too hard) **teaches nothing**.

::play grpo::

::code 1::

REINFORCE barely moves here because it uses the raw advantage (tiny when correct answers are rare) and updates once per batch. It is not incapable: raise `iters` to 4000 or `lr` to 5 and it also gets close to 100%. GRPO normalizes the scale of the signal, so the learning rate needs less tuning.

## The line after GRPO

| Name | What it fixes |
|---|---|
| **Dr. GRPO** (2025) | drops division by std and by length; both bias towards too easy/hard questions and encourage long wrong answers |
| **DAPO** (2025) | looser upper clip than lower (0.28 vs 0.2) to preserve entropy; skips all-right/all-wrong groups; token-level loss; soft penalty for overlong answers |
| **GSPO** (Qwen, 2025) | ratio $\rho$ for the **whole sequence** instead of per token: $\left(\pi/\pi_{old}\right)^{1/|y|}$. Much more stable with MoE |
| VAPO, VinePPO | bring back a value network or Monte Carlo estimates |
| CISPO (MiniMax) | clip the coefficient but keep the gradient |
| GVPO, SPO, RLOO, REINFORCE++ | other baselines and variance handling |
| Tree/segment GRPO | branch to find out which step deserves credit |
| SDPG, OPSD (2026) | add a dense signal from self-distillation ([[chung-cat]]) |

::code 2::

Look at rows 2 and 3: dividing by std inflates the signal in lopsided groups.

## Entropy collapse: when the model stops exploring

RL rewards a correct solution, its probability rises, and next time it is sampled even more. This loop makes policy entropy drop fast; all answers in a group become alike, advantages go to 0 and **learning stops**. How much one token changes the entropy depends on where it stands:

::code 3::

Rewarding a token that was **already likely** lowers entropy; rewarding a **rare** one raises it. Ways to keep it up:

- **An entropy bonus** in the loss: simple, but it also raises entropy where only one word is right, and can produce garbled text.
- A wider upper clip (DAPO), or down-weighting the tokens that reduce entropy most. STEER (ACL 2026, 2510.10150) estimates each token's entropy change and weights it accordingly.
- **Monitor**: mean entropy, the share of all-correct or all-wrong groups, and the number of genuinely different solutions per group.

::more Commitment $q$: one dial between SFT and RL::

Why does the standard recipe do SFT **first** and RL second? [Commitment tuning](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/) (Google, December 2026) answers with a family of losses that has one parameter $q\in[0,1]$. Let $p$ be the probability that the model answers a question correctly. Every loss in the family has the **same gradient direction** and differs only in a multiplier:

$$\nabla J_q = p^{-q}\,\nabla p$$

::math::
**Meaning.** Every loss in the family pulls in **the same direction** $\nabla p$; $q$ only decides **how hard** when $p$ is still small.

**Why.** The derivative of $\ln p$ is $\frac1p\nabla p$: SFT multiplies the force by $1/p$ on its own. RL maximizes $p$ itself, so nothing is multiplied. Written as $p^{-q}$, the two become the ends of one slider.

**Example.** A hard question with $p=0.01$. $q=0$: factor 1. $q=0.5$: factor 10. $q=1$: factor 100.
::endmath::

- $q=0$: maximize $p$, which is RL with a right/wrong reward.
- $q=1$: maximize $\ln p$, the log-likelihood of the answer, like SFT.

For a question with $p=10^{-9}$, $q=1$ amplifies the gradient a billion times, while at $q=0$ it is practically zero. That is **cold start**: GRPO stands still when every sample is wrong. The price is that a high $q$ **memorizes wrong labels too**. If a question's labels occur with frequencies $r_y$, solving the optimization (a Lagrange multiplier) gives $p_y\propto r_y^{1/q}$: $q=1$ copies the noise exactly, and $q\to0$ puts everything on the most common label.

::code 4::

::play commit::

So SFT followed by RL is a walk from $q=1$ down to $q=0$. A value in between can merge the two stages: the **GARL** algorithm samples reasoning from the model itself, scales the gradient by the factor above, and learns directly from question–answer pairs with no worked solutions. According to the authors, from a cold start GRPO scored 0 on all three datasets they tried, while GARL escaped once $q$ passed a model-specific threshold (roughly 0.5–0.85).

::end::

## The R1 recipe

1. **R1-Zero**: RL only, from a base model, reward = correct answer + correct format. Thinking length grows by itself and self-checking appears.
2. **R1**: light SFT → RL → filter good samples → SFT → final RL.
3. **Distillation**: SFT small models on R1's solutions; much cheaper than direct RL.

Similar: Kimi k1.5, QwQ, Qwen3 (thinking on/off), Magistral. **s1** (2025): 1,000 examples and "budget forcing" (inserting the word "Wait").

::more Scaling laws for RL: an S-curve::

Pretraining follows a power law: keep adding and the loss keeps falling smoothly ([[pretrain]]). RL is different: flat, then a fast rise, then a **ceiling**. [ScaleRL](https://arxiv.org/abs/2510.13786) (2025, more than 400,000 GPU-hours of experiments) fits each run with:

$$R(C)=R_0+\frac{A-R_0}{1+(C_{\text{mid}}/C)^{B}}$$

::math::
**Meaning.** $R_0$ is the starting score, $A$ the ceiling, $C$ the compute, $C_{\text{mid}}$ the point **halfway there**, and $B$ says how steep the climb is.

**Why.** When $C$ is tiny the denominator is huge, so $R\approx R_0$. When $C$ is very large, $(C_{\text{mid}}/C)^B$ goes to 0, so $R\approx A$. In between it climbs fast: an S shape.

**Example.** $R_0=0.2$, $A=0.8$, $C_{\text{mid}}=100$, $B=1$. $C=100$: 0.5. $C=300$: 0.65. $C=900$: 0.74. Tripling compute from 300 to 900 adds only 0.09.
::endmath::

$A$ is the **ceiling**; $B$ and $C_{\text{mid}}$ say how quickly you reach it. Fit the early part and extrapolate the rest, so two recipes can be compared without finishing either. Findings worth remembering: the type of loss and a larger batch can move the **ceiling**, while loss aggregation, advantage normalization and data curriculum mostly change the **speed**. When the two conflict, prefer the higher ceiling.

::code 5::

::play rlscale::

Extrapolation works once the **bend** is visible; before the midpoint, the estimated ceiling is very shaky. A major difference from pretraining: this curve belongs to **one recipe** on **one evaluation**, and does not transfer to another model.

::end::

## Reasoning without training

Spend more computation at run time (**test-time compute**):

- **Chain-of-thought** (2022), zero-shot "let's think step by step".
- **Self-consistency**: sample several solutions and vote.
- **Best-of-N with a verifier**; a **PRM** scores each step, an ORM only the outcome.
- **Tree of Thoughts, MCTS**: search over a tree.
- **Self-refine, Reflexion**: self-correction; only reliable with external feedback.

::code 6::

Voting only helps when the right answer is already **more common** than the wrong one. (The table assumes two possible answers and independent samples.)

**Mix all domains, or one after another?** Math, code and tool use differ in length and grading time, so mixing them in one RL run makes fast domains wait for slow ones. **Nemotron-Cascade** (a NeurIPS 2026 best paper) trains **one domain at a time**: RLHF first, then the verifiable domains. The surprise is that earlier domains are rarely forgotten. The 14B version beats the very model that taught it during SFT (DeepSeek-R1-0528) on LiveCodeBench.

## A health check for RL runs

| Watch | Healthy | Alarm |
|---|---|---|
| Training reward | rises steadily | jagged; or rising while the validation set stands still (cheating, overfitting) |
| Response length | grows slowly while reasoning is learned | shoots up to the token limit; many truncated answers |
| Entropy | stays in a range | falls to 0 (no exploration) or shoots up (gibberish) |
| Groups with mixed results | many per step | only 1–3 groups: very noisy gradient, accumulate more |
| Probability mismatch between sampler and learner | small and stable | the **maximum** grows; see TIS in [[rl-agent]] |

The two most common mistakes are not in the algorithm: a **batch that is too small**, and data with questions that can be **guessed** (multiple choice).

## Things to watch

- **Reward hacking**: editing test files, hard-coding answers.
- **Unfaithful chains of thought**: the written reasoning is not necessarily the real reason.
- **Overthinking** easy questions, wasting tokens. Remedies: thinking budgets, brevity rewards, hybrid modes.
- **What does RL add?** Some studies argue that RLVR mostly amplifies solutions the base model could already sample; the question is still open.

```quiz
Q: What replaces the value network in GRPO?
A: The mean (and standard deviation) of the rewards of a group of answers to the same question.
Q: What gradient does an all-correct group give, and what does DAPO do?
A: The advantage is 0, so nothing is learned; DAPO discards such groups and keeps sampling until the batch is full.
Q: What does GSPO change and why does it help MoE?
A: It uses a sequence-level probability ratio. With MoE, routing changes between the two policies make per-token ratios very noisy; the sequence level is more stable.
Q: When does majority voting make results worse?
A: When a single sample's chance of being right is below that of the most common wrong answer: more samples only confirm the mistake.
Q: How does a PRM differ from an ORM?
A: A PRM scores each reasoning step, an ORM only the final outcome.
```
