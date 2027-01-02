---
title: Alignment: SFT, RLHF, DPO and their variants
---
A base model only continues text. Ask "What is the capital of France?" and it may continue with a list of more questions. Alignment turns it into an assistant.

## Step 1: SFT

Train on (instruction, response) pairs in a **chat template**, computing the loss only on the response.

- **Little but good data**: LIMA showed that 1,000 carefully chosen examples go a long way.
- Sources: human-written, distilled (Alpaca), self-generated (Self-Instruct), evolved in difficulty (Evol-Instruct), Magpie.
- **NEFTune**: add noise to embeddings during SFT.

Two milestones to remember. **FLAN** (2021): rewrite more than 60 NLP tasks as instructions and fine-tune, and the model improves even on tasks it has **never seen**. **InstructGPT** (2022): SFT, a reward model, then PPO, exactly the three steps in this lesson. Raters preferred the aligned 1.3B model to the 175B GPT-3: alignment can be worth more than scale.

## Step 2: learning from preferences

Writing the perfect answer is hard; saying "A is better than B" is easy. A **reward model** learns from comparisons using Bradley–Terry:

$$P(y_w\succ y_l)=\sigma(r(y_w)-r(y_l)),\qquad \mathcal L_{RM}=-\log\sigma(r(y_w)-r(y_l))$$

::math::
**Meaning.** $r(y)$ is the score the model gives an answer. $y_w$ is the one people chose and $y_l$ the one they rejected. The larger the gap, the closer to 1 the chance that $y_w$ wins.

**Why.** Only the **difference** matters: adding 10 to every score changes nothing. $\sigma$ turns the difference into a probability, and a difference of 0 gives exactly 50%. The loss is $-\log$ of the probability of what people chose, like every loss in this course.

**Example.** Scores in the right order, $r_w=2,r_l=1$: loss 0.31. In the wrong order, $r_w=1,r_l=2$: $\sigma(-1)=0.27$, loss 1.31. The wrong order costs over four times as much.
::endmath::

**By hand:** $r_w=2,r_l=1$: $P=\sigma(1)=0.73$, loss $0.31$.

## RLHF with PPO

$$\max_\pi\ \mathbb E_{y\sim\pi}[r(y)]-\beta D_{KL}(\pi\|\pi_{ref})$$

::math::
**Meaning.** Find the model $\pi$ with the highest average reward, **minus a fine** for straying from the original $\pi_{ref}$. $\mathbb E_{y\sim\pi}$ is the average over answers the model writes itself. $\beta$ is the price per unit of distance.

**Why.** The scorer can be trusted only on the kind of answers it has seen. Far away, a high score may just mean the scorer was fooled. The fine keeps the model where scores still mean something.

**Example.** $\beta=0.1$. Version A: reward 5, KL 10, net $5-1=4$. Version B: reward 5.5, KL 30, net $5.5-3=2.5$. We choose A. Without the fine ($\beta=0$) B wins, and B is usually the one that learned a trick.
::endmath::

The KL term keeps the model near its SFT version. Without it the model finds tricks that fool the reward (**reward hacking**): verbosity, flattery, flashy formatting. PPO needs four networks: policy, reference, reward, value. Effective, but heavy and hard to tune.

::play bon::

## DPO: remove the RL loop

Rafailov 2023: the problem above has the closed-form solution $\pi^*\propto\pi_{ref}\,e^{r/\beta}$.

::math::
**Meaning.** The best model $\pi^*$ is the original one with each answer **multiplied** by $e^{r/\beta}$ and then rescaled to sum to 1. High-scoring answers gain most, but an answer the original never writes stays at 0.

**Why.** It is a balance: raising good answers earns reward, while moving away from the original costs KL. A large $\beta$ is a heavy penalty, the factor is near 1 and the model hardly changes.

**Example.** Two answers, originally 50/50, with scores 1 and 0. $\beta=1$: weights $2.72$ and $1$, or 73% and 27%. $\beta=0.5$: $e^2=7.39$, or 88% and 12%.
::endmath::

Invert it: $r=\beta\log\frac{\pi}{\pi_{ref}}+\text{constant}$. Substitute into Bradley–Terry, the constant cancels, and a classification loss remains:

$$\mathcal L_{DPO}=-\log\sigma\left(\beta\Big[\log\tfrac{\pi(y_w)}{\pi_{ref}(y_w)}-\log\tfrac{\pi(y_l)}{\pi_{ref}(y_l)}\Big]\right)$$

::math::
**Meaning.** Inside the square brackets: how far the model has **raised** the winning answer relative to the original, minus how far it raised the losing one. The loss is small when the winner rose more.

**Why.** This is the Bradley–Terry formula above with the reward $r$ replaced by $\beta\log\frac{\pi}{\pi_{ref}}$. The model thus acts as its own scorer, and no second network is needed.

**Example.** The winner goes from probability 0.10 to 0.20: $\ln2=+0.693$. The loser from 0.10 to 0.05: $-0.693$. The bracket is 1.386. With $\beta=1$: $\sigma(1.386)=0.8$, loss 0.22, against 0.693 before any learning.
::endmath::

No reward model, no sampling.

**By hand:** relative to the reference, the winner's log-prob is up 1.0, the loser's down 1.0, $\beta=0.1$: the inside is $0.2$ and the loss $-\log\sigma(0.2)=0.598$. It starts at $\ln2=0.693$.

::code 1::

DPO learns from comparisons alone and arrives at the very solution RLHF aims for.

## The *PO zoo

| Name | How it differs from DPO |
|---|---|
| **IPO** | squared loss, avoids overconfidence |
| **KTO** | no pairs needed; only a "good" or "bad" label per answer |
| **ORPO** | merges SFT and preference into one step, no reference |
| **SimPO** | drops the reference, normalizes by length, adds a margin |
| cDPO, rDPO | tolerate noisy labels |
| R-DPO | subtracts length bias |
| Step-DPO | compares individual reasoning steps |
| Online/Iterative DPO, RSO | fresh samples from the current model |
| SPIN, Self-rewarding | the model creates and grades its own pairs |
| RRHF, SLiC, CPO | use rankings or margins |

**Which when:** DPO is cheap and stable, good for style and helpfulness. Online PPO/GRPO is stronger when the reward is good, especially when verifiable ([[rl-suy-luan]]).

## Feedback from AI

**Constitutional AI / RLAIF**: the model critiques itself against a set of principles; AI replaces human raters. **Rubrics**: an LLM grades against written criteria, extending RL to tasks with no single answer. **RLOO, ReMax, REINFORCE++**: drop the value network. **Best-of-N**: draw N samples and keep the best; a simple and very strong baseline.

> **Goodhart's law:** when a proxy reward becomes the target, it stops being a good measure. The RM score keeps rising while true quality rises and then **falls** (Gao 2022). Hence the need for independent evaluation ([[llm-judge]]).

```quiz
Q: What is the KL penalty for in RLHF?
A: It keeps the policy near the reference model, limiting reward hacking and preserving language ability.
Q: How does DPO get rid of the reward model?
A: It uses the closed-form RLHF solution to write the reward as a log-probability ratio of policy to reference, then substitutes into Bradley–Terry.
Q: What is the DPO loss at the very first step, and why?
A: $\ln2\approx0.693$: the policy equals the reference, so the margin is 0 and $\sigma(0)=0.5$.
Q: When would you choose KTO over DPO?
A: When you only have good/bad labels per answer and no paired comparisons.
```
