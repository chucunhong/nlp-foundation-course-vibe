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

**By hand:** $r_w=2,r_l=1$: $P=\sigma(1)=0.73$, loss $0.31$.

## RLHF with PPO

$$\max_\pi\ \mathbb E_{y\sim\pi}[r(y)]-\beta D_{KL}(\pi\|\pi_{ref})$$

The KL term keeps the model near its SFT version. Without it the model finds tricks that fool the reward (**reward hacking**): verbosity, flattery, flashy formatting. PPO needs four networks: policy, reference, reward, value. Effective, but heavy and hard to tune.

::play bon::

## DPO: remove the RL loop

Rafailov 2023: the problem above has the closed-form solution $\pi^*\propto\pi_{ref}\,e^{r/\beta}$. Invert it: $r=\beta\log\frac{\pi}{\pi_{ref}}+\text{constant}$. Substitute into Bradley–Terry, the constant cancels, and a classification loss remains:

$$\mathcal L_{DPO}=-\log\sigma\left(\beta\Big[\log\tfrac{\pi(y_w)}{\pi_{ref}(y_w)}-\log\tfrac{\pi(y_l)}{\pi_{ref}(y_l)}\Big]\right)$$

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
