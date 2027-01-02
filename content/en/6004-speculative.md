---
title: Speculative decoding: from draft models to EAGLE, MTP and DFlash
---
Decoding is limited by reading weights, while compute sits idle. So **guess several tokens with a small model**, then let the large model **check them all in one pass**. The output distribution is **identical** to the large model's.

## The acceptance rule

The drafter samples $x\sim q$. The large model gives $p$. Accept with probability $\min(1,p(x)/q(x))$. If rejected, resample from the residual $\propto\max(p-q,0)$ and discard the later drafts.

**Why is it right?** The probability of emitting $x$ is $\min(p,q)$ (accepted) plus $\max(p-q,0)$ (after rejection) $=p(x)$.

**By hand:** $p=(0.6,0.4)$, $q=(0.9,0.1)$. Acceptance rate $=\sum\min(p,q)=0.6+0.1=0.7$. On rejection the residual is $(0,0.3)$, so token 2 is always taken. Total: token 1 gets 0.6, token 2 gets $0.1+0.3=0.4$. It matches $p$.

::play spec::

::code 1::

## How much faster?

With per-token acceptance $a$ and $k$ drafted tokens, each large-model pass yields

$$\frac{1-a^{k+1}}{1-a}$$

::math::
**Meaning.** The average number of tokens gained each time the large model runs. $a$ is the chance that a draft token is accepted, $k$ the number of draft tokens.

**Why.** Draft token $j$ is kept only if it and all before it are accepted: probability $a^j$. Add 1 token the large model always supplies itself. The sum $1+a+a^2+\dots+a^k$ is a geometric series, which shortens to the fraction above.

**Example.** $a=0.5$, $k=3$: $1+0.5+0.25+0.125=1.875$. By the formula: $(1-0.0625)/0.5=1.875$, the same. A 4th draft token would add only 0.06.
::endmath::

tokens. For $a=0.8,k=4$: 3.36. Subtract the cost of drafting.

::code 2::

Longer drafts are not always better: everything after the first mistake is wasted.

## Kinds of drafter

| Name | What drafts |
|---|---|
| Small model (2022–23) | a smaller model of the same family |
| **Prompt lookup**, REST | copy n-grams from the prompt or a datastore; excellent for code edits and summaries |
| Lookahead | generate its own n-grams by Jacobi iteration |
| **Medusa** | several heads predicting $t+1,t+2,..$ attached to the model |
| **EAGLE 1–3** | a small autoregressive head over the large model's **features**, tree-shaped; version 3 stops predicting features and predicts tokens directly from features of several layers |
| **MTP** | a multi-token module trained during pretraining (DeepSeek-V3, Qwen3-Next, GLM) |
| LayerSkip, self-drafting | use the model's own early layers |
| **DFlash** (2026) | block diffusion: a whole block in one pass; **DFlare** lets each draft layer mix features from several layers of the large model ([[diffusion-lm]]) |
| Trees: SpecInfer, Sequoia | verify several branches at once with a tree mask |

::more Drafting without a model: suffix lookup::

Agents editing code, emitting JSON, writing templated reports: most of the output **has appeared before**, in the prompt or in an earlier answer. **Suffix decoding** ([2411.04975](https://arxiv.org/abs/2411.04975)) finds the longest tail of the current text that occurred earlier and drafts whatever followed it. It differs from prompt lookup in three ways: the store also holds **past answers**, the match length **varies**, and several matches **vote**. The longer the match, the longer the draft it dares to make.

::code 3::

vLLM 0.34 (November 2026) runs all of this [on the GPU](https://vllm.ai/blog/2026-11-30-suffix-decoding-mrv2) and **learns** how many draft tokens are worth verifying from recent acceptance rates: many when traffic is light, trimming the unpromising tail when it is heavy.

**In RL, suffix lookup fits even better.** When answers are generated for training, the same problems are solved again and again, so earlier answers make excellent drafts. A small draft model, in contrast, goes **stale**, because the main model changes after every step. **DAS** ([Together AI, 2026](https://www.together.ai/blog/distribution-aware-speculative-decoding)) builds a suffix tree from recent answers, and gives more draft tokens to answers **expected to be long**, since the whole batch waits for the slowest one. The authors report up to 50% less generation time with unchanged outputs.

::end::

## When does it pay off?

Most with **small batches** and predictable text (code, formatting). With large batches the GPU is already busy computing, so gains shrink or turn negative. High temperature lowers acceptance.

```quiz
Q: Does speculative decoding reduce quality?
A: Not with the standard acceptance rule: the output distribution equals the large model's. Some relaxed variants ("typical acceptance") do change it.
Q: What is the average acceptance rate of a token?
A: $\sum_x\min(p(x),q(x))$, i.e. 1 minus the total variation distance between $p$ and $q$.
Q: Why do gains shrink with large batches?
A: Large batches already use all the compute, so rejected drafts become real waste.
Q: What two roles does MTP play?
A: A denser training signal during pretraining, and a ready-made drafter at inference.
```
