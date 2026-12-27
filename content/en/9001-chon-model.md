---
title: Choosing a model: quality, cost, API or self-hosting
---
Choosing a model means finding **good enough at the lowest price**, not finding the top of a leaderboard. The sequence below avoids most of the expensive mistakes.

## The sequence

1. **Write 50–200 real examples** of the job, with a way to grade them. Without this, every comparison is a feeling.
2. Run the **strongest model** first. Does it fail too? The problem is the task, the data or the grading.
3. Step down: a smaller model, a lower reasoning effort, until the score drops below your threshold.
4. Count money per **finished task**, not per million tokens.
5. Consider self-hosting only for a clear reason (below).

## Filter quickly by constraints

| Question | Rules out |
|---|---|
| May the data leave your systems? | external APIs |
| Need Vietnamese, images, audio? | models without support; measure it, do not trust marketing |
| Longest input? | short contexts; quality drops before the limit is reached |
| How long can users wait? | long-reasoning models |
| Does the licence allow commercial use? | some open weights |
| Must a version stay frozen for years? | APIs have retirement schedules |

## API cost

$$\text{cost}=n_{\text{fresh}}\,p_{\text{in}}+n_{\text{cached}}\,p_{\text{cache read}}+n_{\text{out}}\,p_{\text{out}}$$

$n_{out}$ **includes the thinking** even when you do not see it. The example prices come from the [Claude price list](https://platform.claude.com/docs/en/about-claude/pricing) in December 2026; prices change often, so plug in your own.

::code 1::

The last lines are the main point: when failures cost human time, the "expensive" model is often the **cheapest**. The success rates here are assumptions; replace them with what you measured in step 1.

::play cost::

## Ways to cut the bill, in order

1. **Cache the prefix**: put fixed content (instructions, tools, documents) first and changing content last. One timestamp at the top of the prompt destroys the cache.
2. **Less output**: ask for brevity, lower the reasoning effort.
3. **Batch** non-urgent work: usually half price.
4. **Less input**: rerank, then send only a few passages ([[rag]]).
5. **A smaller model / cascade** ([[ghep-model]]), **distillation** ([[chung-cat]]). Last, because quality can suffer.

## Is self-hosting cheaper?

**Good** reasons: data cannot leave, deep fine-tuning, large and **steady** traffic, on-site latency. A weak reason: "it's free". A GPU bills you while idle.

::code 2::

The decision hinges on **utilization**, not on the GPU price. Remember to add operations work, redundancy and peak-hour traffic.

## Will it fit?

$$\text{VRAM}\approx\underbrace{N\cdot\tfrac{\text{bits}}{8}}_{\text{weights}}+\underbrace{\text{requests}\times\text{length}\times 2L\,n_{kv}\,d_{head}\cdot 2}_{\text{16-bit KV cache}}+\text{10\% reserve}$$

::play fit::

> **Pitfall:** a high public benchmark score guarantees nothing for your job: questions may have leaked into training data and prompts may have been tuned ([[benchmark]]). Your own 100 questions are more trustworthy.

```quiz
Q: Why try the strongest model first?
A: To learn whether the task is solvable; if it fails too, the fault lies in the task, the data or the grading.
Q: How can an expensive model be cheaper?
A: Per finished task: each failure costs human time, which far exceeds the token price.
Q: What decides whether self-hosting is cheaper?
A: GPU utilization; an idle GPU still costs money.
Q: What harm does a timestamp at the top of the prompt do?
A: The prefix changes every time, so no request can reuse the cache.
```
