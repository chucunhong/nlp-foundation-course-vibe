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

::math::
**Meaning.** Three kinds of tokens at three prices: new input, input read back from the cache, and output. $n$ is the count and $p$ the price per token.

**Why.** Cache reads are cheap because the machine reuses finished work. Output is the most expensive because tokens are produced one at a time, while input is processed in bulk.

**Example.** Assumed prices per million tokens: input $4$ dollars, cache reads $0.2$, output $20$. A request with 1,000 new, 10,000 cached and 500 output tokens costs $0.004+0.002+0.010=0.016$ dollars. Output has the fewest tokens and costs the most.
::endmath::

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

::math::
**Meaning.** Memory = room for the **weights** (fixed) + room for the **KV cache** (grows with users and length) + a little reserve. $N$ is the number of parameters.

**Why.** Dividing by 8 converts bits to bytes. The two 2s in the cache part: one for K and V, one for 2 bytes per number. Weights are loaded once, but every conversation needs its own cache.

**Example.** A model with 8 billion parameters at 4 bits: 4 GB. Cache with $L=32$, $n_{kv}=8$, $d_{head}=128$: 131,072 bytes per token; 4 requests × 8,000 tokens take 4.2 GB. Plus 10%: about 9 GB. It fits a 12 GB card, but 8 requests at once would not.
::endmath::

::play fit::

> **Pitfall:** a high public benchmark score guarantees nothing for your job: questions may have leaked into training data and prompts may have been tuned ([[benchmark]]). Your own 100 questions are more trustworthy.

::more Sensitive data: confidential inference::

Ordinary encryption protects data **in transit** and **at rest**. When the model reads a question the data must still be decrypted, and whoever controls that machine could read it. **Confidential inference** narrows this gap:

1. Decryption happens only inside a small isolated area with protected memory.
2. That area presents **proof** (attestation): a hash showing exactly which software is running.
3. A key server checks the proof and releases the decryption key only if it matches.

The same method protects model weights. It does not stop everything: you still have to trust the hardware and the reviewed code, and an answer can still leak information. [Anthropic's post](https://www.anthropic.com/research/confidential-inference-trusted-vms) describes one design and says clearly that it is early research. When choosing a provider, ask where data is decrypted, who can see it, how long it is kept, and what proof there is.

::end::

::more Switching models: prompts do not move by themselves::

A prompt has been tuned, even unintentionally, to one particular model. Switch models, even to a **newer version of the same family**, and scores can drop. [One reported case](https://applied-llms.org/): moving between two gpt-3.5-turbo versions cost 10% on intent classification.

1. Pin the version in use, and note its retirement date.
2. Run the test set with the **unchanged** prompt on the new model, then read the cases that **newly broke**.
3. **Remove before you add**: many instructions were written to cure the old model's habits and may do harm in the new one.
4. Measure length, cost, refusal rate, format and tool calls again, not only correctness.
5. Shadow it, then shift traffic gradually ([[van-hanh]]).

To depend less on one provider, put a **model gateway** in the middle: a single address that handles keys, quotas, logging, retries and failover. It makes changing the address easier, but does **not** replace steps 2 and 3.

::end::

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
