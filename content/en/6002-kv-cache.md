---
title: KV cache, prefill, decode and serving schedules
---
Why does the first word appear slowly and the rest flow evenly? Because an LLM runs in two very different phases.

## Two phases

| | Prefill (reading) | Decode (writing) |
|---|---|---|
| Processes | the whole prompt in parallel | one token at a time |
| Limited by | **compute** (FLOPS) | **memory bandwidth** |
| Measured by | **TTFT**: time to first token | **TPOT/ITL**: time per token |

**By hand:** producing one token means reading all (active) weights from memory. An 8B model at 4 bits is 4 GB; a GPU with 1,000 GB/s of bandwidth gives at most about 250 tokens/s for **one** user, however fast the GPU computes. Serving many users at once shares a single read of the weights, which is why **batching** matters.

::play kvcache::

## The KV cache

Old tokens never change their K and V (thanks to the causal mask), so store them. Without a cache, generating $n$ tokens processes $O(n^2)$ tokens; with it, $O(n)$.

::code 1::

## Memory management and batching

- **Continuous batching** (Orca, 2022): when a request finishes, a new one takes its slot at once.
- **PagedAttention** (vLLM, 2023): allocate the cache in pages like virtual memory; almost no fragmentation.
- **Prefix caching** (SGLang's RadixAttention): requests with the same system prompt share cache. Many times cheaper and faster. Put the fixed part at the **start** of the prompt.
- **Chunked prefill**: split long prompts and interleave with decoding so others do not stall.
- **Prefill/decode disaggregation** (DistServe, Mooncake, Dynamo): two separate pools, with KV sent over the network.
- **KV offloading** to RAM/SSD (LMCache).

::code 2::

## When an agent edits its history

A prefix cache assumes the prompt only **grows**. Agents often edit: they drop old tool results, summarize, retry a failed step. One edit forces a new prefill of everything after it. Can we cut out the middle and **slide** the rest up? With RoPE the key at position $p$ is $R(p)\,k$, so moving back $m$ places is just another rotation: $R(-m)R(p)k=R(p-m)k$.

::code 3::

The rotation repairs **positions** exactly, but from layer 2 onwards the states of the tail have already **mixed in** the deleted content. Hence two modes: *splice in place* (fast, still faintly remembers the old text) and *re-prefill from the edit* (slow, truly forgets). **Leyline** (2026) lets the agent program choose the mode; **Callo** (2026) uses the invalidated cache to write a **draft** while waiting for the prefill, then verifies it with the correct cache ([[speculative]]). The cheapest approach is still to design agents that **only append**, and to group edits into one compaction.

## Compressing the KV cache

Four directions: architecture ([[attention-hieu-qua]]), dropping tokens ([[sparse-attention]]), quantization (KIVI, **TurboQuant**, see [[luong-tu]]), sharing.

> **Measurement pitfall:** "tokens per second" is ambiguous. Ask: per user or total? prompt included? what input/output lengths? Use **goodput**: requests per second that meet the TTFT and TPOT targets.

```quiz
Q: Why is decoding limited by memory bandwidth?
A: Each token must read all active weights but does little computation with them.
Q: What makes the KV cache exact?
A: The causal mask: old tokens' representations do not depend on new ones, so their K and V never change.
Q: How does continuous batching beat static batching?
A: A slot is refilled as soon as a request ends, instead of waiting for the longest one in the batch.
Q: Why put a fixed system prompt first?
A: A prefix cache only reuses an identical beginning; an early change invalidates everything after it.
```
