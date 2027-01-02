---
title: Hardware for LLMs: the roofline model, memory, interconnect, energy
---
Why doesn't a GPU with twice the compute type twice as fast? Because most of the time the chip is **waiting for data**. One formula is enough to read any spec sheet.

## Roofline

$$\text{achieved rate}=\min(\text{peak compute},\ \text{bandwidth}\times I)\qquad I=\frac{\text{operations}}{\text{bytes read}}$$

::math::
**Meaning.** Real speed is limited by the slower side: the **cook** (compute) or the **person carrying ingredients** (bandwidth). $I$ is the number of operations done per byte delivered.

**Why.** We use $\min$ because the two work in a chain, and speed on one side cannot rescue the other. A small $I$ means each delivery is hardly used, so the cook waits.

**Example.** A chip peaks at 1,000 trillion operations/s with memory at 3 trillion bytes/s. Generating token by token has $I\approx2$: only $3\cdot2=6$ trillion operations/s, 0.6% of the chip. Using all of it needs $I\ge333$, hence batching many requests.
::endmath::

$I$ is the **arithmetic intensity**. Every chip has a balance point $I^*=\text{peak}/\text{bandwidth}$: below it you are memory-bound, above it compute-bound.

| Chip | bf16 (PFLOP/s, dense) | Memory | Bandwidth | $I^*$ |
|---|---|---|---|---|
| H100 SXM | 0.99 | 80 GB | 3.35 TB/s | ~295 |
| H200 | 0.99 | 141 GB | 4.8 TB/s | ~206 |
| B200 | 2.25 | 180 GB | 8 TB/s | ~281 |

Sources: [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/), [NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/), [InferenceX](https://inferencex.semianalysis.com/gpu-specs). Marketing tables often quote **sparse** numbers (doubled) at FP8/FP4: always ask "which precision, dense or sparse". The Rubin generation uses 288 GB of HBM4; its published bandwidth moved from 22 to 19.2 TB/s ([wccftech](https://wccftech.com/nvidia-official-statement-on-vera-rubin-spec-change/)), so check the official page before buying.

**Same arithmetic, so why does rewriting make it faster?** GELU on a large tensor is several small operations; if each reads and writes the whole tensor, $I$ is very low. **Kernel fusion** reads once, computes everything, writes once: $I$ rises and so does speed, with the operation count unchanged. `torch.compile` does this automatically; **Triton** lets you write block-wise kernels in Python; FlashAttention is the same idea: compute blocks that fit in fast memory instead of writing the full score matrix to HBM.

::more The bottleneck moves with each chip generation::

From H100 to B200, matrix units became 2.25 times faster, but the units for exponentials and the bandwidth of on-chip shared memory stayed the same. As a result, the slowest part of attention is no longer the multiplication but the **exponential inside softmax**. [FlashAttention-4](https://www.together.ai/blog/flashattention-4) (3/2026) therefore approximates $e^x$ by a polynomial on ordinary multiply–add units, and overlaps the work of the different units. The general lesson: with every chip generation, measure again what you are waiting for.

::end::

## Decode is memory-hungry, prefill is compute-hungry

Generating one token reads **all** the weights: 2 bytes per parameter (bf16) for 2 operations. So $I=1$ for a single request and $I=B$ for a batch of $B$. Prefill handles $T$ tokens at once, so $I\approx T\cdot B$.

**Worked example:** an 8B model in bf16 is 16 GB. An H100 reads 3.35 TB/s, so at most $3350/16\approx209$ tokens/second for one request, however fast the chip computes. 4-bit quantization: about 4 times faster, because it reads less, not because it computes less.

::code 1::

::play roofline::

This is an **upper bound**: it ignores the KV cache (read separately per request, so batching does not share it) and software overhead, and nobody reaches 100% of peak. Note that below the balance point, adding requests to the batch is nearly **free**. That is why continuous batching matters so much.

## The memory ladder

| Level | Typical bandwidth | Capacity |
|---|---|---|
| On-chip SRAM | tens to thousands of TB/s | MB to a few dozen GB |
| HBM | 3–20 TB/s | 80–288 GB |
| GPU-to-GPU link (NVLink) | 0.9–3 TB/s | the neighbouring GPU |
| Host RAM over PCIe 5 x16 | ~0.064 TB/s each way | terabytes |
| 400 Gb/s network | 0.05 TB/s | the whole cluster |
| NVMe SSD | ~0.01 TB/s | tens of TB |

From HBM down to SSD, speed falls by hundreds to thousands of times. The steepest drop for LLM work is from NVLink to PCIe: about 14–47 times; PCIe and a 400 Gb/s network are nearly equal. Every systems trick exists to avoid stepping down: tensor parallelism stays on NVLink, pipeline parallelism tolerates the network, only cold KV cache is pushed to RAM.

## Kinds of chips

- **GPUs** (NVIDIA, AMD): flexible, best software. **TPU, Trainium**: systolic arrays where data flows through a multiply-add grid.
- **SRAM-first** (Groq, Cerebras): extremely fast decode, but many chips or a whole wafer are needed to hold a model.
- **Separate chips for prefill and decode**: prefill needs compute, decode needs bandwidth ([[kv-cache]]).
- **Personal machines with unified memory** (Apple, Ryzen AI): large capacity, moderate bandwidth; a good fit for **MoE**, where each token reads only the selected experts.

::code 2::

## Energy

Moving data costs far more than computing. Classic 45 nm figures (Horowitz 2014): a 32-bit float multiply takes about 3.7 pJ, reading 32 bits from DRAM about 640 pJ, over **170 times** more. Newer chips reduce both, but the gap remains. An estimate for one answer: $\text{Wh}=\frac{\text{power}\times\text{time}}{\text{requests in the batch}}\times\text{PUE}$. So the two biggest factors are **batch size** and **output length**. To get **emissions**, multiply by the carbon intensity of the grid (gCO₂/kWh), which varies widely with where the machines stand; and remember that billions of answers added together can exceed the training run.

```quiz
Q: Why does decoding a single request not saturate a GPU?
A: Each token reads all the weights but does only about 1 operation per byte, far below the chip's balance point of a few hundred.
Q: An 8B bf16 model on 3.35 TB/s memory: what is the speed ceiling for one request?
A: 3350/16 ≈ 209 tokens/second.
Q: Why is batching nearly free while batches are small?
A: The weights are read once for the whole batch; time is set by bandwidth until the compute ceiling is reached.
Q: Why does MoE suit machines with large memory but moderate bandwidth?
A: Each token reads only the selected experts, so bytes per token are few even though the model is large.
```
