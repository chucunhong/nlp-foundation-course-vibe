---
title: Sparse attention: from Longformer to DSA, CSA and HCA
---
At 1 million tokens, full attention means $10^{12}$ pairs per layer. Yet each token usually needs only a few dozen others. The question is: **how do you know which ones without comparing against all of them?**

## Three generations

**1. Fixed patterns (2019–2020).** Decide in advance who sees whom.

| Name | Pattern |
|---|---|
| Sparse Transformer | strides and local blocks |
| Longformer | window + a few global tokens |
| BigBird | window + global + random |
| Reformer | LSH hashing: compare only within a bucket |
| Routing Transformer | k-means clustering |

**2. Learned blocks (2025).** **NSA** (DeepSeek) and **MoBA** (Moonshot): split the past into blocks and let each query pick a few. Sparse from training onwards, hardware-friendly.

**3. A separate indexer (late 2025 → 2026).** **DSA** (DeepSeek-V3.2): a cheap "tiny attention" scores every past token, then the main attention runs only on the top-k. This is the template for nearly every large model of 2026.

::play sparse::

## DSA: two steps

$$I_{t,s}=\sum_{h}w_{t,h}\,\text{ReLU}(q^I_{t,h}\cdot k^I_s),\qquad \mathcal S_t=\text{top-}k(I_{t,:}),\qquad \text{attend only over }\mathcal S_t$$

::math::
**Meaning.** $I_{t,s}$ scores how much old token $s$ deserves a look from the current token $t$. $\mathcal S_t$ lists the $k$ highest-scoring tokens. Real attention runs only on that list.

**Why.** Scoring uses very small vectors, so it is cheap even though it scans everything. The expensive part touches only $k$ tokens. ReLU drops negative scores, so one head's "dislike" cannot erase what another head needs.

**Example.** Scores for 4 old tokens are $(0.2,\ 3.1,\ 0,\ 1.7)$ with $k=2$: only tokens 2 and 4 are read. With 100,000 tokens and $k=2{,}000$, the expensive part touches just 2%.
::endmath::

The indexer has very few dimensions and runs in low precision. It still scans $O(n)$ per query, but with a far smaller constant; the expensive part is $O(k)$.

**Training the indexer:** top-k is not differentiable, so at first the indexer imitates the full attention distribution through a KL loss (warm-up), and sparsity is switched on afterwards.

::code 1::

## CSA and HCA (DeepSeek-V4, April 2026)

DSA cuts **computation** but still stores KV for every token. V4 also cuts **memory** by compressing first and selecting afterwards.

**CSA (Compressed Sparse Attention):** merge every $m=4$ tokens into one KV entry with a learned per-channel weighted sum:

$$S=\text{softmax}_{\text{over tokens}}(Z+B),\qquad C^{\text{comp}}_i=\sum_{j\in\text{block }i}S_j\odot C_j$$

::math::
**Meaning.** Merge a block of tokens into one entry: a **weighted average**. $Z$ is an importance score the model gives, $B$ a preference by position in the block, softmax turns them into shares $S$, and $\odot$ multiplies dimension by dimension.

**Why.** A plain average treats "and" like a proper name. Learned weights keep what is worth keeping. Each dimension is handled separately because each may need to remember a different token.

**Example.** One dimension of 4 tokens holds $(10,0,2,0)$ with weights $(0.7,0.1,0.1,0.1)$: the merged entry is 7.2. A plain average gives only 3, so the main information has faded.
::endmath::

then apply DSA to the compressed entries. (The full version overlaps: each entry also looks at the previous block, $2m$ tokens in all.)

**HCA (Heavily Compressed Attention):** compress much harder ($m'=128$) with no selection: view the **entire** past at low resolution.

The two alternate: one layer inspects a few places closely, the next skims everything. Both add a sliding window for recent tokens, because an unfinished block cannot be compressed yet. At 1 million tokens, the [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348) puts the KV cache at about 2% of 8-head GQA in bf16, and at 10% (Pro) of V3.2.

Two nice details: each compressed entry serves as both **key** and **value** (MQA with shared KV), and since the values carry RoPE, the output must be **rotated back**.

::code 2::

## Variants of 2026

| Name | What changes |
|---|---|
| **QSA** (Qwen) | selects 4-token blocks, but attention still reads each original token inside them |
| MSA, MSA2 (MiniMax) | MiniMax's sparse variants; the second uses shared KV and a pooled index |
| LSA (LongCat), IndexPool (Hunyuan) | variants of DSA |
| **IndexShare / IndexCache** | neighbouring layers share one top-k list, saving indexer work |
| Lightning Attention (MiniMax-01, Ling) | actually linear attention, see [[tuyen-tinh]] |

::more The cost does not vanish, it moves::

Sparse attention runs softmax over only $k$ keys, but the *indexer* still scores **all $N$ keys**. [NVIDIA's measurements](https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/) (November 2026) show the two phases limited by different things:

| | Prefill | Decode |
|---|---|---|
| Limited by | arithmetic | **reading memory** (the whole key cache every step) |
| More **query** heads (reduced to one score) | slower, nearly in proportion | almost free: 16× more costs only 2% |
| More **key** heads | 1.3–1.6× slower (from 1 to 8) | 7.6× slower: each head is another read |
| Verifying several draft tokens at once | | almost free until one compute tile is full |

The principle holds beyond attention: when memory is the bottleneck, **do more arithmetic per byte you have already read** ([[phan-cung]]). A real reduction means scoring fewer keys: compression, a hierarchical index, or sharing an index between layers.

::end::

## Sparsity after training

Leave the model alone and drop cache entries at run time: **H2O** (keep heavily attended tokens), **StreamingLLM** (first tokens + window), **SnapKV**, **PyramidKV**, **Quest**. Easy to apply, but may discard something needed later.

**Is there a theoretical limit?** A result from late 2026 ([2611.39147](https://arxiv.org/abs/2611.39147)) proves that there is a function which a 2-layer Transformer with full attention computes with 100% accuracy, while sparse top-k attention with a fixed number of layers and small states does little better than guessing. The function was built for the proof; the paper's title suggests this explains the gap between open and closed models, but **that step is not proven**.

```quiz
Q: DSA still scores every past token. Where is the saving?
A: The indexer has few dimensions, few heads and low precision, so it is very cheap; full attention runs on only k tokens.
Q: How does CSA improve on DSA?
A: It compresses every 4 tokens into one entry before selecting, so KV memory shrinks too, not only computation.
Q: Why does V4 alternate CSA and HCA?
A: CSA reads selected places closely; HCA gives a low-resolution overview of the whole past. They complement each other.
Q: Why do CSA and HCA need an extra sliding window?
A: Tokens in the current block are not compressed yet and cannot be reached through compressed entries; the window exposes them, and nearby tokens usually matter most.
```
