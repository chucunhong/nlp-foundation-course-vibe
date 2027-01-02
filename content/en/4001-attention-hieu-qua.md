---
title: Shrinking the KV cache: MQA, GQA, MLA, sliding windows, KV sharing
---
While generating, a model stores K and V for every past token (the **KV cache**, detailed in [[kv-cache]]). At long context it is this memory, not the weights, that fills the GPU. Most attention innovations from 2019 to 2026 aim to shrink it.

$$\text{KV cache}=2\cdot L\cdot n\cdot h_{kv}\cdot d_{head}\cdot\text{bytes}$$

::math::
**Meaning.** A product of sizes: 2 (K and V) × layers $L$ × tokens $n$ × KV heads $h_{kv}$ × size of each head × bytes per number.

**Why.** Every old token, in every layer, must keep its K and V because new tokens will look back at them. Since it is a product, shrinking any factor by some amount shrinks memory by exactly that amount: this is the map of every saving in this lesson.

**Example.** $L=32$, $h_{kv}=8$, $d_{head}=128$, 2 bytes: $2\cdot32\cdot8\cdot128\cdot2=131{,}072$ bytes per token. A conversation of 8,000 tokens needs about 1 GB for **one** user.
::endmath::

**By hand:** LLaMA-2 70B with 64 KV heads would need: $L=80$, $d_{head}=128$, 2 bytes: $2\cdot80\cdot64\cdot128\cdot2=2.6$ MB **per token**. A 100k-token context takes 262 GB. The real model uses 8 KV heads, so 1/8 of that.

::play kvmem::

## Direction 1: fewer KV heads

- **MHA**: each query head has its own K and V.
- **MQA** (Shazeer 2019): all query heads share **one** K, V pair. Very compact, can cost quality.
- **GQA** (2023): group the queries, one pair per group. The most common choice: LLaMA 3, Qwen3, Gemma.

::code 1::

## Direction 2: compress K, V into a latent space (MLA)

**MLA** (DeepSeek-V2, 2024): store neither K nor V but a compressed vector $c_t=h_tW^{DKV}\in\mathbb R^{d_c}$ with $d_c\ll h\,d_{head}$. Expand when needed: $k=c\,W^{UK}$, $v=c\,W^{UV}$. In DeepSeek-V3: 128 heads × 128 dims × 2 = 32,768 numbers become 512 + 64 = 576.

**The RoPE complication:** the position-dependent rotation sits between the query and $W^{UK}$, so the two matrices cannot be merged in advance. MLA gives RoPE its own small key (**decoupled RoPE**, 64 dims) and leaves the rest position-free.

::code 2::

This is a neat trick: absorb $W^{UK}$ into the query side and **the keys never need to be expanded**.

## Direction 3: remember only what is near (sliding window)

**SWA**: each token sees only the last $w$ tokens; the cache stops growing at $w$. Distant information can still travel through layers ($L$ layers reach $L\cdot w$). In practice local layers alternate with global ones: Gemma 3 uses 5:1, many 2026 models use 3:1.

## Direction 4: share KV across layers

**Cross-layer attention** (2024): a few adjacent layers share K, V. In Gemma 4 E2B/E4B later layers reuse the KV of an earlier layer of the same type.

The **causal encoder–decoder** (DeepSeek-V4.1-Flash, 2026) takes this to the limit: a 20-layer causal encoder followed by a 20-layer decoder. The decoder's global KV is projected **once** from the final encoder output and shared by every decoder layer; only 4 layers in the whole network produce global KV. With FP4-quantized KV, [the maker's report](https://arxiv.org/abs/2609.19969) states 890 bytes per token, about 1/4 of V4-Flash. A second benefit: reading the prompt only runs the encoder, activating 8B parameters per token instead of 16B while generating.

## Other refinements around attention

| Name | Main idea |
|---|---|
| **Gated attention** (Qwen3-Next) | multiply the output by a sigmoid gate; less piling of attention on the first token |
| Attention sink | add a "look at nobody" slot to softmax so weights can sum to less than 1 |
| Differential Transformer | subtract two attention maps to cancel noise |
| QK-Norm | normalize $q,k$ |
| TPA | represent Q, K, V as tensor products |
| Exclusive self-attention (XSA) | remove from the output the component aligned with the token itself |

> **What is an attention sink?** Softmax forces weights to sum to 1. When nothing is worth looking at, a head dumps its attention on the first token like a rubbish bin. StreamingLLM found that evicting those first tokens from the cache breaks the model. A companion phenomenon is **massive activations**: a few channels of a few tokens take extremely large values. [Sun 2026](https://arxiv.org/abs/2603.05498) shows that the two occur together mainly because of pre-norm placement, not out of necessity.

```quiz
Q: What is GQA with $h_{kv}=h$ and with $h_{kv}=1$?
A: $h_{kv}=h$ is ordinary MHA; $h_{kv}=1$ is MQA.
Q: What does MLA keep in the cache?
A: The latent vector $c_t$ and a small RoPE-carrying key, instead of full K and V.
Q: Why does MLA need decoupled RoPE?
A: The position-dependent rotation sits between the query and $W^{UK}$, so they cannot be merged; separating the positional part lets the bulk still be merged.
Q: Does a 4096 sliding window with 32 layers make the model blind to a token 10,000 positions away?
A: Not entirely: information passes through layers, with a theoretical reach of $32\cdot4096$. But it weakens, so a few global layers are mixed in.
```
