---
title: Diffusion language models
---
GPT writes one word at a time from left to right. A diffusion model writes **like filling in a crossword**: start with all blanks and fill many cells per step, anywhere.

## Diffusion for text

For images, noise is Gaussian. For discrete text, the most natural noise is **masking tokens**:

- **Forward (corrupt)**: draw $t\sim U(0,1)$, mask each token with probability $t$.
- **Reverse (restore)**: a Transformer **without a causal mask** predicts the masked tokens.

$$\mathcal L=-\mathbb E_{t,x_t}\left[\frac1t\sum_{i:\,x_{t,i}=\text{[MASK]}}\log p_\theta(x_{0,i}\mid x_t)\right]$$

::math::
**Meaning.** Mask a random part of the sentence, then charge the model $-\log$ of the probability it gives the **true word** at each masked slot. $t$ is the share masked, $x_0$ the original and $x_t$ the masked sentence.

**Why.** With little masking there are few slots to grade, so the total is naturally small. Dividing by $t$ rescales it "as if the whole sentence were graded", which makes masking levels comparable.

**Example.** A 10-word sentence with a penalty of 1 per slot. Mask 50%: 5 slots, $5/0.5=10$. Mask 20%: 2 slots, $2/0.2=10$. Equal skill gives equal loss.
::endmath::

This is BERT with a masking rate that ranges from 0 to 100%. The factor $1/t$ turns the loss into an upper bound on the negative log-likelihood, so it is a proper generative model.

::play diffusion::

## Generating

Start from all `[MASK]`. Each step: predict every blank, **keep the most confident ones**, re-mask the rest, repeat. Fewer steps than tokens means faster than autoregression.

The toy corpus says things like "tôi ăn cơm ngon" (I eat tasty rice) and "bạn uống trà nóng" (you drink hot tea):

::code 1::

**The lesson in the numbers:** filling everything in 1 step means the blanks do not know what the others chose, giving nonsense ("I drink hot rice"). More steps agree better. This is the central trade-off: **parallelism in exchange for dependency**.

## The line of descent

| Name | Contribution |
|---|---|
| D3PM (2021) | diffusion over discrete states |
| Diffusion-LM, SSD-LM (2022) | diffusion in embedding space |
| SEDD (2023) | learn probability ratios (score entropy) |
| MDLM, MD4 (2024) | simplified masking objective |
| **LLaDA** (February 2025) | 8B from scratch, on par with LLaMA 3 8B on many tasks |
| Dream (2025) | initialized from an autoregressive model |
| Mercury, Gemini Diffusion, Seed Diffusion (2025) | commercial systems, over 1,000 tokens/second |
| **Block diffusion** (BD3-LM, 2025) | autoregressive across blocks, diffusion inside; KV cache works |
| Fast-dLLM, SDAR, LLaDA 2.x | speedups; version 2.1 can edit tokens already written |

::more CDLM: faster diffusion generation::

**CDLM** ([2026](https://www.together.ai/blog/consistency-diffusion-language-models)) removes two bottlenecks at once. *No KV cache*: change the attention mask to **block-wise** causal, and cache every finished block. *Too many steps*: distil for consistency, meaning that from a heavily masked state the student must predict what it would predict after seeing more, so it can finalise several tokens per step. The authors report up to 14.5 times faster generation on maths and code.

::end::

## Strengths and weaknesses

**Strong:** parallel; natural infilling; can correct mistakes (in variants that allow it); conditions on both sides. **Weak:** length must be fixed in advance or handled in blocks; each step reruns the whole block; at the largest scale, quality still trails autoregression.

## A surprising use: drafting

**DFlash** (2026) uses a small block-diffusion model to draft a whole block in **one** pass, which the large autoregressive model then verifies ([[speculative]]). Quality is guaranteed by the large model, speed comes from diffusion. The authors report over 6× speedup, and 2.5× over EAGLE-3.

```quiz
Q: How is masked diffusion like BERT, and how does it differ?
A: Alike: it predicts masked tokens with no causal mask. Different: the masking rate ranges from 0 to 100% and the loss is weighted so it becomes a generative model.
Q: Why does one-step generation give jumbled sentences?
A: Positions are sampled independently, without knowing what the others chose.
Q: What does block diffusion solve?
A: Arbitrary-length generation with a reusable KV cache, by going autoregressively from block to block.
Q: Why are diffusion models good drafters for speculative decoding?
A: They produce a whole block in one pass; errors are harmless because the large model verifies.
```
