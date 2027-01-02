---
title: Positional encoding: sinusoidal, learned, ALiBi, RoPE, YaRN, NoPE
---
Attention cannot tell "dog bites man" from "man bites dog". Order must be injected, and how you inject it decides how long a sequence the model can read.

## The line of descent

1. **Absolute sinusoidal** (2017): add $PE_{p,2i}=\sin(p/10000^{2i/d})$, $PE_{p,2i+1}=\cos(\cdot)$ to the embeddings. Like many clock hands turning at different speeds.
2. **Learned** (GPT-2, BERT): a table with one vector per position. Position 1025 does not exist if the table has 1024 rows.
3. **Relative** (Shaw 2018, Transformer-XL, T5): add a bias that depends on the distance $i-j$ to the attention score. T5 groups distances into buckets.
4. **ALiBi** (2021): subtract $m_h|i-j|$ directly; the farther, the bigger the penalty, with one slope per head.
5. **RoPE** (2021): rotate $q$ and $k$. The default in most LLMs.
6. **NoPE**: use nothing; the causal mask leaks order by itself. Many 2025–2026 models use NoPE in global layers and RoPE in local ones.
7. **Learned relative bias, new edition** (Inkling, 2026): add to the attention score a value that depends on distance **and** on the content of the query. T5's idea (2019) returns with context added. Many 2026 models also rotate only **part** of the dimensions (partial RoPE; MiniMax-M3 rotates 64 of 128).

## RoPE: rotate instead of add

Split the vector into pairs $(x_{2i},x_{2i+1})$, treat each pair as a point in the plane, and rotate it by $p\,\theta_i$ with $\theta_i=10000^{-2i/d}$:

$$\begin{pmatrix}x'_{2i}\\x'_{2i+1}\end{pmatrix}=\begin{pmatrix}\cos p\theta_i&-\sin p\theta_i\\\sin p\theta_i&\cos p\theta_i\end{pmatrix}\begin{pmatrix}x_{2i}\\x_{2i+1}\end{pmatrix}$$

::math::
**Meaning.** This $\cos,\sin$ matrix **rotates** a point in the plane. A token at position $p$ is rotated by the angle $p\,\theta_i$. Each pair of numbers $i$ has its own speed, like the second, minute and hour hands of a clock.

**Why.** Attention only looks at the **angle between** two vectors. Rotating both by the same extra angle leaves that angle unchanged, so the result depends only on the distance between the tokens. Several speeds let the model tell both near and far distances apart.

**Example.** Let each position rotate by $90°$. The point $(1,0)$ becomes $(0,1)$ at position 1 and $(-1,0)$ at position 2: $90°$ apart. Two tokens at positions 5 and 6 are also exactly $90°$ apart.
::endmath::

**The magic:** rotate $q$ by $m\theta$ and $k$ by $n\theta$, and their dot product depends only on $(m-n)\theta$. Each token is encoded absolutely, yet attention sees **relative** position. No extra parameters, no change in vector length.

**By hand:** $d=2,\theta=1$ rad. $q=k=(1,0)$ at positions 3 and 1: $q'=(\cos3,\sin3)$, $k'=(\cos1,\sin1)$, product $=\cos(3-1)=\cos2=-0.416$. At positions 103 and 101 it is still $\cos2$.

::play rope::

::code 1::

> **Implementation pitfall:** there are two ways to pair dimensions: neighbours (0,1),(2,3), or first half with second half (0,d/2). Weights trained one way and run the other way produce gibberish. Converting between them is just a permutation of dimensions.

## Extending the context

The model was trained on 8k tokens and you want 128k. The rotation angles at position 100,000 were never seen.

| Method | Idea |
|---|---|
| Position Interpolation | squeeze positions: $p\to p/s$. Simple, but blurs short distances |
| NTK-aware | raise the base so only low frequencies are squeezed |
| **YaRN** | keep high frequencies, interpolate low ones, adjust attention temperature |
| LongRoPE | search a separate factor for each dimension |
| large base from the start | LLaMA 3 uses base 500,000 |

::code 2::

Fast-turning dimensions (many turns) encode nearby relations, so they stay as they are (factor 1). Slow ones encode coarse position, so they are squeezed 16 times.

## Variants worth knowing

- **p-RoPE / partial RoPE**: rotate only some dimensions; the rest match content regardless of distance (GPT-NeoX, Gemma 4, DeepSeek-V4).
- **M-RoPE, 2D-RoPE**: split dimensions among time, height and width, for images and video (Qwen-VL).
- **xPos**: adds a decay factor for better extrapolation.
- **CoPE, FoPE, PaTH, GRAPE**: content-dependent positions or learned rotations.

## Long on paper versus long in practice

A 1-million-token window does not guarantee the model uses all of it. **Lost in the middle**: information in the middle is often ignored. Measure with needle-in-a-haystack, or the stricter RULER, LongBench and HELMET ([[benchmark]]). The trap in needle tests: the question usually shares words with the needle, so matching words is enough. [NoLiMa](https://arxiv.org/abs/2502.05167) removes that overlap, and at 32K tokens 11 of 13 models fall below half of their own short-text score.

```quiz
Q: Why does RoPE give relative position although it rotates by absolute position?
A: The dot product of two vectors rotated by $m\theta$ and $n\theta$ depends only on the difference $(m-n)\theta$.
Q: Is RoPE applied to Q, K or V?
A: Only Q and K. V carries content and needs no rotation (except in designs that share K and V, such as DeepSeek-V4's CSA).
Q: How does YaRN differ from Position Interpolation?
A: PI squeezes all frequencies equally; YaRN keeps high frequencies so nearby relations stay sharp, squeezes only low ones, and adjusts the temperature.
Q: How can NoPE still know the order?
A: With a causal mask each position sees a different number of tokens, so the model can infer position.
```
