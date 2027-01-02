---
title: Beyond residuals: Hyper-Connections, mHC, Attention Residuals and looped Transformers
---
The addition $x+f(x)$ stood untouched for 10 years after ResNet. In 2025–2026 it was re-examined from two sides: **how layers are connected**, and **whether every layer needs its own weights**.

## Hyper-Connections (HC): several parallel streams

Replace one $d$-dimensional stream with $n$ streams (usually 4). Layers still take a $d$-dimensional input:

$$X_{l+1}=B_lX_l+C_l\,F_l(A_lX_l)$$

::math::
**Meaning.** $X_l$ holds $n$ streams of information running in parallel. Layer $F$ reads a mixture of them ($A$), works, and writes the result back to the streams ($C$). $B$ decides how the old streams mix.

**Why.** With one stream and $A=B=C=1$ we get back the familiar $x+F(x)$. Several streams let a layer keep a message for a distant layer without the ones between writing over it.

**Example.** Two streams $(4,2)$ and $A=(0.5,0.5)$: the layer reads 3 and, say, returns 1; $C=(1,0)$ writes it to the first stream. $B$ keeps 90% and mixes 10%: $(3.8,2.2)$. The result is $(4.8,2.2)$.
::endmath::

$A$ (1×n) merges the streams into an input, $C$ (n×1) sends the output back to the streams, $B$ (n×n) mixes the streams.

**The problem:** over $L$ layers the signal is multiplied by $B_LB_{L-1}\cdots B_1$. With a free $B$ that product explodes or dies, the very disease residuals had cured.

## mHC: force B onto a manifold (DeepSeek, December 2025)

Require $B$ to be **doubly stochastic**: non-negative, with every row and column summing to 1. Then:

- Its spectral norm never exceeds 1: no explosion.
- The product of two such matrices is another one: safe at any depth.
- The mean across streams is preserved.

The projection uses **Sinkhorn–Knopp**: take $\exp$, then alternately normalize columns and rows (DeepSeek-V4 iterates 20 times). $A$ and $C$ pass through sigmoids to stay non-negative and bounded.

::play sinkhorn::

::code 1::

Follow-ups: **KromHC** (Kronecker products, no Sinkhorn loop), **sHC** (spectral-norm constraint), Qwen's **Gated Residuals** (4 streams read and written through gates, no mixing matrix).

## Attention Residuals (Kimi, March 2026)

Plain residuals add every earlier output with weight 1: $h_l=\sum_{i<l}v_i$. The deeper you go, the larger the sum and the more diluted each layer's contribution. **AttnRes** switches to attention **over depth**:

$$h_l=\sum_{i<l}\alpha_{i\to l}\,v_i,\qquad \alpha_{\cdot\to l}=\text{softmax}_i\big(w_l\cdot\text{RMSNorm}(v_i)\big)$$

::math::
**Meaning.** The input of layer $l$ is a **weighted average** of the outputs of all earlier layers ($v_i$). The weights $\alpha$ come from attention: layer $l$ asks "which layer has what I need?".

**Why.** Adding everything with weight 1 makes the sum grow with depth while each layer sinks into it. Softmax keeps the weights adding to 1 and lets a layer draw directly from a distant one.

**Example.** Three earlier layers score $(0,0,2)$: weights 11%, 11%, 79%. This layer listens almost only to the third. With scores $(0,0,0)$ each gets 33%.
::endmath::

$w_l$ is a learned "pseudo-query" for each layer. Initializing $w_l=0$ means a plain average. **Block AttnRes** attends over blocks of layers to save memory. Kimi K3 uses this.

A symmetry worth remembering: RNN → attention replaced sequential compression over **time**; residual → AttnRes replaces accumulation over **depth**.

::code 2::

## Looped Transformers: more depth, no more parameters

Run **the same group of layers several times**. History:

- **Universal Transformer** (2018): loop one layer and decide when to stop (ACT).
- **Early exit** (DeeBERT 2020, CALM 2022, LayerSkip 2024): the opposite direction, easy tokens stop at a middle layer once the model is sure enough. Hard to batch because every token stops elsewhere; LayerSkip uses the early layers to **draft** and the full model to verify ([[speculative]]).
- **ALBERT** (2019): share weights to save parameters.
- **Huginn / recurrent depth** (2025): loop to "think" longer at run time.
- **Mixture-of-Recursions, Ouro** (2025): a different number of rounds per token; LoopLMs.
- **GLM-5.4** (December 2026): Z.ai's first flagship of this kind. 26 layers run once, **28 layers run twice**, 24 run once: 78 stored layers, 106 layer applications.
- **Inkling 2 Mini** (November 2026): 24 stored layers, the middle 12 run **3 times**, giving 48 applications. Measured on one DGX Spark (by [Raschka](https://magazine.sebastianraschka.com/p/roundup-looped-transformers-qwen4)): 1, 2, 3 rounds give 68, 48.6 and 37.8 tokens/s, so each extra round adds about 6 ms.

**Loop, or stack more layers?** Saunshi 2025 compared them at equal compute: 12 layers run twice reach 34.3% on math word problems, a normal 24-layer model 29.3%, although the looped model has **worse** perplexity (7.90 versus 7.40) and loses on knowledge questions. Depth helps **reasoning**; parameters help **memory**.

**Gain:** multi-step reasoning inside the hidden state instead of written text. **Cost:** computation grows with rounds; the KV cache can grow with rounds unless handled carefully (GLM-5.4 uses a 128-token window on the second pass and reuses the already selected token list); and the written chain of thought may no longer reflect all the internal computation, an issue for safety monitoring.

::code 3::

::more Why do looped models tend to blow up in training?::

Ignoring the nonlinear part, one loop is $h\leftarrow Ah+Be$. After $T$ loops you have $A^T$: once the largest eigenvalue reaches 1, the state keeps growing. **Parcae** ([Together AI, 4/2026](https://www.together.ai/blog/parcae)) constrains the eigenvalues to stay below 1, and reports a 770M model on par with an ordinary 1.3B one trained on the same data. It is the same problem as in RNNs ([[rnn]]), only looped over **depth** instead of time.

::code 4::

::end::

```quiz
Q: Why does mHC need doubly stochastic matrices?
A: Their spectral norm is at most 1 and the set is closed under multiplication, so the product over all layers cannot explode.
Q: What does Sinkhorn–Knopp do?
A: It alternately normalizes the columns and rows of a positive matrix until every row and column sums to 1.
Q: How does AttnRes change the residual sum?
A: It replaces the fixed weight 1 with content-dependent softmax weights over earlier layers' outputs.
Q: GLM-5.4 stores 78 layers but applies 106. Check the arithmetic.
A: $26+28\cdot2+24=106$.
Q: Do looped Transformers reduce computation?
A: No. They save parameters (weight memory), while computation grows with the number of rounds.
```
