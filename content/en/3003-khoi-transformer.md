---
title: The Transformer block: residuals, normalization, FFN, SwiGLU
---
A Transformer block does two jobs: **communicate** (attention, between tokens) and **think** (FFN, within each token). Around them, residuals and normalization make it possible to stack hundreds of layers.

## A modern block

```text
x ──┬─────────────────────┐
    └► RMSNorm ► Attention ┴►(+)──┬──────────────────┐
                                  └► RMSNorm ► SwiGLU ┴►(+)──► x'
```

$$x\leftarrow x+\text{Attn}(\text{Norm}(x)),\qquad x\leftarrow x+\text{FFN}(\text{Norm}(x))$$

::math::
**Meaning.** $x$ is the vector of one token. Each step normalizes a copy, passes it through a layer, and **adds the result to** $x$. First attention (look at other tokens), then the FFN (think alone).

**Why.** Adding instead of replacing means old information is never lost, and the gradient always has a straight way through. Normalizing first gives every layer inputs of the same size.

**Example.** Suppose each layer passes the signal on with a factor of only 0.1. Twelve layers in a row without the addition: $0.1^{12}=10^{-12}$, dead. With it the factor is $1+0.1$: $1.1^{12}\approx3.1$, still alive.
::endmath::

::play block::

## Residuals: the main stream

Picture a $d$-dimensional **river** flowing from the embedding to the output. Each layer reads from it, computes, and **adds** back. No layer overwrites. Because of addition:

- Gradients have a direct route back to the first layer.
- Initialized near 0, a block is almost the identity: a deep network starts out like a shallow one.
- Layers send each other messages through the stream; this is the viewpoint of interpretability research ([[giai-thich]]).

## Normalization: where and which kind

**LayerNorm**: for each token, subtract the mean and divide by the standard deviation over the $d$ dimensions, then rescale with learned $\gamma,\beta$. BatchNorm is not used because sentence lengths vary and the batch may be 1 during generation.

**RMSNorm** drops the mean subtraction: $x/\sqrt{\text{mean}(x^2)}\cdot\gamma$. Cheaper, similar quality.

| Placement | Formula | Character |
|---|---|---|
| Post-norm (2017) | $\text{Norm}(x+f(x))$ | hard to train when deep, needs warmup |
| **Pre-norm** (GPT-2 onwards) | $x+f(\text{Norm}(x))$ | stable; the main stream is never normalized |
| Sandwich (Gemma 2) | $x+\text{Norm}(f(\text{Norm}(x)))$ | tames large outputs |
| Reordered post-norm (OLMo 2) | $x+\text{Norm}(f(x))$ | |
| **QK-Norm** | normalize $q,k$ before multiplying | stops attention scores exploding |
| DeepNorm, ReZero, LayerScale, DyT | adjust residual scale, or replace norm with tanh | |

## The FFN: where knowledge lives

$$\text{FFN}(x)=W_2\,\phi(W_1x),\qquad \text{SwiGLU}(x)=W_2\big(\text{SiLU}(W_gx)\odot W_1x\big)$$

::math::
**Meaning.** $W_1$ asks thousands of questions of the form "does the input look like this pattern?"; $\phi$ keeps the patterns that match; $W_2$ writes the matching content. SwiGLU adds a branch $W_g$ as a gate that decides how far each pattern opens.

**Why.** Without $\phi$, $W_2W_1$ is just one matrix: two layers are no better than one. The bend in $\phi$ is what lets the model learn if–then relations.

**Example.** With ReLU: matches $(2,-1)$ become $(2,0)$, so the second pattern is off. With SwiGLU: the content is 2; a gate of 3 gives $\text{SiLU}(3)=2.86$, hence 5.7; a gate of $-3$ gives $-0.14$, hence $-0.28$, almost closed.
::endmath::

The original FFN expands to $4d$ and shrinks back. **SwiGLU** adds a gate branch; to keep the parameter count, it uses $\frac23\cdot4d\approx2.67d$.

You can view the FFN as key–value memory (Geva 2021): each row of $W_1$ is a pattern to recognize, each column of $W_2$ is what gets written to the stream when it matches. The FFN holds about 2/3 of the parameters, and it is the part replaced by [[moe]].

::code 1::

With no residual and no norm, the signal dies. Pre-norm keeps it alive, and the $1/\sqrt{2L}$ factor keeps it from growing much.

## Counting parameters

Per block: attention $4d^2$, FFN $\approx8d^2$, total $\approx12d^2$. GPT-2 small has $d=768$ and 12 layers: $12\cdot12\cdot768^2\approx85$ million, plus embeddings $50257\cdot768\approx39$ million, giving 124 million.

::code 2::

## The output

After the last layer: a norm, then multiply by a $d\times V$ matrix to get logits. **Weight tying** shares that matrix with the embedding; small models often do, large ones usually keep them separate.

```quiz
Q: How do attention and the FFN divide the work?
A: Attention moves information between tokens; the FFN processes each token nonlinearly on its own.
Q: Why is pre-norm easier to train than post-norm?
A: Normalization does not sit on the residual stream, so gradients have an identity path straight back.
Q: Why does SwiGLU usually use width $\frac83d$ instead of $4d$?
A: SwiGLU has three matrices instead of two; shrinking the width by 2/3 matches a plain FFN's parameter count.
Q: What does QK-Norm solve?
A: It bounds the size of $q$ and $k$ so attention scores do not explode and softmax does not saturate.
Q: Why do Transformers use LayerNorm rather than BatchNorm?
A: LayerNorm works on each token separately, independent of batch or length, so training and generation behave the same.
```
