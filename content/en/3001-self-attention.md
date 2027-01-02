---
title: Self-attention, number by number
---
In self-attention every token looks at every other token in the same sentence and rewrites itself based on what it sees. We work through one example fully by hand before writing code.

## Intuition: a soft dictionary lookup

In a Python dictionary `d[key]` only answers on an exact match. Attention is the soft version: every key matches partially, and the result is a **weighted average** of the values.

Each token $x_i$ produces three vectors through three learned matrices:

- **Query** $q_i=x_iW_Q$: "what am I looking for?"
- **Key** $k_i=x_iW_K$: "what do I offer for others to find?"
- **Value** $v_i=x_iW_V$: "if chosen, what information do I hand over?"

Example: in "the cat did not eat because **it** was full", the query of "it" asks for "an animal noun earlier on"; the key of "cat" matches; the value of "cat" flows into the representation of "it".

Keys are separate from values because what you **search by** differs from what you **retrieve**. Queries are separate from keys because relations are asymmetric: "it" needs "cat", but "cat" does not need "it".

$$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

::math::
**Meaning.** $QK^\top$ is a score table: rows are the tokens asking, columns the tokens looked at, and a large number means a good match. Softmax turns each row into shares that add up to 1. Multiplying by $V$ **mixes the information** in those shares.

**Why.** A dot product is large when two vectors point the same way, so it measures the match. Being a sum of $d_k$ numbers, it naturally grows to the size of $\sqrt{d_k}$; we divide to bring it back to a normal scale. Without this, softmax puts everything in one place and the model nearly stops learning.

**Example.** $d_k=64$, raw scores 16 and 8. Divided by $\sqrt{64}=8$ they become 2 and 1, and softmax gives 73% and 27%. Undivided: 99.97% and 0.03%, as if the second token did not exist.
::endmath::

## By hand with 3 tokens

Given (already multiplied by the $W$ matrices), $d_k=2$:

| Token | q | k | v |
|---|---|---|---|
| A | (1, 0) | (1, 0) | (10, 0) |
| B | (0, 1) | (0, 1) | (0, 10) |
| C | (1, 1) | (1, 1) | (5, 5) |

**Step 1, scores for C:** $q_C\cdot k_A=1$, $q_C\cdot k_B=1$, $q_C\cdot k_C=2$.

**Step 2, divide by $\sqrt2$:** $0.707,\ 0.707,\ 1.414$.

**Step 3, softmax:** $e^{0.707}=2.028$, $e^{1.414}=4.113$; sum $8.169$; weights $0.248,\ 0.248,\ 0.503$.

**Step 4, mix:** $0.248(10,0)+0.248(0,10)+0.503(5,5)=(5,5)$.

Doing A, B and C at once is exactly the matrix product.

::play attention::

::code 1::

## Why divide by $\sqrt{d_k}$

If the entries of $q$ and $k$ are independent with mean 0 and variance 1, then $q\cdot k$ has variance $d_k$. With $d_k=512$, scores swing by about ±22; softmax puts nearly everything in one cell and its gradient is almost 0. Dividing by $\sqrt{d_k}$ brings the variance back to 1.

::code 2::

## Masks

- **Causal mask**: set scores for the future to $-\infty$ **before** softmax. This lets every position train at once without peeking at the answer.
- **Padding mask**: ignore padding tokens.

> **Pitfall:** multiplying weights by 0 **after** softmax is wrong: they no longer sum to 1, and the future has already influenced the denominator.

## Multiple heads

One head gives each token a single attention distribution. To look for the subject, the previous word and the opening bracket at the same time you need several heads. Split the $d$ dimensions into $h$ parts of $d/h$, attend separately in each, concatenate, multiply by $W_O$. The total cost is almost unchanged.

::code 3::

## Three uses

| Kind | Q from | K, V from | Used in |
|---|---|---|---|
| Self (bidirectional) | this sentence | this sentence | encoders, BERT |
| Self (causal) | this sentence | this sentence, past only | GPT |
| Cross | decoder | encoder | translation, T5, Whisper, some multimodal models |

## Cost

For length $n$: time $O(n^2d)$, attention matrix memory $O(n^2)$ per head. Ten times more context makes this part 100 times larger.

- **FlashAttention** does not change the maths; it works in blocks so the $n\times n$ matrix is never written to main memory: memory drops to $O(n)$, several times faster, and the result is **exact**.
- To truly beat $n^2$ you must change the algorithm: [[sparse-attention]], [[tuyen-tinh]].

## What attention cannot do alone

1. **It ignores order.** Permute the inputs and the outputs permute the same way. You need [[vi-tri]].
2. **It mixes but does not compute.** The output is a weighted sum of values; nonlinear processing is the FFN's job ([[khoi-transformer]]).

```quiz
Q: Why use three separate projections Q, K, V instead of $X$ directly?
A: So relations can be asymmetric (Q differs from K), and so that what you search by (K) differs from what you bring back (V). With raw $X$ each token would mostly match itself.
Q: What happens if you drop $\sqrt{d_k}$ when $d_k$ is large?
A: Scores have variance $d_k$, softmax saturates to nearly one-hot, gradients are near 0 and learning is very slow.
Q: Does the causal mask go before or after softmax? Why?
A: Before, as $-\infty$. The weights still sum to 1 and the future does not affect the denominator.
Q: Does multi-head attention with $h$ heads cost $h$ times one head?
A: No. Each head has only $d/h$ dimensions, so the total is about the same as one $d$-dimensional head.
Q: Is FlashAttention an approximation?
A: No. The result is exact; it only reorganizes the computation into blocks to reduce memory traffic.
```
