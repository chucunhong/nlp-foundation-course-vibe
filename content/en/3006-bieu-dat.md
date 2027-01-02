---
title: What Transformers can compute: Chomsky, Dyck, depth and chain of thought
---
Two different questions: which functions can an architecture **express**, and does training **find** them? This lesson is mostly about the first; it explains why counting brackets is hard and why chain of thought helps.

## The Chomsky hierarchy

| Type | Recognizer | Memory | Example |
|---|---|---|---|
| 3. Regular | finite automaton | constant | regex, parity |
| 2. Context-free | pushdown automaton | a stack | nested brackets (**Dyck**) |
| 1. Context-sensitive | linear bounded machine | tape as long as the input | $a^nb^nc^n$ |
| 0. Unrestricted | Turing machine | unlimited | anything computable |

Human language sits slightly above type 2 ("mildly context-sensitive"). But this ladder measures **memory**, while a Transformer's limit is **parallel depth**, so neural networks do not slot neatly into it.

## How do RNNs and Transformers differ?

- **RNN**: reads sequentially with a fixed-size state. It can simulate finite automata; an LSTM can also **count** thanks to its additive cell, while a GRU is worse at that.
- **Transformer**: the number of sequential steps equals the number of layers $L$ and **does not grow with sentence length**. With $O(\log n)$ bits of numeric precision it lies in the circuit class **TC⁰** (constant depth with majority gates). It is widely believed (not proven) that TC⁰ does not contain every sequential problem, for example composing many permutations.

One bracket type (Dyck-1) does parallelize: depth at $t$ is a sum of $\pm1$, which is **uniform** attention times position. Built by hand:

::code 1::

::play dyck::

Two layers are enough. But the signal shrinks like $1/n$: expressible on paper does not mean learnable, or robust to 16-bit floats. This is one reason LLMs miscount on long strings.

## Chain of thought adds real power

Each generated token is one more **sequential** pass, and the token itself is external memory. Theory (Merrill & Sabharwal 2023): without intermediate steps a decoder is stuck in the parallel class; with **polynomially** many it can solve every polynomial-time problem. In permutation composition each step is just a table lookup.

::code 2::

Without writing steps, the known good strategy is combining in a **tree**, which needs about $\log_2n$ layers: a fixed-depth model runs out of layers as $n$ grows.

## Local windows make the model stronger, not just faster

There is another yardstick, finer than the Chomsky hierarchy: **linear temporal logic** (LTL), which talks about "at some point before", "immediately before", "ever since".

- **Hard** attention (each position looks at exactly one place), masked, without position encoding: recognizes exactly the **star-free** languages (2310.13897), the regular languages that need no **counting in cycles**. Parity lies outside.
- **Soft** attention at fixed precision, without position encoding: only as strong as the LTL fragment with a single "at some point in the past" operator (2505.23623). It knows *that* an `a` occurred somewhere, but not whether `a` came **immediately before** `b`.
- Adding **local attention** adds a second operator. Global and local cannot replace each other, and using both is strongest (an ACL 2026 best paper, 2605.00768). This is one explanation of why alternating window layers with global layers ([[attention-hieu-qua]]) sometimes even **improves** quality.

## Attention is associative memory

The classic **Hopfield** network (1982) stores patterns in $W=\sum\xi\xi^\top$ and holds about $0.14d$ of them. The **modern** version updates $q\leftarrow X^\top\mathrm{softmax}(\beta Xq)$, which is one attention step with keys = values = stored patterns, and its capacity grows **exponentially** in $d$.

::math::
**Meaning.** $X$ holds the stored patterns, one per row; $q$ is a vague fragment of memory. $Xq$ measures how similar $q$ is to each pattern, softmax turns that into shares, and mixing the patterns gives a new, clearer $q$.

**Why.** Each round the most similar pattern contributes more, so $q$ slides towards it. A large $\beta$ makes the choice decisive, so many patterns can lie close together without being confused.

**Example.** Similarity to two patterns is 0.9 and 0.3. $\beta=1$: a 65% and 35% mixture, still blurred. $\beta=10$: 99.8% and 0.2%, almost exactly the first pattern.
::endmath::

::code 3::

## Thinking tools

- **RASP**: a programming language in which each instruction maps to an attention or FFN layer. If a short RASP program exists, a Transformer can often learn the task and generalize over length.
- **Standard toys**: parity, modular addition, copying, reversal, Dyck-k: they separate architecture failures from data failures.
- "Transformers are Turing complete" (Pérez 2019) holds for **arbitrary-precision numbers and unlimited steps**; it says nothing about the model you are using.

```quiz
Q: Why does chain of thought increase what a Transformer can compute?
A: Each token adds a sequential pass and serves as external memory, going beyond the depth fixed by the number of layers.
Q: Dyck-1 needs only 2 layers, so why do LLMs miscount brackets in long strings?
A: One bracket's signal in the mean shrinks like 1/n, and expressible does not guarantee learnable.
Q: How does the modern Hopfield network relate to attention?
A: One update step is attention: the query is the state, keys and values are the stored patterns.
Q: Does "Turing complete" mean an LLM can solve every problem?
A: No; it assumes unlimited precision and unlimited steps.
```
