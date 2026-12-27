---
title: Putting it together: a small GPT that trains in your browser
---
We have every piece. This lesson assembles a complete GPT **with hand-written gradients**, in NumPy only, running right on this page. The goal is to see all of it, not speed.

## Data through the model

| Step | Shape |
|---|---|
| token ids | $(B,T)$ |
| embedding + position | $(B,T,d)$ |
| $L$ blocks | $(B,T,d)$, unchanged |
| logits | $(B,T,V)$ |
| labels: shifted left by one | $(B,T)$ |

Every position is a next-token exercise, so a 32-token sequence gives 32 exercises in one pass.

::play tinylm::

## A tiny autograd for arrays

Like the `Value` class in [[mang-noron]], but each node is an array. `unbroadcast` sums gradients back to the right shape when NumPy has silently copied a dimension.

::code 1::

## The model

The training text is the opening of *The Tale of Kiều*, the best-known Vietnamese poem.

::code 2::

## Training and generating

::code 3::

It has memorized two sentences of the poem. That is **rote learning**, exactly as expected from 134 characters repeated: the model works, but generalizing takes much more varied data.

## Experiments to try

1. Remove `+ causal`. The loss drops suspiciously fast but the output is nonsense: the model is peeking at the answer.
2. Remove `m.pos.take(...)`. How much worse does it get?
3. Set `L=0`. A bigram model remains; where does the loss stall?
4. Remove the factor `(d // m.h) ** -.5`.
5. Replace argmax with temperature sampling ([[giai-ma]]).

## From here to a real LLM

The difference is mostly **scale**: a tokenizer instead of characters, RoPE, SwiGLU, a KV cache, thousands of GPUs, trillions of tokens. The skeleton is still the 15 or so lines in `__call__`.

```quiz
Q: Why does a 32-token sequence give 32 training exercises?
A: With the causal mask each position sees only the past, so every one is a valid next-token exercise, computed at once.
Q: Without the causal mask the loss falls fast but generation is bad. Why?
A: In training each position can see the next token, so it only learns to copy; at generation time that token does not exist.
Q: How are labels made from the inputs?
A: Shift left by one: the label at $t$ is the token at $t+1$.
Q: What model remains with $L=0$ blocks?
A: Almost a bigram: the logits depend only on the current token (and its position).
```
