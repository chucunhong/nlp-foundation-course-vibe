---
title: Efficient reasoning: thinking just enough, overthinking, latent thought
---
Reasoning models get better by writing more, and cost more for the same reason. This lesson asks: **how much thinking is enough**, and does it have to be written in words?

## Two kinds of waste

- **Overthinking**: asked 2+3, it double-checks five times. The right answer often appears early and the rest only confirms it.
- **Underthinking**: hopping from idea to idea without finishing any.

A simple model: in each review round a wrong answer is fixed with probability $a$ and a right one is broken with probability $b$. Accuracy drifts to $\frac{a}{a+b}$ **regardless** of the start. An easy question that starts above that level gets worse with more thinking.

::code 1::

::play overthink::

## Four places to save

| Where | How |
|---|---|
| **Training** | length-penalized rewards (L1, Kimi k1.5), distilling short chains, mixing "think" and "no-think" data |
| **Prompt** | Chain of Draft (a few words per step), low/medium/high effort |
| **Decoding** | budget forcing (s1: insert "Wait" to extend, an end marker to cut), stop once the answer is stable |
| **System** | route easy questions to a non-thinking model ([[ghep-model]]), speculative decoding |

> **Pitfall:** a length penalty that is too strong teaches the model to **hide** steps or to skip checks it needs. Compare at equal accuracy and per difficulty level, not just by average token count.

## Stopping a vote early

Self-consistency with 40 samples for every question is wasteful: if the first 5 agree, that is enough. **Adaptive consistency** stops when the leader is unlikely to be overturned.

::code 2::

## Latent reasoning

Words are a narrow channel: each step squeezes a state with thousands of dimensions into **one** token. Ways to use fewer words:

| Direction | Idea |
|---|---|
| Pause/filler tokens | add blank tokens to gain extra passes (pause tokens) |
| Gradual internalization | shorten the chain step by step during training (iCoT) |
| **Coconut** | feed the last hidden state straight in as the next input, bypassing the vocabulary |
| **Looped layers** | run the same block several times ([[residual-loop]]) |
| Diffusion | revise a whole span of thought in parallel ([[diffusion-lm]]) |

Gains: speed, bandwidth, and (in principle) keeping several possibilities alive. Losses: it is **unreadable** for oversight, and training signal is hard to define. The evidence is mixed: one causal analysis finds that Coconut-style latent tokens sometimes act as placeholders rather than real "thinking" ([2512.21711](https://arxiv.org/abs/2512.21711)). Survey: [2507.06203](https://arxiv.org/abs/2507.06203).

## Is a chain of thought faithful?

The written text is not necessarily the real reason. Plant a hint in the question and models use it but often **do not mention** it in their reasoning (Turpin 2023; Anthropic 2025). So a chain of thought is useful for **spotting** bad signs, but their absence proves nothing. And do not optimize the chain itself to "look good": the model learns to hide.

```quiz
Q: Why can more thinking make easy questions worse?
A: Accuracy is pulled toward a/(a+b); easy questions start above it, so review rounds break more than they fix.
Q: Where does adaptive consistency save?
A: It stops sampling once the leading answer is far enough ahead, so easy questions need only a few samples.
Q: How does Coconut differ from ordinary chain of thought?
A: The hidden state is fed directly into the next step instead of being squeezed into one word token.
Q: If the chain of thought looks fine, does that prove the model is not cheating?
A: No; a model can use information without saying so.
```
