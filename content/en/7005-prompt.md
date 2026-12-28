---
title: Prompting, in-context learning and context engineering
---
Prompting is the cheapest programming: no training, changes in seconds. Since 2025 the focus has moved from "magic wording" to **putting the right information in the context**.

## In-context learning

Give a few examples and the model follows them **without changing weights**. Current explanations: induction heads find and copy patterns ([[giai-thich]]); implicit Bayesian inference; attention emulating a few steps of gradient descent.

What experiments show: consistent format matters a lot; example **order** matters and the last one weighs heavily; skewed label counts cause bias; choosing examples **similar to the question** (kNN) beats fixed ones. Many-shot (hundreds of examples) works with long contexts.

## Techniques by family

| Family | Techniques |
|---|---|
| Basic | zero-shot, few-shot, roles, clear instructions + output format |
| Reasoning | **CoT**, zero-shot CoT, self-consistency, least-to-most, step-back, plan-and-solve |
| Search | Tree/Graph of Thoughts |
| Code | PAL, Program of Thoughts: write code to compute |
| Preparing before answering | **generated knowledge** (write relevant facts first, then answer), **rephrase-and-respond** (restate the question), **self-discover** (pick and compose reasoning steps) |
| Hints and example choice | **directional stimulus** (a small model writes hint keywords), **active-prompt** (label exactly the questions the model is least sure about), **ART** (fetch tool-use demonstrations from a library) |
| Speed | **skeleton-of-thought**: write an outline, then expand the points in parallel |
| Prompts that write prompts | **meta-prompting**: have the model draft, check and fix prompts by structure |
| Self-check | self-refine, Chain-of-Verification |
| Automatic optimization | APE, OPRO, **DSPy** (MIPRO), TextGrad, **GEPA** |

For reasoning models (o1, R1 onwards): state goals and constraints, and **do not** demand "think step by step"; they already do.

## A good prompt skeleton

```text
Goal:      one sentence, the desired outcome
Context:   who uses it, what the data is
Rules:     what to do, with the REASON
Examples:  2-5, including hard cases
Data:      <document> ... </document>
Output:    JSON schema or template; what to do when unsure
```

## Label bias and calibration

::code 1::

**Contextual calibration** (Zhao 2021): measure the bias with an empty input, then subtract it.

::play fewshot::

## Context engineering

Context is finite working memory. More is not better: **context rot** means accuracy declines as context grows. **Lost in the middle** (2023): the same fact is used well at the start or end of the context and often missed in the middle. So put instructions and the most important passage at the two ends. Four operations:

- **Write out**: notes, files, memory.
- **Select in**: fetch the right thing at the right time.
- **Compress**: summarize history, drop old tool results.
- **Isolate**: sub-agents with their own context return only conclusions.

**State everything up front.** When requirements emerge over several chat turns, models tend to guess early, answer too soon and then cling to the wrong draft. [One study](https://arxiv.org/abs/2505.06120) (ICLR 2026 Outstanding Paper) measured an average drop of 39% compared with giving everything in one turn. If a chat has gone astray, ask the model to summarize the requirements and start a new chat with them.

Keep the beginning **stable** to hit the prompt cache ([[kv-cache]]).

::more Edit the answer instead of sending another message::

When a draft has one mistake, you usually write "this part is wrong, fix it". [In-Place Feedback](https://arxiv.org/abs/2510.00777) (EMNLP Outstanding Paper) shows a better way: **edit the model's own answer**, cut what follows the edit, and let the model continue. It was more accurate on five reasoning sets and used fewer tokens, because the model no longer reads both the wrong draft and the complaint. In a study with domain experts, combining the two styles worked best. Note that this needs an API that can continue from an existing answer, a feature some providers have removed.

::end::

## Work like an engineer

1. Write 20–50 test cases first. 2. Change one thing at a time. 3. Run several times and compare statistically ([[llm-judge]]). 4. Version prompts with the code.

::code 2::

Fixing 6 cases while breaking 3 proves nothing yet.

```quiz
Q: Does in-context learning update the weights?
A: No. Examples only change hidden states and attention during that run.
Q: Why can few-shot prompts favour one label?
A: Because of label counts, example order (especially the last) and word frequency. An empty input lets you measure and correct it.
Q: Name the four operations of context engineering.
A: Write out, select in, compress, isolate.
Q: How does DSPy differ from hand-written prompts?
A: You declare inputs/outputs and a metric; an optimizer searches for the best instructions and examples.
```
