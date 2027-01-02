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

::more More on examples, and some foundational techniques::

**What do examples teach the model?** Two results that seem to disagree:

- [Min 2022](https://arxiv.org/abs/2202.12837): replacing correct labels with **random** ones barely lowers scores, across 12 models. Examples mostly convey the label set, the kind of text and the format.
- [Wei 2023](https://arxiv.org/abs/2303.03846): **flip** the labels (praise marked as blame) and small models still answer from what they already know, while large ones follow the examples. So the larger the model, the more dangerous wrong examples are.

**Extra sentences hurt.** Adding one irrelevant sentence to a maths problem makes scores drop sharply ([GSM-IC](https://arxiv.org/abs/2302.00093)). Remove the surplus, or tell the model to ignore it.

| Technique | Main idea |
|---|---|
| **Scratchpad** ([2021](https://arxiv.org/abs/2112.00114)) | train the model to write intermediate steps on "scratch paper"; the forerunner of CoT |
| **AutoPrompt** ([2020](https://arxiv.org/abs/2010.15980)) | use gradients to find trigger words; ancestor of automatic prompt optimization and of the GCG attack ([[an-toan]]) |
| **Decomposed prompting** ([2022](https://arxiv.org/abs/2210.02406)) | split the job among sub-prompts, any of which can be swapped for a tool |
| **SatLM** ([2023](https://arxiv.org/abs/2305.09656)) | the model only translates the problem into logical constraints; a solver does the reasoning |
| **Re-reading** ([2023](https://arxiv.org/abs/2309.06275)) | write the question twice, so the second reading already knows the whole question |
| **Chain of density** ([2023](https://arxiv.org/abs/2309.04269)) | summarize in rounds, each adding missing points without getting longer |
| **Batch prompting** ([2023](https://arxiv.org/abs/2301.08721)) | put several questions in one call to share the cost of the instructions; too many lowers quality |

::end::

::more How do you ask for answers that differ?::

Ask for "a joke about coffee" ten times and you often get nearly the same one. This is **mode collapse** after alignment: raters like the familiar, so the model learns to say familiar things. Raising the temperature helps only partly, and too much turns text into garbage. Alternatives:

- **Verbalized sampling** ([2025](https://arxiv.org/abs/2510.01171)): ask for *"5 answers with the probability of each"*, then pick one at random. The authors report 1.6–2.1 times more diversity in creative writing without any training. The probabilities a model states are only hints; do not treat them as calibrated.
- **Vary the input**: shuffle lists, change the role or viewpoint, show the answers you already have and ask it to avoid them.

It matters most when **generating synthetic data** ([[du-lieu]]): ten thousand look-alike samples teach far less than the number suggests.

::end::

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
