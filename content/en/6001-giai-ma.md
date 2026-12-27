---
title: Decoding: greedy, beam, top-k, top-p, min-p and structured output
---
The model only outputs a distribution. Turning it into text is the job of the **decoding algorithm**, which can make the same model dull, creative or incoherent.

## Deterministic

- **Greedy**: always take the largest token. Stable but repetitive.
- **Beam search**: keep the $B$ best sequences. Good for translation and speech recognition. For open-ended text the most probable sequence is usually bland and repetitive (Holtzman 2019): people do not say the most predictable thing.

Beams need **length normalization**, because every extra token lowers the log-probability: divide by $|y|^\alpha$.

## Sampling with a trimmed tail

The tail holds tens of thousands of bad tokens which together carry noticeable mass.

| Method | Keeps | Remark |
|---|---|---|
| Temperature $T$ | everything, sharpened or flattened | $T<1$ is more certain |
| **Top-k** | the $k$ largest tokens | rigid: same $k$ whether the distribution is sharp or flat |
| **Top-p** (nucleus) | the smallest set with sum $\ge p$ | adapts |
| **Min-p** | tokens with $p_i\ge m\cdot p_{max}$ | tolerates high temperature |
| Typical | tokens whose surprise is near the entropy | |
| $\eta$, $\epsilon$ cutoff; Mirostat; top-a; top-n-sigma; DRY; XTC | | other variants |

**By hand:** $p=(0.5,0.25,0.15,0.07,0.03)$. Top-k=2 keeps 2. Top-p=0.8 keeps 3 (0.5+0.25+0.15=0.9). Min-p=0.1 keeps tokens $\ge0.05$: 4 of them.

::play sampling::

::code 1::

Greedy (beam 1) picks "the" because 0.6 > 0.4 and gets stuck in a poor branch. Beam 2 finds "a bird" with probability 0.36.

## Fighting repetition

**Repetition penalty** divides the logits of tokens already used; **frequency/presence penalties** subtract according to count; **no-repeat n-gram** forbids outright. Too much breaks code and tables, where repetition is normal.

## Contrastive decoding

**Contrastive decoding**: subtract a small model's logits from a large one's to bring out what only the large one knows. **DoLa** does this between the last and early layers. **CFG** for text and **context-aware decoding** amplify the influence of the documents and reduce hallucination in RAG.

## Choosing sentences instead of tokens

- **Diverse beam**: split the beam into groups and penalize later groups for resembling earlier ones.
- **Contrastive search**: pick a token that is probable and whose vector is **unlike** what was already written: $(1-\alpha)\,p(v)-\alpha\max_j\cos(h_v,h_j)$.
- **MBR** (minimum Bayes risk): sample many sentences and choose the one **most similar to all the others** under a metric such as chrF or COMET. Strong in machine translation, where the most probable sentence is often not the best. Self-consistency ([[prompt]]) is MBR with the metric "answers are equal".

::code 2::

## Structured output

For 100% valid JSON, do not plead in the prompt: **mask** every token that would break the syntax. Compile the regex/JSON Schema/grammar into a state machine, where each state lists allowed tokens (Outlines, **XGrammar**, llguidance, llama.cpp's GBNF).

::code 3::

::more How can you check 200,000 tokens at every step?::

Many tokens look identical to a grammar: inside a JSON string, `cat` and `dog` have the same effect. **CFGzip** ([Sullivan & Koller 2026](https://arxiv.org/abs/2605.29986), EMNLP Outstanding Paper) groups interchangeable tokens into classes ahead of time and checks only one representative per class at each step. The output does not change by a single byte; the authors report up to 75 times lower latency on hard grammars.

::code 4::

The code uses a finite-state machine, so the comparison can be exact. A context-free grammar has a stack, which makes the exact question undecidable; CFGzip uses a stricter grouping that can be computed.

::end::

> **Pitfall:** valid syntax does not mean correct content. Forcing a format too early can also hurt reasoning; let the model think freely first and constrain only the final result.

::more Masking tokens distorts the distribution::

Masking invalid tokens at each step guarantees a valid text, but not that texts are drawn in the **right proportions**: the model may walk into a corner and be forced to write an ending it finds very unlikely. **SMC steering** ([Lew 2023](https://arxiv.org/abs/2306.03081)) fixes this by generating many copies in parallel ("particles"). After each step, copies that kept much probability through the mask are duplicated, and copies that were forced are dropped.

::code 5::

Both give 100% valid texts, but only SMC comes close to the correct conditional distribution. The price is running many copies at once. The same idea works with soft constraints (a style score, a reward model).

::end::

## Why does $T=0$ still give different answers?

Floating-point addition **depends on order**: $(a+b)+c\ne a+(b+c)$ in the last digits. On a server, the number of simultaneous users sets the batch size; the batch size sets how matrix multiplication splits its work and the order of additions. So your answer depends on **the server's load**, even though each operation is deterministic. When the top two tokens have nearly equal scores, this tiny error flips the choice, and every later token follows a different path.

[Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025) asked Qwen3-235B the same question 1,000 times at $T=0$ and got **80 different answers**. All 1,000 were identical for the first 102 tokens, then split at token 103.

::code 6::

::play ndet::

**The fix**: use **batch-invariant** kernels that always add in one fixed order; vLLM has the `VLLM_BATCH_INVARIANT=1` variable, at some cost in speed. It is worth it for debugging, for regression tests, and above all in RL: if the sampler and the trainer compute different probabilities, "on-policy" training is already off-policy.

## Recommendations

- Extraction, classification: $T=0$.
- Chat: $T\approx0.7$–1, top-p 0.9–0.95 or min-p 0.05–0.1.
- Reasoning models: follow the publisher (often $T=0.6$–1); greedy tends to cause endless loops.
- $T=0$ may still not be reproducible: different batching changes the order of floating-point additions.

```quiz
Q: Why does top-p adapt better than top-k?
A: The number of tokens kept follows the sharpness of the distribution: few when certain, many when unsure.
Q: With min-p=0.1 and $p_{max}=0.5$, which tokens stay?
A: Every token with probability at least 0.05.
Q: Why is beam search bland for open-ended text?
A: The most probable sequence tends to be generic and repetitive; human text has fluctuating surprise.
Q: What does constrained decoding guarantee, and what not?
A: It guarantees valid syntax. It does not guarantee that the values are right.
```
