---
title: Statistical machine translation, IBM Model 1 and EM
---
Machine translation gave birth to many of NLP's big ideas: BLEU, attention, BPE for neural networks, and the Transformer itself. This lesson looks at word alignment, which came 20 years before attention.

## The noisy channel

To translate source sentence $f$ into $e$, choose $\arg\max_e P(f\mid e)\,P(e)$. $P(e)$ is a language model (is it fluent?), $P(f\mid e)$ is a translation model (is it faithful?). The two are learned separately from different data.

## Chicken and egg

If you knew which word translates which (the **alignment**), counting would give translation probabilities $t(f\mid e)$. If you knew $t(f\mid e)$, you could infer the alignment. We know neither. **EM** solves this by iterating:

- **E**: with the current $t$, compute what share of each source word "belongs" to each target word: $\frac{t(f_j\mid e_i)}{\sum_{i'}t(f_j\mid e_{i'})}$.
- **M**: treat those shares as counts and re-estimate $t$.

::code 1::

::play em::

"mèo" and "cat" co-occur in two pairs, so they attract each other; "con" (a classifier) is pushed towards "the". Nobody supplied an alignment.

Look at the fraction in the E-step: it is a **normalization over the other sentence's words**, that is, soft attention. Bahdanau 2014 replaced the table $t$ with a learned network ([[seq2seq]]).

## What followed

| System | Main idea |
|---|---|
| IBM Models 2–5, HMM alignment | add position, fertility and reordering |
| Phrase-based (Moses) | translate phrases; combine features log-linearly, tune weights with MERT |
| Hierarchical, syntax-based | phrases with gaps, use of trees |
| NMT (2014–) | one seq2seq network replaces everything |
| Back-translation | translate monolingual data backwards to create synthetic pairs |
| Multilingual MT (M2M-100, NLLB) | one model for 100–200 languages |
| LLMs | translate with whole-document context and in a requested style |

**EM** also appears in: unsupervised HMMs (Baum–Welch), Gaussian mixtures, pLSA, and Unigram tokenizer training.

::more Before statistics: rules and examples::

- **Rule-based** (RBMT): dictionaries and rules written by experts. There are three levels: translate word by word and reorder; **transfer** the source syntax tree into a target tree; or go through an **interlingua** that holds only meaning. The deeper the level, the fewer rules each language pair needs, but the harder the analysis. Still used for some closely related languages or very scarce data (Apertium).
- **Example-based** (EBMT, Nagao 1984): find the most similar sentence already translated and replace the part that differs. Putting a few similar translations into an LLM prompt is the same idea.
- **Translation memory**: a store of translated sentences that translators search with fuzzy matching ([[tien-xu-ly]]). It is still an everyday tool of the profession.

::end::

::more Two questions of 2026::

**Two questions of 2026**

- *How many languages can we translate?* **Omnilingual MT** ([Meta 2026](https://arxiv.org/abs/2603.16309)) covers more than 1,600 of the world's roughly 7,000 languages. Two findings to remember: specialized 1–8B translation models match or beat a 70B LLM; and **understanding** a rare language is far easier than **writing** it.
- *Who is the translation for?* A sentence has many correct translations, depending on the reader and the purpose. [Merx 2026](https://arxiv.org/abs/2606.03259) tested 50 languages: stating the purpose in the prompt helped more than giving examples. Yet traditional metrics often **penalize** a translation adapted to its reader, because it differs from the reference.

::end::

```quiz
Q: What do the two parts of the noisy-channel model handle?
A: $P(e)$ handles fluency, $P(f\mid e)$ handles faithfulness.
Q: Which chicken-and-egg problem does EM solve in IBM Model 1?
A: Alignments give translation probabilities and vice versa; EM alternates between soft alignments and updated probabilities.
Q: What does the E-step of IBM Model 1 resemble in neural networks?
A: Attention: non-negative weights that sum to 1 over the words of the other sentence.
Q: What is back-translation for?
A: Creating synthetic parallel data from target-side monolingual text, useful when real pairs are scarce.
```
