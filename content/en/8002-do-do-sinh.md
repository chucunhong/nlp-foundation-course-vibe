---
title: Metrics for generated text: BLEU, ROUGE, BERTScore, pass@k
---
A sentence has countless correct phrasings, so every automatic metric here is an **approximation** of human opinion.

## Four generations

| Generation | Compares | Metrics |
|---|---|---|
| Surface overlap | n-grams, characters, edits | **BLEU**, NIST, METEOR, **ROUGE**, CIDEr, TER, **chrF** |
| Pretrained model as is | token embeddings; BARTScore uses the probability of generating the text | BERTScore, MoverScore, BARTScore |
| Learned from human scores | a regression model | BLEURT, **COMET**, xCOMET, MetricX |
| LLM-based | reads and grades | GEMBA, G-Eval: see [[llm-judge]] |

## BLEU

**Clipped** n-gram precision (a word cannot count more often than it appears in the reference), geometric mean over $n=1..4$, times a penalty for short output:

$$\text{BLEU}=\min\!\big(1,e^{1-r/c}\big)\cdot\exp\Big(\tfrac14\sum_{n=1}^4\log p_n\Big)$$

::math::
**Meaning.** $p_n$: of the $n$-word chunks the machine wrote, what share is in the reference? The $\exp$ of the average $\log$ is the **geometric mean** of the four numbers. The $\min$ part penalizes short output: $c$ is the machine's length, $r$ the reference's.

**Why.** A geometric mean demands quality at every chunk size: right words in the wrong order give a low $p_4$ that drags the score down. Short output must be penalized because a few safe words give a very high $p_n$ while losing the content.

**Example.** $p=(0.8,0.6,0.4,0.3)$: product 0.0576, fourth root 0.49. The machine wrote 18 words against 20: penalty $e^{1-20/18}=0.895$. BLEU $=0.49\cdot0.895=0.44$.
::endmath::

**By hand:** output "the the the the", reference "the cat is here": plain precision $4/4$; clipped $1/4$.

BLEU is a **corpus** metric; per-sentence use needs smoothing. Always use **sacreBLEU** and report the tokenization, or numbers are not comparable. Weaknesses: no synonyms, all words weigh the same, poor correlation among high-quality systems.

## ROUGE and chrF

- **ROUGE-N**: n-gram recall (does the summary cover the reference?). **ROUGE-L**: longest common subsequence.
- **chrF**: F-score over **character** n-grams; good for morphologically rich languages, no word segmentation needed.

::play bleu::

::code 1::

The sentence with the **opposite meaning** ("rejected") scores above the correct paraphrase. Remember this table whenever you see a BLEU score.

## BERTScore

Match each token to its most similar counterpart by cosine of contextual embeddings: output→reference gives precision, the reverse gives recall, then F1. The same idea as MaxSim ([[dense-retrieval]]). Still weak on negation and numbers.

## Question answering and maths

**Exact match** and **token F1** (SQuAD) after normalization. For maths compare **values**, not strings: `1/2`, `0.5` and `\frac12` are all right. A faulty answer extractor can shift scores by several percent.

## Code: pass@k

Run the tests. From $n$ samples of which $c$ pass, the **unbiased** estimate of the chance that at least one of $k$ samples is right:

$$\text{pass@}k=1-\binom{n-c}{k}\Big/\binom nk$$

::math::
**Meaning.** $\binom nk$ counts the ways to choose $k$ samples out of $n$. $\binom{n-c}{k}$ counts the choices with **only wrong samples**. The fraction is the chance of picking all wrong; 1 minus it means "at least one is right".

**Why.** Counting "none is right" is far easier than counting every way to have 1, 2, 3… right ones. Choosing without repetition from the samples we have makes the average equal the true value.

**Example.** Generate 10 programs, 1 of them right, and ask for pass@5: $1-\binom95/\binom{10}5=1-126/252=0.5$. It makes sense: the single right one has an even chance of being among the 5 chosen.
::endmath::

**By hand:** $n=5,c=2,k=2$: $1-\binom32/\binom52=1-3/10=0.7$. The naive $1-(1-0.4)^2=0.64$ is biased low.

::code 2::

pass@k measures **capability**; $\text{pass}^k$ (right all $k$ times) measures **reliability**.

## Factuality and diversity

- **FActScore**: split into atomic claims and report the share supported by a source. SAFE: verify by searching.
- **QA/NLI**: QAGS, SummaC, AlignScore: can the summary be inferred from the source?
- **Diversity**: distinct-n, self-BLEU, **MAUVE** (compares two text distributions).
- **Perplexity**: comparable only with the same tokenizer and data ([[ngram]]); use bits-per-byte across tokenizers.

## Human judges

Still the standard. Machine translation uses **MQM** (mark each error with a severity) and ESA. Pairwise comparison is steadier than 1–5 ratings. Report agreement and the number of judges.

```quiz
Q: What is clipping for in BLEU?
A: So that a repeated word is not counted more times than it occurs in the reference.
Q: Why is sacreBLEU needed?
A: BLEU depends on tokenization and normalization; sacreBLEU fixes them so papers can be compared.
Q: How does pass@k differ from $\text{pass}^k$?
A: pass@k means at least one of k tries is right; pass^k means all k tries are right.
Q: Why not compare perplexity across tokenizers?
A: Perplexity is per token, and tokens differ in length between models. Use bits-per-byte.
```
