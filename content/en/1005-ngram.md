---
title: N-gram language models and smoothing
---
Before neural networks, a language model was **a table of counts**. It exposes two problems every later architecture had to solve: sparse data and short context.

## The chain rule and the Markov assumption

$P(x_1..x_n)=\prod_t P(x_t\mid x_1..x_{t-1})$ always holds, but long histories are almost never seen twice. The **Markov assumption** keeps only the last $n-1$ tokens:

$$P(x_t\mid x_{t-1})=\frac{\text{count}(x_{t-1},x_t)}{\text{count}(x_{t-1})}$$

## Worked example

Corpus: `<s> tôi ăn cơm </s>` (I eat rice), `<s> tôi ăn phở </s>` (I eat pho), `<s> bạn ăn cơm </s>` (you eat rice).

- $P(\text{tôi}\mid\text{<s>})=2/3$, $P(\text{ăn}\mid\text{tôi})=1$, $P(\text{cơm}\mid\text{ăn})=2/3$, $P(\text{</s>}\mid\text{cơm})=1$.
- $P(\text{tôi ăn cơm})=\frac23\cdot1\cdot\frac23\cdot1=\frac49$.
- "bạn ăn phở" never appeared but gets $\frac13\cdot1\cdot\frac13\cdot1=\frac19$: the model already generalizes.
- "tôi uống trà" (I drink tea): 0. Infinite perplexity. We need smoothing.

## Smoothing: take from the rich, give to the poor

| Method | Idea |
|---|---|
| Laplace (+1), +k | add to every count; takes away too much with a large vocabulary |
| Good–Turing | use the number of types seen once to estimate the mass of unseen events |
| Interpolation (Jelinek–Mercer) | mix trigram, bigram and unigram with weights |
| Backoff (Katz), Stupid backoff | use the long n-gram if it exists, otherwise fall back to a shorter one |
| **Kneser–Ney** | subtract a fixed $D$ and back off to a **continuation** probability |

**The clever part of Kneser–Ney.** "Francisco" is frequent, but almost only after "San". When backing off, do not ask "is this word common?" but "how many different words can it follow?":

$$P_{KN}(w\mid v)=\frac{\max(c(v,w)-D,0)}{c(v)}+\lambda(v)\,\frac{|\{v':c(v',w)>0\}|}{|\{(v',w'):c(v',w')>0\}|}$$

with $\lambda(v)=\frac{D}{c(v)}\,|\{w:c(v,w)>0\}|$ so that everything sums to 1.

::code 1::

::play ngram::

## Limits, and why neural networks were needed

- There are $V^n$ possible n-grams: with $V=50{,}000$, trigrams alone need $1.25\cdot10^{14}$ cells.
- No sharing: seeing "eat rice" says nothing about "eat pho", because to a count table the two words are unrelated.
- **Bengio 2003** (NNLM) fixed that: each word is a learned vector, and a network reads the history vectors to predict the next word. Similar words get nearby vectors, so knowledge transfers. This is GPT's direct ancestor.

## N-grams today

- **KenLM** is still used to filter data quality (high perplexity means junk) and to rescore speech recognition.
- **Cache**: a word that just appeared is likely to appear again, so mix in probabilities counted over the last few hundred words. The neural version (Grave 2016) compares the current hidden state with stored ones.
- **Infini-gram** counts arbitrary n-grams over trillions of tokens with suffix arrays.
- **Prompt lookup decoding** uses n-grams as drafts ([[speculative]]).
- DeepSeek's **Engram** and Qwen's n-gram embeddings bring n-gram tables back inside the LLM ([[moe]]).
- **Induction heads** in Transformers ([[giai-thich]]) are essentially an adaptive in-context n-gram.

```quiz
Q: What does a second-order Markov assumption say?
A: The next word depends only on the 2 words right before it (a trigram model).
Q: What does the continuation probability in Kneser–Ney measure?
A: How many different words $w$ has followed, divided by the number of bigram types, instead of $w$'s raw frequency.
Q: Why does Bengio's NNLM generalize better than a count table?
A: Similar words have nearby embeddings, so what is learned about one spreads to the other.
Q: An unsmoothed n-gram model meets a new bigram. What is the perplexity?
A: Infinite, because one probability is 0.
```
