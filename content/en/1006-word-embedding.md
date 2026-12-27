---
title: Word embeddings: PMI, LSA, word2vec, GloVe, fastText
---
"You shall know a word by the company it keeps" (Firth, 1957). This distributional hypothesis underlies every embedding: words that occur in similar contexts have similar meanings.

## From one-hot to dense vectors

The one-hot vectors for "cat" and "dog" are perpendicular, so the machine cannot tell they are related. We want vectors of a few hundred dimensions whose angles reflect closeness in meaning.

## Counting: co-occurrence, PMI, SVD

1. Count $X_{ij}$: how often word $j$ appears within $\pm k$ words of word $i$.
2. Raw counts are dominated by common words, so convert to **PMI**: $\log\frac{P(i,j)}{P(i)P(j)}$, how much more often two words co-occur than chance predicts. Keep the positive part (**PPMI**).
3. Use SVD to keep the top $d$ dimensions. SVD on a word–document matrix is **LSA** (1990).

The toy corpus below is Vietnamese: *mèo* = cat, *chó* = dog, *vua* = king, *nữ hoàng* = queen.

::code 1::

## word2vec: turn counting into predicting

- **Skip-gram**: given the centre word, predict its neighbours. Good for rare words.
- **CBOW**: given the neighbours, predict the centre word. Faster.

A softmax over the whole vocabulary is too expensive. **Negative sampling** turns it into binary classification: a real pair $(w,c)$ gets label 1, and $k$ made-up pairs get label 0:

$$\mathcal L=-\log\sigma(u_c^\top v_w)-\sum_{i=1}^k\log\sigma(-u_{n_i}^\top v_w),\quad n_i\sim \text{freq}^{3/4}$$

The exponent $3/4$ gives rare words a slightly better chance. Another way around the full softmax is **hierarchical softmax** (walk down a binary tree, $O(\log V)$ steps).

::code 2::

**Worth remembering:** Levy and Goldberg (2014) showed that skip-gram with negative sampling implicitly factorizes the matrix $\text{PMI}(w,c)-\log k$. "Counting" and "predicting" are two roads to the same place.

## GloVe and fastText

**GloVe** fits log counts directly: $\sum_{ij}f(X_{ij})(w_i^\top\tilde w_j+b_i+\tilde b_j-\log X_{ij})^2$. The weight $f$ is capped so very common pairs do not dominate.

**fastText** represents a word as the sum of its character n-gram vectors. Unknown or misspelled words still get a vector.

## Arithmetic on meaning

$\vec{king}-\vec{man}+\vec{woman}\approx\vec{queen}$. This works when a vector difference encodes a consistent relation. Do not oversell it: the standard test excludes the input words from the answers, otherwise the answer is often just "king".

::play embed::

## The limit that led to contextual models

Each word has only **one** vector, so "bank" (river) and "bank" (money) share a point. **ELMo** (2018) used the hidden states of a bidirectional LSTM as context-dependent embeddings; BERT continued the idea with a Transformer ([[ho-model]]). Sentence-level embeddings are covered in [[dense-retrieval]].

> **Pitfall:** embeddings also absorb the biases in the data (occupations and gender, for example). WEAT is a common way to measure this.

```quiz
Q: Why use PMI instead of raw counts?
A: Raw counts are dominated by common words such as "the" and "of". PMI compares against co-occurring by chance.
Q: What does negative sampling replace the softmax with?
A: Binary classification: tell real word–context pairs apart from a few random ones.
Q: How is skip-gram with negative sampling related to matrix factorization?
A: At the optimum $u_c^\top v_w=\text{PMI}(w,c)-\log k$, so it implicitly factorizes a shifted PMI matrix.
Q: Why can fastText handle unseen words?
A: A word vector is the sum of character n-gram vectors, and those n-grams were seen in other words.
```
