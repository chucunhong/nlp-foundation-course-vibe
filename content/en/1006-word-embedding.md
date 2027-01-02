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

::math::
**Meaning.** The first term **pulls** a real pair together; the sum **pushes** $k$ made-up pairs apart. $v_w$ is the vector of the middle word and $u_c$ that of a neighbour; the product $u^\top v$ is large when they point the same way; $\sigma$ turns it into the probability that "this pair is real".

**Why.** For a real pair we want $\sigma$ near 1. For a fake pair we want $\sigma$ near 0, that is $\sigma(-x)=1-\sigma(x)$ near 1. Both take the same form: $-\log$ of what we want, with less penalty the closer it gets to 1.

**Example.** A real pair with product 2: $\sigma(2)=0.88$, penalty 0.13. A fake pair with product $-1$: $\sigma(1)=0.73$, penalty 0.31. If the fake pair had product $+1$, the penalty would be 1.31: the model is forced to push it away.
::endmath::

The exponent $3/4$ gives rare words a slightly better chance. Another way around the full softmax is **hierarchical softmax** (walk down a binary tree, $O(\log V)$ steps).

::code 2::

**Worth remembering:** Levy and Goldberg (2014) showed that skip-gram with negative sampling implicitly factorizes the matrix $\text{PMI}(w,c)-\log k$. "Counting" and "predicting" are two roads to the same place.

## GloVe and fastText

**GloVe** fits log counts directly: $\sum_{ij}f(X_{ij})(w_i^\top\tilde w_j+b_i+\tilde b_j-\log X_{ij})^2$. The weight $f$ is capped so very common pairs do not dominate.

::math::
**Meaning.** $X_{ij}$ counts how often word $j$ appears near word $i$. We look for vectors whose dot product, plus each word's own popularity ($b$), equals the $\log$ of the count. The bracket is what is still wrong.

**Why.** The $\log$ is there because counts range from 1 to millions, and because it turns a **ratio** of counts into a **difference** of vectors, which is why adding and subtracting meanings works. $f$ gives rare pairs little weight, since small counts are unreliable.

**Example.** A pair seen 100 times: $\log100=4.61$. The model gives $4+0.3+0.2=4.5$, off by $-0.11$, a penalty of about 0.011. With $f(x)=(x/100)^{0.75}$ (at most 1), a pair seen 10 times weighs only 0.18.
::endmath::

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
