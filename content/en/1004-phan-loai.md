---
title: Text classification: Naive Bayes, logistic regression, SVM, TextCNN
---
Spam filtering, sentiment, topic tagging. These models are small, fast and explainable, and they are the yardstick for deciding whether an LLM is worth its price.

## Naive Bayes: turn the question around

We want $P(\text{class}\mid\text{text})$. Bayes gives $P(c\mid d)\propto P(c)\prod_{w\in d}P(w\mid c)$. The "naive" part is treating words as independent given the class. The assumption is false, but the **ranking** of classes is often still right.

**By hand.** Spam: "trúng thưởng lớn" (win big prize), "trúng xe" (win car). Ham: "họp lớp lớn" (big class reunion). The vocabulary has 6 words. With Laplace smoothing (+1): $P(\text{trúng}\mid\text{spam})=\frac{2+1}{5+6}=\frac3{11}$, $P(\text{trúng}\mid\text{ham})=\frac{0+1}{3+6}=\frac19$. Without the +1, a single unseen word would drag the whole product to 0.

::code 1::

::play bayes::

## Logistic regression: learn the weights directly

$P(y=1\mid x)=\sigma(w\cdot x+b)$. It does not assume independence: two words that always appear together share the weight instead of being counted twice. The multi-class version is softmax regression, which is also **the last layer of every LLM**.

::math::
**Meaning.** Each word has a weight in $w$: positive points to spam, negative to normal mail. Add the points of the words present, add a base level $b$, and $\sigma$ turns the total into a probability.

**Why.** The total can be any number, while a probability must lie between 0 and 1. $\sigma$ does exactly that conversion and treats a score of 0 as "no idea", 50%.

**Example.** "win" $+2$, "meeting" $-3$, $b=0.5$. A mail with both: $2-3+0.5=-0.5$, $\sigma(-0.5)=0.38$: leaning to normal. Only "win": $\sigma(2.5)=0.92$.
::endmath::

Naive Bayes is **generative** (learns $P(x,y)$); logistic regression is **discriminative** (learns $P(y\mid x)$). With little data the generative model often improves faster; with plenty, the discriminative one wins.

## SVM: the widest margin

Find the hyperplane farthest from both classes, using the hinge loss $\max(0,1-y\,(w\cdot x+b))$. Examples that are correct and far enough away contribute no gradient. TF-IDF + a linear SVM is a very strong baseline for long documents.

::code 2::

## Splitting data: do not show the exam in advance

Before trusting any number, split the data into three:

| Part | Used for | Like |
|---|---|---|
| **Train** (about 80%) | learning weights | homework |
| **Validation** (10%) | choosing the model, hyperparameters, when to stop | a mock exam |
| **Test** (10%) | measuring **once** at the end | the real exam |

- **Underfitting**: even the training score is low. Use a stronger model or train longer.
- **Overfitting**: training high, validation low. Get more data, regularize, stop earlier.

With little data use **k-fold**: cut it into $k$ parts, let each part be the exam once, and average. The most common mistake is a **leak**: doing something that looks at labels on *all* the data and splitting only afterwards. Below the labels are random, so there is nothing to learn:

::code 3::

Choosing features before splitting gives about 91% on **meaningless** data. Done properly it falls back to around 50%, which is guessing. Text has two leaks of its own: near-duplicates on both sides ([[tien-xu-ly]]), and one author or one chat cut in half. Split **by source**, and if you predict the future, split **by time**.

## From hand-made features to learned ones

- **fastText** (2016): average word and n-gram embeddings, then classify linearly. Trains in seconds on a CPU.
- **TextCNN** (2014): convolution filters 3, 4 and 5 words wide, then max over time. Each filter is a phrase detector.
- **DAN, LSTM, HAN**: averaged embeddings; sequential reading; attention over words, then sentences.
- **BERT + a linear layer** on `[CLS]`: the standard since 2018; see [[ho-model]].
- **SetFit**: fine-tunes sentence embeddings on contrastive pairs; a few examples per class suffice.
- **Zero-shot LLM**: just describe the labels in the prompt. Convenient, but many times more expensive at volume.

> **Pitfall:** with a 99/1 class split, always guessing the majority is 99% accurate. Read about precision, recall and F1 in [[do-do-phan-loai]].

```quiz
Q: What problem does Laplace smoothing solve?
A: A word never seen with a class would get probability 0 and zero out the whole product. Adding 1 to every count avoids that.
Q: Why sum logs instead of multiplying probabilities?
A: Multiplying many small numbers underflows to 0; logs turn the product into a sum and keep the ranking.
Q: How do generative and discriminative models differ?
A: Generative models learn $P(x,y)$ (Naive Bayes, HMM); discriminative ones learn $P(y\mid x)$ directly (logistic regression, CRF).
Q: Which examples have zero gradient under hinge loss?
A: Those with $y(w\cdot x+b)\ge1$: on the right side and outside the margin.
```
