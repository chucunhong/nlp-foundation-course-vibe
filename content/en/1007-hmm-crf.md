---
title: Sequence labelling: HMM, Viterbi, CRF
---
Part-of-speech tagging, named entity recognition (NER), word segmentation: each token needs a label, and labels depend on their neighbours. This lesson teaches dynamic programming over sequences, which returns in CTC, Unigram tokenization and beam search.

## BIO labels

Turn "find spans" into "label each word": **B** begin, **I** inside, **O** outside.

`Nguyễn/B-PER Trãi/I-PER sinh/O ở/O Hà/B-LOC Nội/I-LOC` (Nguyễn Trãi was born in Hà Nội)

There are constraints: `I-LOC` cannot directly follow `B-PER`. Labelling each word independently can violate them; a sequence model will not.

## HMM: hidden labels generate words

$$P(x,y)=\prod_t \underbrace{P(y_t\mid y_{t-1})}_{\text{transition}}\;\underbrace{P(x_t\mid y_t)}_{\text{emission}}$$

::math::
**Meaning.** $x$ are the visible words and $y$ the hidden labels. The probability of the sentence is a product ($\prod$) over words: does this label fit after the previous one, and does this label fit this word?

**Why.** Two assumptions simplify things: a label depends only on the one before, and a word only on its own label. Two small count tables are enough, instead of one table for every sentence.

**Example.** "New York" with labels B, I: starting with B 0.2; B produces "New" 0.1; B to I 0.6; I produces "York" 0.3. Product: $0.2\cdot0.1\cdot0.6\cdot0.3=0.0036$. A small number is fine, since we only compare label sequences.
::endmath::

Both tables can be counted from labelled data. Three classic questions:

| Question | Algorithm |
|---|---|
| Probability of the observed sequence? | Forward (sum over all paths) |
| Best label sequence? | **Viterbi** (max over all paths) |
| Learning without labels? | Baum–Welch (EM + forward–backward) |

## Viterbi

There are $K^T$ label sequences, but you only need to remember "the best path ending in label $k$ at time $t$":

$$\delta_t(k)=\max_{j}\ \delta_{t-1}(j)\,P(k\mid j)\,P(x_t\mid k)$$

::math::
**Meaning.** $\delta_t(k)$ is the score of the **best path** that reaches word $t$ and ends in label $k$. It must have passed through some label $j$ one step earlier; try them all and keep the highest.

**Why.** If the best path goes through $j$, its part up to $j$ must also be the best one; otherwise we could swap in something better. So each label needs to remember only one path.

**Example.** At "New": B has 0.02 and O has 0.01. Reaching "York" with label I: from B $0.02\cdot0.6\cdot0.3=0.0036$; from O 0, because O may not move to I. Keep the path through B.
::endmath::

The cost is $O(TK^2)$. Replace max with a sum and you get the forward algorithm.

::play viterbi::

::code 1::

## From HMM to CRF

An HMM must generate $x$, which makes overlapping features awkward: "is capitalized", "ends in -tion", "previous word is *Mr*".

- **MEMM** models $P(y_t\mid y_{t-1},x)$ and normalizes **at each step**. It suffers from **label bias**: states with few exits ignore the observation.
- **CRF** normalizes **over the whole sequence**, which removes label bias:

$$P(y\mid x)=\frac{\exp\left(\sum_t A_{y_{t-1},y_t}+\phi(x,t,y_t)\right)}{Z(x)}$$

::math::
**Meaning.** Top: add up the scores of label sequence $y$ and exponentiate. $A$ scores the label transitions, $\phi$ how well a label fits a word. $Z(x)$ is the sum over every possible label sequence.

**Why.** This is a **softmax over whole sequences** instead of single words. Sequences compete as a whole, so a hasty choice early on can be overturned by the rest of the sentence.

**Example.** Suppose there are only three label sequences with total scores 3, 2 and 0. $Z=e^3+e^2+e^0=28.5$. Probabilities: 71%, 26%, 3.5%.
::endmath::

$Z(x)$ sums over all label sequences and is computed with forward. The loss is $\log Z(x)-\text{score}(x,y^*)$. Train with forward, predict with Viterbi: exactly the two functions above.

::code 2::

**Two relatives.** *Maximum entropy* (MaxEnt) is NLP's old name for softmax regression: among all distributions that match the feature counts, choose the one that **assumes least**. The **structured perceptron** (Collins 2002) drops probabilities altogether: run Viterbi, and if the predicted sequence is wrong, add the features of the correct one and subtract those of the prediction. Very short, no $Z(x)$, and with averaged weights often close to a CRF.

::more The Brill tagger: learning rules you can read::

**Transformation-based learning** ([Brill 1995](https://aclanthology.org/J95-4004/)) uses no probabilities at prediction time. First give every word its most common tag. Then repeat: try every rule of the form "change tag X to Y if the previous word has tag Z", keep the one that fixes the most errors, apply it, and look for the next. The result is a short ordered list of rules that a person can read and edit. The idea that each step repairs what the previous one left wrong is also the idea of boosting ([[cay]]).

::end::

## What came later

- **BiLSTM-CRF** (2015): a network supplies the emission scores $\phi$, the CRF keeps the transitions. The NER standard for years.
- **BERT + softmax** is usually enough; a CRF adds little accuracy but guarantees valid labels.
- **Span-based models, GLiNER**: score whole spans instead of tokens; handle nested entities.
- **LLM + constrained decoding** ([[giai-ma]]): the same idea of forbidding invalid paths.
- NER is scored with **entity-level** F1: one wrong token makes the whole entity wrong ([[do-do-phan-loai]]).

```quiz
Q: Which operation separates Viterbi from forward?
A: Viterbi takes the max over previous states, forward takes the sum (log-sum-exp).
Q: What is label bias and how does a CRF avoid it?
A: MEMMs normalize at each step, so states with few exits ignore the observation. A CRF normalizes once over the whole sequence.
Q: How is the CRF loss computed?
A: $\log Z(x)$ (forward over all sequences) minus the score of the correct label sequence.
Q: Why does Viterbi need only $O(TK^2)$ when there are $K^T$ sequences?
A: The Markov property: only the best path into each state at each step matters; the more distant past has no effect.
```
