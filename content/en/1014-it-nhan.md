---
title: Few labels: transfer, active learning, weak supervision, augmentation
---
Raw data is plentiful, labels are expensive. Before LLMs, most practical NLP work revolved around that sentence. It still does, except that an LLM is now one more **annotator**.

## A map of the options

| You have | Approach | Example |
|---|---|---|
| a model trained on something else | **transfer learning**: fine-tune | ULMFiT, BERT |
| several related tasks | **multi-task learning**: shared body, separate heads | MT-DNN, T5 |
| annotators and a small budget | **active learning**: choose what to ask | uncertainty, BADGE |
| rules, dictionaries, tricks | **weak supervision**: combine noisy sources | Snorkel |
| lots of unlabeled data | **semi-supervised**: pseudo-labels, consistency | self-training, UDA |
| a few dozen examples | **few-shot**: SetFit, PET, prompting an LLM | |
| few examples, want more | **data augmentation** | back-translation, EDA, LLM rewriting |

## Active learning

Each round: train → pick the examples the model is **least sure** about → ask a human → repeat. Uncertainty is $1-\max p$, the gap between the top two classes, or entropy.

::code 1::

::play active::

> **Pitfall:** here the data is clean and the model family is right, so active learning wins nicely. In practice the "most uncertain" examples are often **errors or outliers**, and the selected set is biased: never use it as a test set. Draw a random test set first.

## Weak supervision

Write many **labeling functions** (contains "refund" → complaint; dictionaries; old models), each allowed to **abstain**. Which one deserves trust? The neat part is that no true labels are needed: if the functions are **independent given the label**, how much they **agree with each other** already reveals their accuracy. With votes $\lambda_i\in\{\pm1\}$ and $a_i=E[\lambda_iY]$:

$$E[\lambda_i\lambda_j]=a_ia_j\quad\Rightarrow\quad |a_1|=\sqrt{\frac{E[\lambda_1\lambda_2]\,E[\lambda_1\lambda_3]}{E[\lambda_2\lambda_3]}}$$

::math::
**Meaning.** $\lambda_i$ is the vote $+1$ or $-1$ of function $i$. $E[\lambda_i\lambda_j]$ measures how often two functions agree. $a_i$ is how well function $i$ matches **the truth**, which we cannot see.

**Why.** Two functions resemble each other only through the truth, so their agreement is the product $a_ia_j$. Three pairs give three equations: multiply the two containing $a_1$, divide by the one without it, and $a_1^2$ remains.

**Example.** Measured agreements are 0.48, 0.40 and 0.30. $a_1=\sqrt{0.48\cdot0.40/0.30}=\sqrt{0.64}=0.8$, so function 1 is right $(1+0.8)/2=90\%$ of the time. We learned this without a single true label.
::endmath::

Then vote with weights $\log\frac{p_i}{1-p_i}$ where $p_i=(1+a_i)/2$, exactly as in Naive Bayes.

::code 2::

The plain majority **loses** to the best single function, because four weak ones outvote it. With weights, combining beats the best function, but only slightly: weak sources add little. If one source is far stronger (try 0.90), combining merely ties. Treat an LLM as a labeling function too: fast, fairly accurate, but **systematically** wrong; three prompts to the same model are not three independent sources.

## Semi-supervised learning

- **Self-training**: the model pseudo-labels examples it is confident about and keeps learning. Risk: confirming its own mistakes. Mitigate with a high threshold and noise on the student (Noisy Student).
- **Consistency**: an original and its paraphrase must give the same distribution (**UDA**): add $\mathrm{KL}(p(x)\,\|\,p(\tilde x))$ on unlabeled data.
- **Pretraining** is semi-supervised learning at the largest scale.

## Data augmentation

EDA (synonym replacement, insertion, swap, deletion), **back-translation**, mixing (mixup), LLM rewriting. The label must survive: deleting "not" flips the meaning. The gain is large with a few hundred examples and nearly vanishes for a pretrained model with a few thousand.

::more Learning to learn (meta-learning)::

Before LLMs, few-shot learning was approached by **practising on many small tasks**: each episode is a new problem with a few classes and a few examples of each, followed by questions on new items. Three families:

| Family | Idea | Examples |
|---|---|---|
| **Metric**-based | learn a space where the same class sits together; a class = the mean of its examples | Matching Networks (2016), **Prototypical Networks** (2017) |
| **Optimization**-based | learn a starting point from which a few gradient steps suffice | **MAML** (2017), Reptile (2018) |
| **Model**-based | a network with memory reads the whole example set and answers | MANN (2016) |

MAML optimizes the loss **after** adaptation: $\min_\theta\sum_{\tau}\mathcal L_\tau\big(\theta-\alpha\nabla\mathcal L_\tau(\theta)\big)$. The derivative passes through the inner gradient step, so it needs second derivatives; first-order versions (FOMAML, Reptile) drop them with nearly the same results.

::math::
**Meaning.** $\tau$ is one small task. Inside the brackets are the weights **after** learning that task for one step of size $\alpha$. We look for a starting point $\theta$ from which one step makes every task go well.

**Why.** Optimizing the loss before learning gives a bland average. Optimizing the loss after learning finds a place from which **every task is easy to reach**, exactly what is needed with a few examples.

**Example.** Two tasks have best answers 2 and 6, the loss is squared distance, and $\alpha=0.25$ makes one step cover half the way. From $\theta=4$: reach 3 and 5, total loss $1+1=2$. From $\theta=2$: reach 2 and 4, total $0+4=4$. The start at 4 is better.
::endmath::

::code 3::

The test classes have **never been seen**; what transfers is the *space*, not the classes. In-context learning ([[prompt]]) descends from the third family: pretraining covers countless small tasks hidden in text, so the model reads the examples and simply does the job, with no gradient. Overview: [Lilian Weng](https://lilianweng.github.io/posts/2018-11-30-meta-learning/).

::end::

## Few-shot before and after LLMs

**PET** turns classification into filling a blank ("This movie is [MASK]"). **SetFit** tunes a sentence encoder on same-class/different-class pairs and works with 8 examples per class. **MAML** learns a starting point that adapts easily. Today's practice: prompt an LLM for a baseline → let it label → humans review hard cases → **distill** into a small model ([[chung-cat]]).

```quiz
Q: How does active learning differ from random sampling, and what is the main risk?
A: It requests labels for the examples the model is least sure about. The risk is picking noisy examples and building a biased dataset.
Q: How can labeling-function accuracy be estimated without true labels?
A: From how often the functions agree with each other, assuming they are independent given the true label.
Q: Why can a plain majority vote lose to the best source?
A: Many weak sources outvote the strong one; weights based on the log-odds of accuracy are needed.
Q: Are three different prompts to one LLM three independent annotators?
A: No. They make the same mistakes, so high agreement does not prove correctness.
```
