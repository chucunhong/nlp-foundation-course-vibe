---
title: Probability, entropy, cross-entropy, perplexity, KL
---
Every language model, from n-gram counts to GPT, does one job: given some text, return **a probability distribution over the next token**. This lesson builds the vocabulary for saying whether that distribution is good.

## Intuition: measuring surprise

An event with probability $p$ carries $-\log_2 p$ bits of surprise. A certain event ($p=1$) carries 0 bits. An event with $p=1/8$ carries 3 bits, exactly the number of yes/no questions needed to find it among 8 equal options.

**Entropy** is the average surprise when events really come from $p$:

$$H(p) = -\sum_x p(x)\log p(x)$$

**Cross-entropy** is the average surprise when data comes from $p$ but you predict with $q$:

$$H(p,q) = -\sum_x p(x)\log q(x)$$

**KL divergence** is the extra surprise you pay for using the wrong distribution:

$$D_{KL}(p\|q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = H(p,q) - H(p) \ge 0$$

## Worked example

After "the cat chases the", the true data is $p=(\text{mouse}: 0.5,\ \text{dog}: 0.25,\ \text{bird}: 0.25)$.

- $H(p) = 0.5\cdot1 + 0.25\cdot2 + 0.25\cdot2 = 1.5$ bits.
- A model guessing uniformly, $q=(1/3,1/3,1/3)$: $H(p,q)=\log_2 3 \approx 1.585$ bits.
- $D_{KL}(p\|q) \approx 0.085$ bits. That is the price of guessing uniformly.

::code 1::

The last two KL values differ: KL is **not symmetric**. The direction decides how many training methods behave:

| Direction | Name | Heavy penalty when | Consequence |
|---|---|---|---|
| $D_{KL}(p\|q)$ | forward | $q\approx0$ where $p>0$ | $q$ covers every mode of $p$, even if it spreads too wide |
| $D_{KL}(q\|p)$ | reverse | $q>0$ where $p\approx0$ | $q$ shrinks onto a few modes and avoids saying what $p$ would not |

Classic distillation uses forward KL. MiniLLM, on-policy distillation and the penalty term in RLHF use reverse KL.

## Softmax: from scores to probabilities

A network outputs **logits** $z_i$, which can be any real numbers. Softmax turns them into a distribution:

$$p_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$$

$T$ is the temperature. $T\to0$ picks the largest logit, $T\to\infty$ gives a uniform distribution. Adding a constant to every logit changes nothing, so implementations subtract the maximum to avoid overflow.

::play sampling::

## The language-model loss

In training, $p$ puts all its mass on the correct token, so cross-entropy reduces to $-\log q(\text{correct token})$. Average that over $N$ tokens and exponentiate to get **perplexity**:

$$\text{PPL} = \exp\Big(-\frac1N\sum_{t=1}^N \ln q(x_t\mid x_{<t})\Big)$$

Read it as: on average, how many equally likely options is the model hesitating between? PPL = 20 is as hard as rolling a 20-sided die.

::code 2::

> **Sanity check:** the loss at initialization must be close to $\ln V$. A large gap means a bug in the model or the data. For GPT-2's vocabulary of 50,257 the number is 10.82.

> **Pitfall:** never compare perplexity across models with different tokenizers, because "one token" is a different unit in each. Convert to **bits-per-byte**: total loss in bits divided by total UTF-8 bytes.

## Variants and relatives

- **Jensen–Shannon**: $\frac12D_{KL}(p\|m)+\frac12D_{KL}(q\|m)$ with $m=\frac{p+q}2$. Symmetric and bounded.
- **Mutual information**: $I(X;Y)=D_{KL}(p(x,y)\|p(x)p(y))$. How much knowing $Y$ reduces surprise about $X$. **PMI** is its value at one specific pair, used in [[word-embedding]].
- **Label smoothing**: replace 0/1 labels with $1-\epsilon$ and $\epsilon/V$ so the model is less overconfident.
- **Focal loss**: multiply by $(1-q)^\gamma$ to pay less attention to easy examples.
- **Rényi, total variation, Wasserstein**: other ways to measure distance between distributions.

## Estimating parameters: MLE and MAP

**MLE** picks the parameters that make the data most probable. That is the same as minimizing cross-entropy, so "training an LLM" is MLE. **MAP** also multiplies in a prior over parameters; a Gaussian prior gives L2 weight decay.

```quiz
Q: Why does minimizing the cross-entropy $H(p,q)$ over $q$ also minimize $D_{KL}(p\|q)$?
A: Because $H(p,q)=H(p)+D_{KL}(p\|q)$ and $H(p)$ does not depend on $q$.
Q: A model with a 32,000-token vocabulary has loss 10.4 at initialization. Should you worry?
A: No. $\ln 32000\approx10.37$, exactly the level of a uniform guess.
Q: What does reverse KL $D_{KL}(q\|p)$ push $q$ to do?
A: Shrink onto a few modes of $p$ (mode-seeking), because putting mass where $p$ is near 0 is punished heavily.
Q: Why not compare perplexity across tokenizers? What should you use instead?
A: It averages per token, and each tokenizer produces a different number of tokens. Use bits-per-byte.
```
