---
title: Reading mathematical notation: an alphabet for the whole course
---
A formula is a sentence in shorthand. Not understanding one rarely means being bad at maths; usually nobody has explained **how to read it**. This lesson teaches exactly the symbols used in the course. There is no need to memorize them: read once, then come back to look things up.

## Three questions for every formula

1. **Meaning:** what quantity is on the left, and what does each letter stand for?
2. **Why:** why multiply rather than add, why is there a $\log$, why divide?
3. **Example:** put in a few small numbers. What comes out? If one number grows, does the result rise or fall?

From here on, every large formula has a box called **Understanding the formula** that answers exactly these three.

## Adding up and multiplying up

| Written | Read | Example |
|---|---|---|
| $\sum_i x_i$ | add up all the $x_i$ | $x=(2,3,5)$ gives $10$ |
| $\prod_i x_i$ | multiply all the $x_i$ | $(2,3,5)$ gives $30$ |
| $\frac1n\sum_i x_i$ or $\bar x$ | the ordinary average | $10/3\approx3.33$ |
| $\mathbb E[x]$ or $E[x]$ | an average weighted by probability | win 10 with probability 0.2: $E=2$ |
| $\max_i x_i$ | the largest number | $5$ |
| $\arg\max_i x_i$ | **where** the largest number is | position 3 |

The small text underneath ($i$, $t$, $x\in V$) only says "run over which ones". It is a `for` loop.

::code 1::

## Exponential and logarithm: each undoes the other

$e^x$ turns any number into a **positive** one; raising $x$ by 1 multiplies the result by $e\approx2.718$. The $\log$ goes the other way and asks "to which power?". For example $\log_2 8=3$ because $2^3=8$. $\ln$ is the $\log$ with base $e$; in this course a $\log$ without a base usually means $\ln$, and when we speak of "bits" it is $\log_2$.

The most important property of $\log$:

$$\log(a\cdot b)=\log a+\log b$$

::math::
**Meaning.** The logarithm of a **product** is the **sum** of the logarithms.

**Why.** Exponents add when you multiply: $2^3\cdot2^2=2^{3+2}$. The $\log$ reads off the exponent, so it adds as well.

**Example.** $\log_2(8\cdot4)=\log_2 32=5$, and $\log_2 8+\log_2 4=3+2=5$. The real benefit: the probability of a 100-word sentence is a product of 100 small numbers, around $10^{-200}$, which a computer using 32-bit numbers rounds to 0. Adding 100 logarithms gives only about $-460$, which is easy to handle.
::endmath::

::code 2::

The product has become 0 although the true probability is not 0. That is why almost every loss in the course contains a $\log$.

## Probability

- $P(A)$: the probability that $A$ happens, from 0 to 1.
- $P(A\mid B)$: the probability of $A$ **once we know** $B$. If it rains on 6 of 10 cloudy days, $P(\text{rain}\mid\text{cloudy})=0.6$.
- $x\sim p$: $x$ is **drawn at random** from the distribution $p$.
- $\propto$: "proportional to". $P\propto(2,3,5)$ means divide by the total 10, giving $0.2,0.3,0.5$.
- A hat on top, $\hat y$: an **estimated** or **predicted** value, as opposed to the true $y$.

## Vectors and matrices

A **vector** is a list of numbers, such as $q=(1,2)$. A **matrix** is a table of numbers.

The **dot product** multiplies pair by pair and adds up, measuring whether two vectors point the same way:

$$q\cdot k=\sum_i q_ik_i$$

::math::
**Meaning.** Two lists of equal length: multiply first by first, second by second, and add everything. Also written $q^\top k$.

**Why.** Two numbers of the same sign have a positive product, opposite signs a negative one. Vectors that agree in many places collect a large total, so the number measures how well they match.

**Example.** $q=(1,2)$, $k=(3,1)$: $1\cdot3+2\cdot1=5$, a good match. $k=(-3,-1)$: $-5$, the opposite. $k=(2,-1)$: $0$, unrelated.
::endmath::

| Written | Read |
|---|---|
| $A^\top$ | turn the table: rows become columns |
| $AB$ | dot product of each row of $A$ with each column of $B$ |
| $A\in\mathbb R^{3\times2}$ | a table of real numbers with 3 rows and 2 columns |
| $a\odot b$ | multiply **cell by cell**, without adding |
| $\lVert x\rVert$ | the length of a vector: root of the sum of squares |
| $I$ | the identity matrix: multiplying by it changes nothing |

::code 3::

A handy check: to multiply $(3\times\mathbf2)$ by $(\mathbf2\times3)$ the two inner numbers must be equal, and the result takes the two outer ones.

## The function $\sigma$: from score to probability

$$\sigma(x)=\frac{1}{1+e^{-x}}$$

::math::
**Meaning.** It turns any score into a number between 0 and 1 that can be read as a probability.

**Why.** For a very large score $e^{-x}$ is close to 0 and the result close to 1. For a very negative score $e^{-x}$ is huge and the result close to 0. A score of 0 gives $e^0=1$ and exactly one half: no preference yet.

**Example.** $\sigma(0)=0.5$; $\sigma(2)=0.88$; $\sigma(-2)=0.12$. The last two add up to 1, because $\sigma(-x)=1-\sigma(x)$.
::endmath::

With many options instead of two, its extension is softmax ([[xac-suat]]).

## Derivatives and gradients: which way to go?

$\frac{\partial L}{\partial w}$ answers: **if $w$ grows a little, by how many times that little does $L$ change?** Positive means $L$ rises too, negative that it falls. $\nabla L$ is the list of derivatives for all parameters, the direction of steepest ascent. To lower the loss, go the other way:

$$w\leftarrow w-\eta\,\frac{\partial L}{\partial w}$$

::math::
**Meaning.** $\leftarrow$ says "replace by". $\eta$ is the size of a step (the learning rate). Each time, move $w$ one step against the slope.

**Why.** The minus sign is there because the derivative points uphill and we want to go down. $\eta$ is small because the derivative is only valid right where we stand; too long a step jumps over the bottom.

**Example.** $L=(w-3)^2$ has its bottom at $w=3$. At $w=0$ the derivative is $2(0-3)=-6$. With $\eta=0.1$: $w=0+0.6=0.6$. Next step: derivative $-4.8$, $w=1.08$. It moves steadily towards 3.
::endmath::

::code 4::

## Quick reference

| Letter | Usually stands for |
|---|---|
| $\theta$, $w$, $W$ | parameters the model learns |
| $\eta$ | learning rate |
| $L$, $\mathcal L$ | the loss, smaller is better |
| $\pi$ | a policy: the model seen as a decision maker |
| $d$, $n$, $V$ | dimensions, sequence length, vocabulary size |
| $T$, $\tau$ | temperature (sometimes $T$ is a length or number of steps; read the text around it) |
| $\lambda$, $\beta$, $\alpha$ | knobs that balance two parts |
| $\epsilon$ | a very small number |
| $\lvert A\rvert$ | the number of elements in the set $A$, or the absolute value of a number |
| $[\ldots]$ around a condition | 1 if true, 0 if false |
| $O(n^2)$ | work grows like $n^2$: twice the $n$, four times the work |

```quiz
Q: What is $\sum_{i=1}^{3} i^2$?
A: $1+4+9=14$.
Q: How do $\max$ and $\arg\max$ differ?
A: $\max$ gives the largest value, $\arg\max$ gives its position.
Q: Why add log probabilities instead of multiplying probabilities?
A: A product of many small numbers is rounded to 0 by the computer. The log turns products into sums, so the numbers stay manageable and the ordering is unchanged.
Q: What is $(1,2)\cdot(4,-2)$, and what does it say?
A: $4-4=0$: the vectors are perpendicular, unrelated.
Q: The derivative of the loss with respect to $w$ is $+5$. Should $w$ go up or down?
A: Down, because increasing $w$ increases the loss.
Q: If $P\propto(1,1,2)$, what is the third probability?
A: $2/(1+1+2)=0.5$.
```
