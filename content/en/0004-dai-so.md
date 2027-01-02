---
title: Linear algebra for NLP: vectors, projections, SVD, low rank
---
Four ideas here return throughout the course: dot products measure similarity, matrix products transform, SVD finds important directions, and low rank allows compression.

## Dot product and cosine

$a\cdot b=\sum_i a_ib_i=\|a\|\|b\|\cos\theta$. It is large when vectors point the same way and 0 when they are perpendicular. **Cosine similarity** drops the length: $\cos\theta=\frac{a\cdot b}{\|a\|\|b\|}$. If all vectors have length 1, ranking by dot, cosine or Euclidean distance gives the same order, because $\|a-b\|^2=2-2a\cdot b$.

::math::
**Meaning.** $\|a\|$ is the length of $a$ and $\theta$ the angle between the vectors. Cosine is 1 for the same direction, 0 for perpendicular, $-1$ for opposite.

**Why.** A long vector gives a large dot product even if the direction fits poorly. Dividing by both lengths removes size and asks only about direction, so long and short documents can be compared.

**Example.** $a=(3,4)$ has length 5. With $b=(6,8)$ of length 10: $\frac{50}{5\cdot10}=1$, the same direction although twice as large. With $(4,3)$: $\frac{24}{25}=0.96$. With $(4,-3)$: $0$.
::endmath::

Attention, dense retrieval, CLIP and contrastive learning are all dot products.

## Matrix multiplication: three views

For $C=AB$:

1. $C_{ij}$ is the dot product of row $i$ and column $j$: a similarity table. ($QK^\top$ in attention.)
2. Each row of $C$ is a **weighted sum** of the rows of $B$: mixing information. ($\text{softmax}(\cdot)V$.)
3. $C=\sum_k a_kb_k^\top$: a sum of rank-1 matrices. (LoRA; the FFN as key–value memory.)

::code 1::

::play lowrank::

## SVD and low rank

Every matrix can be written $M=U\Sigma V^\top$: rotate, stretch each axis, rotate. Keeping the $r$ largest singular values gives the **best rank-$r$ approximation** (Eckart–Young theorem).

::math::
**Meaning.** Read from right to left: $V^\top$ rotates the input, $\Sigma$ stretches each axis (the numbers on its diagonal are the **singular values**), and $U$ rotates the result into place.

**Why.** Split this way, the important axes are obvious: a large stretch marks a direction carrying much information, one near 0 can be dropped unnoticed. Rotations do not change lengths, so the error from dropping an axis is exactly its stretch.

**Example.** $M=\begin{pmatrix}3&0\\0&0.1\end{pmatrix}$ stretches the horizontal axis by 3 and the vertical by 0.1. Keeping rank 1 drops the 0.1: the error is exactly 0.1, and the main part is untouched.
::endmath::

A $d\times d$ matrix has $d^2$ numbers; a rank-$r$ product $AB$ has $2dr$. With $d=4096, r=16$: 16.8 million becomes 131 thousand, 128 times fewer. That is the whole reason LoRA is cheap.

::code 2::

Rank 3 is closest to the truth: extra rank only learns noise.

## High dimensions behave strangely

- Two random vectors in $d$ dimensions are nearly **perpendicular**: their cosine has standard deviation about $1/\sqrt d$. So a $d$-dimensional residual stream can hold many nearly orthogonal features (**superposition**).
- The dot product of two vectors with unit-variance entries has variance $d$. That is why attention divides by $\sqrt{d_k}$.
- **Johnson–Lindenstrauss**: a random projection to $O(\log n/\epsilon^2)$ dimensions still preserves distances among $n$ points. The basis of LSH, RaBitQ and TurboQuant.

::code 3::

```quiz
Q: When do dot, cosine and Euclidean distance rank items identically?
A: When all vectors have the same length, e.g. normalized to 1: $\|a-b\|^2=2-2a\cdot b$.
Q: In $\text{softmax}(QK^\top)V$, which product is the "similarity table" and which is the "mixing"?
A: $QK^\top$ is the similarity table; multiplying by $V$ takes weighted sums of the rows of $V$.
Q: How many numbers does a 4096×4096 matrix need in rank-16 form?
A: $2\cdot4096\cdot16=131{,}072$, 128 times fewer.
Q: How can a model store more features than it has dimensions?
A: In high dimensions random directions are nearly perpendicular, so they interfere only slightly (superposition).
```
