---
title: Optimization: from SGD to AdamW and Muon
---
Backprop tells you the slope. The optimizer decides **how to step**. Each generation fixes a weakness of the one before.

## The line of descent

**SGD**: $\theta \leftarrow \theta - \eta g$. In a narrow valley it bounces between the walls and crawls along the floor.

**Momentum** (1964): keep a velocity $m\leftarrow\beta m+g$. Oscillations cancel, consistent directions accumulate. **Nesterov** evaluates the gradient at the point you are about to reach.

**AdaGrad → RMSProp**: divide by the root mean square of past gradients so each parameter gets its own step size. AdaGrad accumulates forever, so steps shrink away; RMSProp uses a moving average.

**Adam** (2014) = momentum + RMSProp + bias correction:

$$m\leftarrow\beta_1m+(1-\beta_1)g,\quad v\leftarrow\beta_2v+(1-\beta_2)g^2,\quad \theta\leftarrow\theta-\eta\frac{m/(1-\beta_1^t)}{\sqrt{v/(1-\beta_2^t)}+\epsilon}$$

::math::
**Meaning.** $m$ is the average **direction** of recent gradients. $v$ is the average squared gradient, that is their **size**. The step is direction divided by size, times $\eta$. ($\leftarrow$ means "becomes"; $\beta$ is the share of the old value kept.)

**Why.** Dividing by $\sqrt v$ holds back parameters with large gradients and pushes those with small ones, so all move by similar amounts. $m$ and $v$ start at 0, which makes them falsely small at first; dividing by $1-\beta^t$ compensates. $\epsilon$ only prevents division by 0.

**Example.** First step, $g=0.01$, $\beta_1=0.9$, $\beta_2=0.999$: $m=0.001$, corrected to $0.01$; $v=10^{-7}$, corrected to $10^{-4}$, whose root is $0.01$. The step is $\eta\cdot0.01/0.01=\eta$. Try $g=100$: the step is still $\eta$.
::endmath::

**AdamW** (2017): weight decay added to the gradient gets divided by $\sqrt v$ and distorted. AdamW subtracts $\eta\lambda\theta$ directly, separate from the adaptive part. It was the LLM default for years.

**Muon** (2024): treat weights as a **matrix**, not a bag of numbers. Update matrices tend to be dominated by a few strong directions; Muon orthogonalizes them so every direction is learned evenly. Kimi K2 and DeepSeek-V4 use Muon for most matrices and AdamW for embeddings and the output head.

::play optim::

### How much faster is momentum?

"A ball rolling downhill" is memorable but does not answer this. Take the simplest valley: one gently curved direction (curvature 1) and one sharply curved direction (curvature $\kappa$). SGD needs a step small enough not to fly off along the steep direction, so it crawls along the gentle one: the number of steps grows like $\kappa$. Well-tuned momentum needs a number of steps that grows like $\sqrt\kappa$, which is close to the best possible using gradients alone ([Distill 2017](https://distill.pub/2017/momentum/)).

::code 1::

When $\kappa$ grows 100-fold, SGD slows down about 100-fold and momentum about 12-fold. The narrower the valley, the closer the best $\beta$ gets to 1. In a real network the curvature keeps changing and gradients are noisy, so this is intuition, not a formula for choosing $\beta$.

## Worked example: Adam's first step

$g=0.1$, $\beta_1=0.9$, $\beta_2=0.999$: $m=0.01$, $v=10^{-5}$. Corrected: $\hat m=0.1$, $\hat v=0.01$. Step $=\eta\cdot0.1/0.1=\eta$. With $g=100$ the step is still $\eta$. Adam cares about **sign and consistency**, not absolute size.

::code 2::

## Muon: orthogonalizing with Newton–Schulz

We want to replace $M=U\Sigma V^\top$ by $UV^\top$ (set every singular value to 1) without running an SVD. Iterating $X\leftarrow\frac32X-\frac12XX^\top X$ pushes every singular value in $(0,\sqrt3)$ to 1 using only matrix products.

::math::
**Meaning.** $X$ goes through this formula many times. Each round turns every singular value $s$ into $1.5s-0.5s^3$ and leaves the directions alone.

**Why.** $XX^\top X$ has the same directions as $X$ with cubed singular values. The number 1 stays put because $1.5-0.5=1$; anything smaller is pushed up. Repeating makes all directions equally strong, using only multiplication, which GPUs do fastest.

**Example.** $s=0.5$: round one $0.75-0.0625=0.6875$, round two $0.869$, round three $0.975$. It approaches 1.
::endmath::

::code 3::

Real implementations run about 5 steps with tuned polynomial coefficients and accept singular values that are only roughly 1.

## Learning-rate schedules

- **Warmup**: ramp from 0 over a few hundred to a few thousand steps, because Adam's statistics are noisy at first.
- **Cosine decay**: a smooth half-cosine descent. The most common choice for pretraining.
- **WSD** (warmup, stable, decay): stay flat, then drop fast at the end. Handy because you can decide late when to stop.
- **No decay** (Kolibri-1, 2026): keep the learning rate flat to the end, then **average the weights** of the last checkpoints. Averaging removes noise much like decay does, without having to know the total number of steps in advance.
- **Noam**: the original Transformer schedule, $\propto\min(t^{-1/2}, t\cdot w^{-3/2})$.
- **Linear scaling rule**: with a batch $k$ times larger, SGD raises the lr $k$ times; Adam usually uses $\sqrt k$.

::code 4::

With a flat learning rate the final weights still rattle around the minimum; averaging removes almost all of that.

::more Keeping weights on a curved surface (manifolds)::

We normalize activations (LayerNorm) and updates (Muon). The **weights**, though, are left to grow, with weight decay pulling them back. [Modular Manifolds](https://thinkingmachines.ai/blog/modular-manifolds/) (Thinking Machines, 2025) proposes constraining them directly. The simplest case: a vector $w$ that always has length 1, so it lives on a sphere. Three steps:

1. Drop the part of the gradient pointing off the sphere: $g_\perp=g-w\,(w^\top g)$.
2. Move exactly $\eta$ in that direction: $a=-\eta\,g_\perp/\lVert g_\perp\rVert$.
3. Pull back onto the sphere: $w\leftarrow (w+a)/\sqrt{1+\eta^2}$ (Pythagoras, because $a\perp w$).

The benefit: $\eta$ now has a clear meaning, the **angle turned** per step (exactly $\arctan\eta$), whether the weights are large or small. For matrices the matching constraint is $W^\top W=I$ (the **Stiefel manifold**: every singular value equals 1), and a spectrally bounded update gives **manifold Muon**. This is still research: the post's experiment is only a small MLP on CIFAR-10.

::code 5::

::end::

## Other variants

::more Table of 12 other optimizers and techniques::

| Name | Main idea |
|---|---|
| LAMB, LARS | normalize the step per layer to allow very large batches |
| Adafactor | store $v$ as a product of two vectors to save memory |
| Lion | use only the sign of the momentum |
| Sophia, Shampoo, SOAP | use second-order information |
| Schedule-Free | drop the lr schedule, average past iterates |
| SAM | look for flat minima |
| Prodigy, D-Adaptation | estimate the learning rate from the distance travelled |
| AdaBelief | large steps when the gradient matches its prediction (the momentum), small ones when it deviates |
| APOLLO | replace $v$ by a low-rank random projection: memory close to SGD |
| Grokfast | amplify the slowly changing part of the gradient, so generalization follows memorization sooner |
| PCGrad | when two tasks have opposing gradients, project the conflicting part away |
| EMA/SWA | average weights for stability |

::end::

> **Pitfall:** a sudden loss spike usually means the lr is too high or a batch is bad. **Gradient clipping** by norm (often at 1.0) is the first line of defence.

```quiz
Q: How does AdamW differ from Adam + L2?
A: AdamW subtracts weight decay directly from the parameters. With Adam + L2 the decay is divided by $\sqrt v$, so parameters with large gradients are decayed too little.
Q: How does Adam's first step depend on $|g|$?
A: Hardly at all: after bias correction the step is about $\eta\cdot\text{sign}(g)$.
Q: What does Muon do to the update matrix?
A: It orthogonalizes it: all singular values are brought near 1 so weak directions are learned too, using Newton–Schulz iteration.
Q: Why warm up?
A: Early estimates of $m$ and $v$ rest on very few samples, so a large step can wreck the initial state.
```
