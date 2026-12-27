---
title: Why large networks generalize: double descent, grokking, NTK, muP
---
Classical statistics says that more parameters than data means memorization. LLMs have hundreds of billions of parameters and still generalize. This lesson collects the pieces of an explanation and says which are solid and which are still debated.

## Bias and variance

$$E[(y-\hat f)^2]=\underbrace{(\text{bias})^2}_{\text{too simple}}+\underbrace{\text{variance}}_{\text{too sensitive to the sample}}+\text{noise}$$

The classic U shape: more complexity lowers bias and raises variance. True, but it is only the **left half** of the picture.

## Generalization bounds: from a sample to the truth

**Hoeffding**: if accuracy $\hat p$ is measured on $n$ independent examples, $P(|\hat p-p|>\varepsilon)\le2e^{-2n\varepsilon^2}$. If you **choose** the best of $|\mathcal H|$ models on that same data, the guarantee must hold for all of them at once:

$$\varepsilon=\sqrt{\frac{\ln(2|\mathcal H|/\delta)}{2n}}$$

**By hand:** $n=1000,\delta=0.05$. One model: $\varepsilon=\sqrt{\ln40/2000}=0.043$. Choosing among 20: $\sqrt{\ln800/2000}=0.058$. The price of choosing grows only with the **log**.

- Infinite classes: replace $\ln|\mathcal H|$ by the **VC dimension** (the largest number of points that can be fitted under every labelling; lines in the plane: 3) or by **Rademacher complexity** (how well the class fits random noise). The framework is called **PAC**: *probably* (probability $1-\delta$) *approximately* (error $\varepsilon$) *correct*.
- For deep networks these bounds are **vacuous**: Zhang 2016 trained networks to 100% on random labels, so the class is too rich and the bound exceeds 1. What matters is not the class but which solution is chosen. **PAC-Bayes** and compression bounds (the smaller a model can be compressed, the tighter the bound) give more meaningful numbers.

## Double descent

Keep increasing the parameter count $p$ past the **exact-fit** point ($p=n$, training error just reaches 0): test error spikes, then **falls a second time**. At $p=n$ exactly one solution fits every point, noise included, so the weights are huge. With $p>n$ infinitely many solutions fit, and gradient descent from 0 picks the one with the **smallest norm**, which is smoother.

::code 1::

::play descent::

Look at the weight-norm column: the error peak is the norm peak. A little regularization (ridge) **removes** the peak. So the lesson is not "bigger is always better" but "real complexity is measured by norm, not by parameter count".

## Grokking

On modular addition a model reaches 100% on the training set early, while test accuracy sits still for a very long time and then **suddenly** climbs to 100% (Power 2022). Opening the network (Nanda 2023) shows it gradually learning a trigonometric algorithm **while** still relying on memorization; weight decay finally removes the memorized solution because it costs more norm. The jump on the plot is the visible part of a steady process.

## NTK: an infinitely wide network is kernel regression

In an extremely wide network (standard initialization), each weight barely moves during training, so the network behaves like a **linear** model around its initialization with kernel $K(x,x')=\langle\nabla_\theta f(x),\nabla_\theta f(x')\rangle$. Elegant because convergence can be proved. The limitation: in this regime **features are not learned**, and learning features is precisely the strength of real networks.

## muP: tune hyperparameters small, use them large

With Adam, each weight moves by about $\eta$ per step whatever the model size. A hidden layer with $n$ inputs therefore shifts its output by about $\eta n$: the wider the model, the more the same learning rate **overshoots**. **muP** sets the hidden learning rate $\propto1/n$ (and adjusts the output layer and initialization) so the change stays constant; the best learning rate of a small model then transfers.

::code 2::

## Inside the last layer: neural collapse and the information bottleneck

- **Neural collapse** (Papyan 2020): keep training a classifier after it reaches 100%, and the last-layer vectors of each class **shrink to one point**, while the $C$ class means spread as evenly as possible (every pair has cosine $-\frac1{C-1}$). In practice, features packed that tightly for the old labels transfer less well to **new tasks**. An LLM has tens of thousands of "classes" (tokens) in a few thousand dimensions, too little room to spread out like that.
- **Information bottleneck** (Tishby 1999): find a compressed $Z$ of $X$ that keeps what matters for $Y$: minimize $I(X;Z)-\beta I(Z;Y)$. A useful frame for "compress without losing the point". The hypothesis that deep networks *always* pass through a compression phase is disputed: the result depends on the activation function and on how you measure.

## Other pieces

- **Implicit bias**: SGD picks simple solutions among the many that fit. "Flat" regions often generalize better (the idea behind SAM), but flatness depends on how parameters are written, so it is not a full answer.
- **Lottery tickets**: large networks contain sparse subnetworks that, trained alone from **their original initialization**, reach comparable accuracy.
- **In-context learning**: viewed as implicit Bayesian inference about "which task is this", or as a Transformer running gradient descent in its forward pass (provable for linear regression). For real LLMs this is still a hypothesis.
- **Emergent abilities**: partly an artifact of the metric ([[pretrain]]).

| Confidence | Content |
|---|---|
| Proven | double descent in regression, NTK, minimum-norm solutions |
| Reproducible | grokking on small tasks, muP, scaling laws |
| Still debated | why LLMs generalize, "flat = good", the real ICL mechanism |

```quiz
Q: Why does error spike exactly at p = n?
A: Only one solution fits every point including noise, so weights are very large and predictions very sensitive.
Q: When p > n, which solution does gradient descent from 0 pick?
A: For a linear model, the minimum-norm solution among those that fit the data.
Q: Is grokking really "sudden" learning?
A: Inside, the general circuit forms gradually; test accuracy only jumps once weight decay removes the memorized solution.
Q: With Adam, why should the hidden learning rate shrink with width?
A: Each weight moves by a fixed amount and n inputs add up, so the output shifts n times as much; divide by n to keep it constant.
```
