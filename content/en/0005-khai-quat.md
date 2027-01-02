---
title: Why large networks generalize: double descent, grokking, NTK, muP
---
Classical statistics says that more parameters than data means memorization. LLMs have hundreds of billions of parameters and still generalize. This lesson collects the pieces of an explanation and says which are solid and which are still debated.

## Bias and variance

$$E[(y-\hat f)^2]=\underbrace{(\text{bias})^2}_{\text{too simple}}+\underbrace{\text{variance}}_{\text{too sensitive to the sample}}+\text{noise}$$

::math::
**Meaning.** $\hat f$ is the model's prediction and $y$ the answer. The average error has three parts: **being off in one direction**, **changing with the sample it learned from**, and noise nobody can avoid.

**Why.** Think of target shooting: bias is the whole group landing away from the centre, variance is the shots being scattered. The two errors are independent, so their squares add.

**Example.** The answer is 10. Trained on three different datasets, the model predicts 7, 8, 9. The mean is 8, so bias² $=4$; the predictions scatter around 8 with variance 0.67. Add noise of 1: a total of 5.67.
::endmath::

The classic U shape: more complexity lowers bias and raises variance. True, but it is only the **left half** of the picture.

## Generalization bounds: from a sample to the truth

**Hoeffding**: if accuracy $\hat p$ is measured on $n$ independent examples, $P(|\hat p-p|>\varepsilon)\le2e^{-2n\varepsilon^2}$. If you **choose** the best of $|\mathcal H|$ models on that same data, the guarantee must hold for all of them at once:

$$\varepsilon=\sqrt{\frac{\ln(2|\mathcal H|/\delta)}{2n}}$$

::math::
**Meaning.** $\varepsilon$ is the largest gap between measured and true score, valid with probability $1-\delta$. $n$ is the number of samples and $|\mathcal H|$ the number of models to choose from.

**Why.** By Hoeffding, each model has probability $2e^{-2n\varepsilon^2}$ of being badly mismeasured. With $|\mathcal H|$ models this adds up to at most $|\mathcal H|$ times as much. Set the total equal to $\delta$ and solve for $\varepsilon$.

**Example.** One model, $\delta=0.05$: $n=100$ gives $\varepsilon=0.136$; $n=400$ gives $0.068$. Halving the error takes **four** times the samples.
::endmath::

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

::math::
**Meaning.** $\nabla_\theta f(x)$ lists "how much each weight affects the output at $x$". $K(x,x')$ is the dot product of two such lists: how much the output at $x$ moves when we learn at $x'$.

**Why.** A gradient step at $x'$ shifts the weights along $\nabla f(x')$; the output at $x$ changes by $\nabla f(x)$ times that shift. Multiply the two and you get $K$. Inputs that share many weights learn a lot from each other.

**Example.** The model $f=wx$ has gradient $x$ with respect to $w$, so $K(2,3)=2\cdot3=6$. If the output at 3 is 1 too low and the learning rate is 0.01, the output at 2 rises by $0.01\cdot6=0.06$ without any training there.
::endmath::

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
