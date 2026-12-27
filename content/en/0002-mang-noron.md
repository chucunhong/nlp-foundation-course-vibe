---
title: Neural networks and backpropagation
---
A Transformer has billions of parameters, yet it still learns by the chain rule. Once this lesson is solid, every later "loss.backward()" stops being magic.

## One neuron, one layer

A linear layer takes a vector $x$ and returns $z = Wx + b$. Each row of $W$ is a "template" compared with $x$ by dot product. Stacked linear layers are still one linear layer, so a nonlinear **activation** must sit between them.

| Function | Formula | Notes |
|---|---|---|
| Sigmoid | $1/(1+e^{-z})$ | used as a gate (LSTM, GLU); saturates, so gradients shrink |
| Tanh | $(e^z-e^{-z})/(e^z+e^{-z})$ | centred at 0, used in RNNs |
| ReLU | $\max(0,z)$ | cheap, can "die" if always negative |
| GELU | $z\,\Phi(z)$ | BERT, GPT-2 |
| SiLU/Swish | $z\,\sigma(z)$ | gate branch of SwiGLU in LLaMA |

## Backpropagation is bookkeeping

Take $L = (wx + b - y)^2$ with $w=2, x=3, b=1, y=5$.

- Forward: $u=wx=6$, $v=u+b=7$, $e=v-y=2$, $L=e^2=4$.
- Backward: $\frac{\partial L}{\partial e}=2e=4$; addition passes it on, so $\frac{\partial L}{\partial v}=4$; hence $\frac{\partial L}{\partial b}=4$ and $\frac{\partial L}{\partial w}=4\cdot x=12$.

Each operation only needs its **local** derivative. The full derivative is the product of local ones along a path; if a variable feeds several paths, **add** them.

::code 1::

::play xor::

PyTorch does exactly this, except that each node is a tensor.

## A two-layer network learns XOR

No straight line separates XOR, so a single linear layer cannot solve it. Here is the matrix version with hand-written gradients:

::code 2::

> **The formula most worth remembering:** the gradient of softmax + cross-entropy with respect to the logits is $p - y$. The model pushes the correct logit up and pulls the others down, in proportion to the probability it misplaced.

## Gradient checking

When you write a backward pass by hand, compare it with a finite difference: $\frac{f(w+h)-f(w-h)}{2h}$ with $h\approx10^{-5}$. A relative error below $10^{-6}$ means it is right.

## Initialization

If weights are too large the signal explodes layer by layer; too small and it fades.

- **Xavier/Glorot**: variance $\frac{2}{n_{in}+n_{out}}$, suited to tanh.
- **He/Kaiming**: variance $\frac{2}{n_{in}}$, suited to ReLU because half the outputs are cut.
- **GPT-2**: also divide by $\sqrt{2L}$ in projections that write to the residual stream, because there are $2L$ additions.
- **muP**: scale initialization and learning rate with width so hyperparameters transfer from small to large models.

## Preventing memorization

**Dropout** randomly switches off neurons during training. **Weight decay** pulls weights toward 0. **Early stopping** halts when validation loss rises. LLM pretraining usually skips dropout because most data is seen only once.

```quiz
Q: Why do we need a nonlinear activation between layers?
A: A product of matrices is still a matrix: without nonlinearity a deep network equals one linear layer.
Q: What is the gradient of softmax + cross-entropy with respect to the logits?
A: $p-y$: predicted probabilities minus the one-hot label.
Q: A variable is used in two places in the graph. How is its gradient computed?
A: Add the gradients from both paths. That is why the code uses `+=` and why gradients must be cleared before each step.
Q: Why does GPT-2 divide by an extra $\sqrt{2L}$ at initialization?
A: The residual stream receives $2L$ additions; this keeps total variance from growing with depth.
```
