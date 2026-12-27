---
title: Families of generative models: autoregressive, VAE, GAN, energy-based, diffusion
---
An LLM is **one** way to learn a distribution $p(x)$. The other ways are alive in images, speech and diffusion language models, and many LLM tricks come from them.

## The map

| Family | Idea | Can compute $p(x)$? | Sampling | For text |
|---|---|---|---|---|
| **Autoregressive** | $\prod_tp(x_t\mid x_{<t})$ | yes, exactly | sequential, slow | GPT |
| **VAE** | latent $z$, optimize a lower bound | only a bound | one pass | collapses easily; VQ-VAE for image and audio tokens |
| **GAN** | a painter against a critic | no | one pass | hard, because text is discrete |
| **Normalizing flow** | invertible map from noise | yes | one pass | rarely used |
| **Energy-based** (EBM) | $p(x)=e^{-E(x)}/Z$ | no, $Z$ is intractable | MCMC | rescoring sentences, global constraints |
| **Diffusion, flow matching** | remove noise step by step | a bound, or through an ODE | a few to dozens of steps | [[diffusion-lm]] |

Every family pays somewhere: in computing probabilities, in sampling speed, or in training stability.

## VAEs and the ELBO

We want to maximize $\log p(x)=\log\int p(z)p(x\mid z)\,dz$, but the integral is intractable. Introduce any $q(z\mid x)$:

$$\log p(x)=\underbrace{\mathbb E_q[\log p(x\mid z)]-D_{KL}(q\,\|\,p(z))}_{\text{ELBO}}+\underbrace{D_{KL}(q\,\|\,p(z\mid x))}_{\ge0}$$

Raising the ELBO both fits the model to the data and pulls $q$ towards the true posterior.

**By hand.** $z\sim\mathcal N(0,1)$, $x\mid z\sim\mathcal N(z,1)$, and we observe $x=2$. Then $x\sim\mathcal N(0,2)$, so $\log p(2)=-\tfrac12\log(4\pi)-1=-2.266$. The posterior is $\mathcal N(1,\tfrac12)$. With $q$ equal to it, the ELBO equals $\log p$; any other $q$ gives less.

::code 1::

To get gradients through sampling, write $z=\mu+\sigma\epsilon$ with $\epsilon\sim\mathcal N(0,1)$ (the **reparameterization trick**).

> **Pitfall: posterior collapse.** If the decoder is a strong language model, it can write the sentence without $z$; the cheapest way to lower the KL is $q=p(z)$, and $z$ becomes meaningless. Remedies: increase the KL weight gradually, weaken the decoder, or use discrete codes as in **VQ-VAE** ([[da-phuong-thuc]], [[tieng-noi]]).

## Gumbel: discrete sampling with gradients

Add Gumbel noise $g=-\log(-\log u)$ to the logits and take the argmax: this gives an **exact** sample from the softmax (**Gumbel-max**). Replace argmax by a softmax with temperature $\tau$ (**Gumbel-softmax**, 2016) and it becomes differentiable: $\tau\to0$ is nearly one-hot but has high-variance gradients, a large $\tau$ is smooth but biased.

::code 2::

::play gumbel::

Uses: learning to choose experts, learning masks, and fast text sampling (add noise once and take the top k to sample **without replacement**). Aaronson's Gumbel watermark is built on the same step.

## GANs, and why text is hard for them

$\min_G\max_D\ \mathbb E[\log D(x)]+\mathbb E[\log(1-D(G(\epsilon)))]$. The gradient must flow from the critic through the sample to the painter. That works for images; for text, choosing a token cuts the gradient. **SeqGAN** (2016) uses REINFORCE with the critic's score as reward. It lost to maximum likelihood in both quality and diversity because of **mode collapse**: the painter repeats a few safe sentences. But the structure "generator + scoring model + REINFORCE" is exactly the frame of RLHF ([[can-chinh]]).

## Energy-based models

Give the **whole sentence** any score $E(x)$, with no need to factor it token by token. Very suitable for global constraints ("the sentence must contain *cat*"), but $Z=\sum_xe^{-E(x)}$ cannot be computed. **Metropolis–Hastings** avoids $Z$: propose changing one position and accept with probability $\min(1,e^{E(x)-E(x')})$; in the ratio, $Z$ cancels.

::code 3::

The toy vocabulary is *con* (a classifier for animals), *mèo* (cat), *chó* (dog), *ngủ* (sleep), *ăn* (eat).

EBMs are usually trained without $Z$ through **NCE**: tell real samples from noise samples. This is the root of negative sampling ([[word-embedding]]) and InfoNCE ([[dense-retrieval]]).

## Diffusion and flow matching

Diffusion learns to remove noise bit by bit. **Flow matching** (2022) is simpler: connect noise $x_0$ to data $x_1$ by a straight line $x_t=(1-t)x_0+tx_1$ and let the network learn the velocity $v(x_t,t)\approx x_1-x_0$. To sample, follow the velocity from $t=0$ to $1$.

::code 4::

One step gives the **average** of the data, a value that does not exist; a few steps are needed to separate the two modes. Distillation (consistency models) aims to bring this back to 1–4 steps.

```quiz
Q: What is the gap between $\log p(x)$ and the ELBO?
A: $D_{KL}(q(z\mid x)\,\|\,p(z\mid x))$; it is 0 when $q$ is the true posterior.
Q: What is posterior collapse, and when does it tend to happen?
A: The latent variable is ignored because the decoder is strong enough to generate the data alone; the KL goes to 0 and $z$ carries no information.
Q: Why are GANs hard to use for text?
A: Choosing a token is discrete, so the critic's gradient cannot reach the generator.
Q: Why does Metropolis–Hastings not need $Z$?
A: It only uses the ratio of two sentences' probabilities, in which $Z$ cancels.
```
