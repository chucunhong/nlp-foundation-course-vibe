---
title: Data attribution and the geometry of representations
---
[[giai-thich]] asks what a model computes inside. This lesson asks two neighbouring questions: **which training examples did this answer come from**, and **what shape is the model's vector space**.

## What if this example were removed?

The surest way is to drop example $i$, retrain, and measure the change (**leave-one-out**). Far too expensive. **Influence functions** (Koh & Liang 2017) approximate it with one Newton step:

$$\Delta L_{test}\approx\frac1n\,\nabla L_{test}^\top H^{-1}\nabla L_i$$

::math::
**Meaning.** How much would the test error change if **sample $i$ were removed**? $\nabla L_i$ is the direction in which sample $i$ pulls the weights, $H^{-1}$ how easily they move there, and $\nabla L_{test}$ which directions the test question is sensitive to.

**Why.** Removing one sample out of $n$ barely moves the weights, so a straight-line approximation is enough. In a steep valley (large $H$) weights hardly move and the influence is small.

**Example.** With single numbers: $\nabla L_i=2$, $H=4$, $\nabla L_{test}=3$, $n=100$: $\frac{3\cdot2}{4\cdot100}=+0.015$. Without the sample the error rises, so it is helpful. A negative number would mean a harmful sample.
::endmath::

Read it from the right: which way example $i$ pulls the weights, how far the curvature $H$ of the loss lets them move, and whether that direction raises or lowers the loss on the test question.

::code 1::

::play influence::

For large networks $H$ is enormous and the loss is not convex, so the approximation gets much weaker. Alternatives:

| Method | Idea | Price |
|---|---|---|
| **TracIn** (2020) | sum gradient dot products between training and test examples over checkpoints | checkpoints must be kept |
| **EK-FAC** (Anthropic 2023) | block-wise approximation of $H$, used on LLMs of up to 52 billion parameters | expensive but feasible |
| **Datamodels** (2022) | train very many models on random subsets, regress the output on "was it present?" | extremely expensive, most accurate |
| **TRAK** (2023) | random projections of gradients, a few models | a good compromise |
| **Verbatim search** | look up the answer's n-grams in the training corpus | only catches copying |

## Sharing credit: Data Shapley

Leave-one-out has a hole: with two **identical** examples, removing one changes nothing, so both get 0. **Shapley** averages an example's marginal contribution over **every order** of joining, so the two copies share the credit.

::code 2::

Uses: finding wrong labels, paying data contributors, filtering data, and copyright questions. For large corpora it must be estimated by sampling.

## How embedding spaces are distorted

- **Anisotropy**: vectors from BERT and GPT-2 crowd into a narrow cone, so **any** two words have a high cosine (Ethayarajh 2019). Consequence: a cosine of 0.8 does not prove similarity. Remedies: subtract the mean, **whitening**, or contrastive training ([[dense-retrieval]]).
- **Rogue dimensions**: a few dimensions of huge magnitude dominate the cosine; the same ones make quantization hard ([[luong-tu]]).
- **Hubness**: in high dimensions a few points become the nearest neighbour of very many others, so one document shows up for every query.

::code 3::

Row two: subtracting the mean brings the average cosine to 0, yet neighbours are still bad because the rogue dimensions remain. A pretty number is not a good space. Last row: **full** whitening is worse than just dividing each axis by its standard deviation, because it also amplifies directions that hold only noise. In practice people keep only the strongest directions.

**Other geometries.** A hierarchy (animal → dog → hound) has exponentially many leaves, while the volume of flat space grows only polynomially. **Hyperbolic embeddings** (Poincaré, 2017) live in a space whose volume grows exponentially, so a tree fits in very few dimensions. **Retrofitting** pulls trained word vectors towards their WordNet synonyms afterwards.

## Concepts as directions

The **linear representation hypothesis**: many concepts (gender, language, true/false) correspond to a **direction** in hidden space, readable with a probe and steerable by addition. Some directions have names:

- **Task vectors / function vectors** (2023): the average output of a few attention heads while the model does examples such as "hot → cold"; add it in another context and the model performs the "antonym" task.
- **Persona vectors** (2025): directions for flattery, fabrication or malice; used to watch a model's character shift during fine-tuning and to filter the data that causes it.

This is a hypothesis, not a law: some concepts live on a **circle** (days of the week, months) rather than along one direction ([2405.14860](https://arxiv.org/abs/2405.14860)).

## Do two models think alike?

They cannot be compared directly because their axes differ. **Linear CKA** compares the **similarity tables** between examples, so rotation does not matter:

$$\text{CKA}(X,Y)=\frac{\|Y^\top X\|_F^2}{\|X^\top X\|_F\,\|Y^\top Y\|_F}\quad(X,Y\text{ centred})$$

::math::
**Meaning.** $X,Y$ are the representations of the same sentences in two models. CKA runs from 0 (unrelated) to 1 (same shape). $\|\cdot\|_F$ is the root of the sum of all squared cells.

**Why.** Two models use different axes, so numbers cannot be compared one by one. But if sentences 1 and 2 are close together in both, the models "think alike". The denominator keeps rescaling the vectors from changing the score.

**Example.** One number per sentence, mean removed. $X=(1,-1)$, $Y=(2,-2)$: $\frac{4^2}{2\cdot8}=1$, the same shape although $Y$ is twice as large. $X=(1,0,-1)$, $Y=(1,-2,1)$: $Y^\top X=0$, so CKA is 0.
::endmath::

::code 4::

The **Platonic representation hypothesis** (Huh 2024): the larger the models, whether trained on images or text, the more alike their representations, perhaps because they describe the same world. The evidence is the upward trend; the absolute level of agreement is still low.

**Mode connectivity** (2018): two separately trained networks can often be joined by a **curve** with low loss all the way, even though the straight line between them is high. This underlies weight averaging and model merging ([[ghep-model]]).

## From interventions to evidence for a circuit

[[giai-thich]] covered activation patching. Two stricter steps: **path patching** replaces the signal only along **one path** between two components; **causal scrubbing** replaces everything the hypothesis says does not matter: if the result breaks, the hypothesis is wrong. The most carefully dissected circuit is **IOI** in GPT-2 small ("Mary and John went to the store, John gave milk to …"): 26 attention heads in 7 groups split the work of spotting the repeated name, ruling it out, and copying the other one.

```quiz
Q: What do influence functions approximate, and why are they weak for deep networks?
A: The change in test loss if one example were removed and the model retrained. Deep losses are not convex and the Hessian is too large, so several layers of approximation are needed.
Q: How do leave-one-out and Shapley treat two duplicate examples?
A: Leave-one-out gives both 0 because the other copy remains; Shapley splits the credit equally.
Q: Does a cosine of 0.85 between two vectors prove similar meaning?
A: No. In an anisotropic space any pair can have a high cosine; compare with the average for random pairs.
Q: Why is CKA suitable for comparing different models?
A: It compares relations between examples instead of individual dimensions, so it does not change when the space is rotated.
```
