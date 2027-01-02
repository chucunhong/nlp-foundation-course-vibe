---
title: Looking inside: from probing to circuits and SAEs
---
Knowing **what** a model can do does not tell you **how**. Interpretability looks for the answer by observing, then intervening on, the numbers inside.

## From observation to intervention

| Method | Question | Strength of evidence |
|---|---|---|
| Viewing attention | where does it look? | weak: attention is not an explanation |
| Gradients, Integrated Gradients, SHAP | which input matters? | correlational |
| **Probing** | is information X in this layer? | present ≠ used |
| **Logit lens**, tuned lens | what would it predict if it stopped here? | descriptive |
| **Activation patching** | does replacing this value change the result? | **causal** |
| **SAE**, transcoder | which concepts does the model use? | descriptive + intervention |
| **Attribution graphs** | how do the concepts connect? | a hypothesis about the circuit |

## The residual stream is a shared channel

Each layer reads from and **adds to** the same vector, so the final logits split into a sum of contributions from each component ([[khoi-transformer]]).

## A circuit: induction heads

The pattern `[A][B] ... [A] → [B]`. Two attention heads cooperate: a "previous token" head writes into each position the token just before it; a later "induction" head finds where the previous token equals the current token, then copies. They form abruptly in training, just as in-context learning ability jumps.

::code 1::

## Superposition and SAEs

Models hold more concepts than dimensions, so concepts are **superposed** as nearly orthogonal directions. A single neuron therefore reacts to several unrelated things.

A **sparse autoencoder** untangles them: project up to thousands of dimensions and force only a few to be active.

$$z=\text{TopK}(W_{enc}(x-b)),\quad \hat x=W_{dec}z+b,\quad \mathcal L=\|x-\hat x\|^2$$

::math::
**Meaning.** $x$ is an internal state of the model. $W_{enc}$ asks thousands of concepts "are you present?", TopK keeps only the $k$ strongest answers, and $W_{dec}$ rebuilds $x$ from them. The loss is the rebuilding error.

**Why.** If $x$ can be rebuilt from a few concepts, those concepts capture its content. Forcing few of them to light up (sparsity) lets each have its own meaning that people can read.

**Example.** The match with 4 concepts is $(0.2,3,0.1,1.5)$ and $k=2$: $(0,3,0,1.5)$ remains. It reads: "mostly concept 2, with a bit of concept 4".
::endmath::

Variants: ReLU+L1 (shrinks values), Gated, **TopK**, **JumpReLU**, Matryoshka; **transcoders** replace the MLP itself; **crosscoders** span layers or models.

::play superposition::

::code 2::

Both SAEs reconstruct about equally well, but only one finds the true concepts. **Good reconstruction does not prove the right concepts were found**, and a `k` that is too large blends them together. With a real model there is no answer key to compare against.

::more Rosetta neurons: do different models learn the same things?::

Let two models read the same text, correlate every pair of MLP neurons, and keep the pairs that are **each other's nearest neighbour**. Neurons found this way are called Rosetta neurons. A NeurIPS 2026 study ([the authors' account](https://bair.berkeley.edu/blog/2026/12/14/rosetta-neuron-scaling/)) finds that larger models have more of them, but a smaller **share**; they become more specialised to one meaning (clinical terms, for example), while the rest stay ambiguous. So reading single neurons still pays off for a small part, and most of the network needs tools such as SAEs.

::end::

## Steering

Average the hidden states of two groups of sentences and subtract to get a **direction vector**. Adding it at run time changes behaviour (activation steering, CAA). **The refusal direction**: erasing a single direction can stop a model refusing, a reminder that the safety layer is rather thin. **Knowledge editing**: ROME and MEMIT overwrite a fact in an MLP, but the effect spreads unevenly.

::more Steering at the neuron level::

Add a vector too strongly and the model babbles. **Contrastive Neuron Attribution** ([Nous Research](https://nousresearch.com/neuron-steering), 2026) compares two groups of prompts to find a few hundred MLP neurons tied to a behaviour, and changes only those; the authors report unchanged MMLU scores when they are switched off. The same intervention does little in a **base** model, which suggests that refusal is wired in during alignment. Limits they state themselves: *amplifying* the neurons still damages the text, and MoE models are untested.

::end::

## Is the written reasoning real?

A chain of thought **need not reflect** the actual computation. Tests: insert a wrong hint and see whether the model admits using it; truncate the reasoning and see whether the answer changes. It is still useful for monitoring, but RL pressure on the chain can teach a model to hide.

## Limits

SAEs with different seeds give different concepts; reconstruction is imperfect; some studies find simple linear probes beat SAEs on practical tasks. Treat results as **hypotheses**, and always test with interventions and random controls.

```quiz
Q: What does successful probing prove, and what does it not?
A: The information is present and readable; not that the model actually uses it.
Q: Why is activation patching causal evidence?
A: You replace exactly one internal value, keep everything else, and see whether the output changes.
Q: What is superposition?
A: Representing more concepts than dimensions with nearly orthogonal directions, tolerable because concepts are sparse.
Q: What does an induction head do?
A: It finds the previous occurrence of the current token and copies the token that followed it.
```
