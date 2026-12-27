---
title: Combining models: weight merging, ensembles, routing, cascades
---
With several models at hand, where do you combine them? Three places: the **weights** (before running), the **outputs** (after running), or by **choosing one** (before each question).

| Kind | Cost at run time | Requirement |
|---|---|---|
| Weight merging | 1 model | same architecture, same ancestor |
| Output ensemble | $k$ models | anything goes |
| Routing | 1 model + a selector | scored data |
| Cascade | 1 to $k$ | a "not sure" signal |

## Merging weights

- **Model soup**: average several fine-tuning runs from the **same base**.
- **Task arithmetic**: a task vector is $\tau=\theta_{ft}-\theta_{base}$; add it to gain a skill, subtract it to remove one.
- **TIES**: drop small changes, vote on the sign, add only the agreeing part. **DARE**: randomly zero most of $\tau$ and rescale. **SLERP**: interpolate along an arc. **Fisher merging**: weight by importance.
- **Model Stock**: measure the angles between task vectors, then pull the average back toward the base. The more they disagree, the stronger the pull. Two fine-tuned models are enough.
- **Karcher mean, Multi-SLERP**: SLERP for more than two models, an average that follows the curved surface. **NearSwap**: mix strongly only where the two models are already close.
- Searching mixing ratios automatically: evolutionary merging (Sakana). Tool: mergekit.

**Why the same base?** Reordering hidden neurons does not change the function, so two separately trained networks can be **functionally identical** with completely different weights. Averaging them breaks both. **Git Re-Basin** finds the neuron permutation before merging.

::code 1::

::play ensemble::

::more Choosing the data mix after training: OptiMer::

**Choosing the data mix after training: OptiMer** ([Song 2026](https://arxiv.org/abs/2603.28858), EMNLP Outstanding Paper). In continued pretraining, how much Japanese and how much maths? Normally you must decide up front, and a wrong guess wastes weeks of compute. OptiMer trains one copy per dataset, takes the weight difference $\tau_i=\theta_i-\theta_0$, then searches for the $\alpha_i$ in $\theta_0+\sum_i\alpha_i\tau_i$ with Bayesian optimization. If the goal changes, search for $\alpha$ again without retraining. The formula is plain task arithmetic; what is new is using it to answer a question about data.

::end::

## Output ensembles

Voting, averaging probabilities, or ranking and fusing (**LLM-Blender**); **Mixture-of-Agents**: several models answer, an aggregator reads everything and rewrites. The benefit comes from **different mistakes**, not from headcount:

::code 2::

LLMs learn from the same web and are distilled from each other, so their mistakes overlap: a 15th model is nearly useless.

## Routing and cascades

- **Cascade** (FrugalGPT): the cheap model answers first; if a checker is not satisfied, escalate to the expensive one. Cost per question is $c_1+q\,c_2$ where $q$ is the escalation rate.
- **Routing** (RouteLLM): predict from the question whether a strong model is needed, and call only one model.
- Three different goals: pay per marginal gain, a budget per question, or a **shared budget** ([2612.07500](https://arxiv.org/abs/2612.07500)). Optimize the wrong one and the score looks good while the bill still explodes.

**Worked example:** $c_1=1$, $c_2=20$, 30% escalated: $1+0.3\cdot20=7$, almost 3 times cheaper than always using the expensive model. Escalate more than 95% and the cascade costs **more**.

> **Pitfall, illusory gains:** score each model 10 times per task, then pick "the best model for each task". Two **identical** models still show a gain of almost 9 points, from noise alone ([Why LLM Routing Is Hard](https://arxiv.org/abs/2612.26120), 2026). In that paper, none of four text-based routers beat a fixed model choice on 58 held-out tasks.

::code 3::

## Which one?

1. Is one model good enough? Stop there. 2. Several fine-tunes of one base: try merging, it is nearly free. 3. High traffic with mostly easy questions: a cascade. 4. Rare but important work: an ensemble of models from **different families**. Always measure on new questions that were not used for selection.

```quiz
Q: Why not average the weights of two networks trained separately from scratch?
A: Their neurons are in different orders (permutation symmetry), so elementwise averaging mixes things that do not correspond.
Q: What makes an ensemble useful?
A: Its members make different mistakes; if mistakes coincide, adding models does not help.
Q: What does a cascade cost if the cheap model costs 1, the expensive one 20, and 30% escalate?
A: 1 + 0.3·20 = 7 per question.
Q: Why do two identical models show a routing gain on paper?
A: The maximum of two noisy measurements always exceeds the mean; it disappears on fresh runs.
```
