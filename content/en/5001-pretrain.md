---
title: Pretraining: data and scaling laws
---
Pretraining is the most expensive and least public part. Two questions decide it: **which data**, and **how large a model for how much data**.

## The data pipeline

A map of the named datasets, from C4 to RL environments: [[du-lieu]].

1. **Collect**: Common Crawl, books, code, papers, forums.
2. **Extract text**: drop HTML, menus, ads (trafilatura).
3. **Identify language**: fastText.
4. **Rule-based filters**: too short, too many odd characters, repeated lines (C4 and Gopher rules).
5. **Deduplicate**: exact match, MinHash ([[tien-xu-ly]]), semantic. Duplicates cause memorization.
6. **Model-based quality filters**: FineWeb-Edu uses an "educational value" classifier; DCLM is similar.
7. **Decontaminate**: remove passages that share n-grams with test sets.
8. **Personal data, safety, licences.**
9. **Mix proportions**: code, maths, languages. DoReMi optimizes the mix automatically.
10. **Pack**: join documents into fixed-length sequences separated by an end token.

**Synthetic data** (Phi, Cosmopedia, Nemotron): an LLM rewrites or writes new text. Powerful, but prone to low diversity; training repeatedly on your own output without real data leads to **model collapse**.

**The right to use data.** Being able to read something does not mean being allowed to use it. Three layers to check separately: the work's **licence** (open source has conditions too), the site's **terms**, and **robots.txt** (a signal to crawlers, a convention rather than a technical lock). Laws on training with copyrighted works differ between countries and are changing. Collections made only of public-domain or openly licensed text (Common Pile) exist for this reason. Good practice: record the source and licence of **every document** at collection time, so it can be removed later.

## Scaling laws

Loss falls as a **power** of resources, so regularly that it can be predicted before the run:

$$L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}$$

::math::
**Meaning.** Loss = the part **nobody can avoid** ($E$) + the part due to a **model that is too small** + the part due to **too little data**.

**Why.** Measurements show that each doubling of $N$ shrinks the second part by the same ratio; that is exactly the power law $1/N^\alpha$. The two parts are separate, so raising only one makes the other a bottleneck: both must grow.

**Example.** With $\alpha=0.3$: a model twice as large leaves $2^{-0.3}=81\%$ of the second part; 10 times larger leaves 50%. Halving it costs 10 times more, which is why progress is so expensive.
::endmath::

$N$ parameters, $D$ tokens, $E$ the irreducible entropy of language. Cost is $C\approx6ND$ FLOP.

- **Kaplan 2020**: favour bigger models.
- **Chinchilla 2022**: grow both sides together. Rule of thumb: **20 tokens per parameter**.
- **Practice since 2023**: "over-train" (LLaMA 3 8B: 15 trillion tokens, nearly 1,900 per parameter), because a small model is cheaper to use forever after.

**By hand:** a budget of $C=10^{23}$ FLOP. $C=6N\cdot20N=120N^2$, so $N=\sqrt{10^{23}/120}\approx29$ billion parameters and $D\approx580$ billion tokens.

::play scaling::

::code 1::

> **Pitfall, and a lesson in replication:** the coefficients printed in the Chinchilla paper ($E=1.69, A=406.4, \alpha=0.34, B=410.7, \beta=0.28$) give ratios of 50–120, not 20. [Besiroglu et al. (2024)](https://arxiv.org/abs/2404.10102) refitted the data, found the published fit was off, and their coefficients (used in the code above) do give about 20. Try plugging the old numbers in.

## Emergent abilities?

Some abilities seem to appear suddenly as models grow. Schaeffer (2023) showed that much of this comes from **discontinuous metrics**: you score only if all 10 digits are right. If per-digit accuracy rises smoothly from 0.8 to 0.98, the chance of getting all 10 jumps from 0.11 to 0.82.

::code 2::

::more Reading more text with the same compute::

Part of BPE's advantage over bytes is simply that the **sequence is shorter**: each unit of compute reads more text. **Token superposition** (TST, [Nous Research 2026](https://nousresearch.com/token-superposition)) pushes this further, during training only:

1. **First 20–40% of the steps**: gather $s$ neighbouring tokens into a bag, **average their embeddings**, and predict the next *bag*, order ignored.
2. **The rest**: train token by token as usual. The final model is no different from an ordinary one.

::code 3::

The authors report reaching the same loss 2–3 times faster in wall-clock time, tested up to 10B parameters (1B active). The hidden condition: you need **plenty of data**, because the same compute reads more tokens. Languages with little text, which is most of them, do not get this benefit.

::end::

## During training

- **Mixed precision**: bf16 for most things; FP8 since DeepSeek-V3.
- **Hyperparameters**: AdamW or Muon, warmup, cosine or WSD, gradient clipping at 1.0.
- **MTP** (multi-token prediction): an extra head predicts $t+2$ for a denser signal, later reused as a drafter ([[speculative]]).
- **Context curriculum**: short first, longer later.
- **Monitor**: gradient norm, loss per data source, held-out perplexity.

**Midtraining / continued pretraining**: keep training on a specific domain (medicine, law, Vietnamese). The risk is **catastrophic forgetting**; mix back 10–30% of the original data.

::more When the loss spikes: how to read the curve::

Every large run has moments when the loss jumps. [Stas Bekman's handbook](https://github.com/stas00/ml-engineering/blob/master/training/instabilities/training-loss-patterns.md), written from the experience of training BLOOM and IDEFICS, names three kinds:

| Curve | Usual response |
|---|---|
| Spikes and **returns at once** | keep going |
| Spikes and **returns slowly** | watch it; look at the data around that point |
| Spikes and **never fully returns**, or drifts upwards | stop, go back to an earlier checkpoint, skip that stretch of data, lower the learning rate |

- Common culprits: a pocket of junk data or uneven shuffling. But the batch just before the spike often looks normal, because the problem had been building for many steps.
- **An unusually low loss after a restart** is a bug too: the data loader is feeding the model text it has already seen.
- Save checkpoints often enough, log every intervention, and read other people's public logbooks before starting your own run.

::end::

```quiz
Q: Which conclusion of Kaplan did Chinchilla correct?
A: Kaplan favoured growing the model; Chinchilla showed data must grow in proportion, about 20 tokens per parameter.
Q: Why do people deliberately over-train relative to Chinchilla?
A: Chinchilla only optimizes training cost. A smaller model trained on more data is cheaper to serve in the long run.
Q: Why deduplicate?
A: Less memorization, no wasted compute, less leakage of test sets and personal data.
Q: Why can an exact-match metric create an illusion of "emergence"?
A: It is a power of per-step accuracy, so smooth per-step improvement looks like a jump in the final result.
```
