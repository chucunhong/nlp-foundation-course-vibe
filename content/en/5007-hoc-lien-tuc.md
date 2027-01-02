---
title: Continual learning, knowledge editing, unlearning and test-time learning
---
A model freezes the day training ends. If it must know more, what do you update, and how do you avoid forgetting?

## Four places to update

| Place | How | Speed | Risk |
|---|---|---|---|
| **Context** | prompts, RAG, memory | instant | limited length |
| **Hidden state** | test-time training, Titans | a few steps | hard to control |
| **Some weights** | LoRA, knowledge editing | minutes–hours | side effects |
| **All weights** | continued pretraining, fine-tuning | days | **catastrophic forgetting** |

Rule: try from the top down. Most "update its knowledge" needs are solved by context.

## Catastrophic forgetting

Learning task B drags the weights out of the region that suits task A. Three families of remedies:

- **Replay**: mix in 5–20% old or self-generated data. Simple, and the first thing to try.
- **Constraints**: EWC penalizes changes to important parameters, $\frac\lambda2\sum_iF_i(\theta_i-\theta_i^A)^2$ where $F$ is Fisher information; or distil to preserve old outputs.
- **Separate parameters**: one LoRA per task; project gradients orthogonally to old directions (O-LoRA).

::math::
**Meaning.** $\theta_i^A$ is the weight after learning the old task A. $F_i$ is how important weight $i$ is for A. Every weight is tied to its old place by a **spring**, stiff for important weights.

**Why.** Forgetting happens when important weights are pulled away. Freezing everything prevents new learning; a penalty scaled by $F_i$ leaves unimportant weights free. $F_i$ measures sensitivity: if a small shift changes A's loss a lot, the weight matters.

**Example.** $\lambda=2$, and two weights both move by 0.5. The one with $F=10$ pays $10\cdot0.25=2.5$. The one with $F=0.1$ pays $0.025$. The model will learn the new task with the second weight.
::endmath::

::code 1::

::play forget::

Training on B alone makes A drop. EWC keeps A best but learns B less well; replaying 60 old examples does the reverse. Nothing is free: $\lambda$ (5 here) and the number of replayed examples are **dials** between remembering and learning. Change them and rerun. Compare the two methods at the same score on B, not at one arbitrary setting.

## Knowledge editing

ROME and MEMIT locate the MLP layer holding a fact and apply a rank-1 update. Grade three aspects: **efficacy** (the original question), **generalization** (other phrasings), **locality** (nothing else changes). Weaknesses: multi-step reasoning often lags behind (edit "prime minister of X" and "spouse of the prime minister of X" stays old), and thousands of edits damage the model. For products, RAG is almost always better.

## Unlearning

Motivated by privacy, copyright and safety. Methods: raise the loss on data to forget (easily wrecks the model), **NPO** (a steadier version based on DPO), scrambling representations (RMU). Evaluation: TOFU, MUSE, WMDP. Warning: most merely **hide** knowledge; light fine-tuning or even quantization can bring it back. The most certain way is still retraining without the data.

::more Auditing forgetting::

The natural approach is to compare the outputs of the "unlearned" model with those of a model retrained without that data. But two models retrained **on the same data** also differ, so a test for "any difference" always raises false alarms. [Google's proposal](https://research.google/blog/new-framework-for-auditing-machine-unlearning/) (2026) is to ask a **relative** question: is this model closer to the retrained one, or to the original?

::end::

## Test-time training

A **TTT** layer replaces the hidden state with a small model updated by gradients **while reading**. DeltaNet is the one-step case ([[tuyen-tinh]]); **Titans** add a memory that learns according to "surprise". Broadly, linear attention, TTT and fine-tuning lie on one spectrum that differs in **how often updates happen**.

::more Sleeping to remember::

The [sleep framework](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/) (Google, October 2026) splits a model's life into two phases. *Awake*: take in data and hold it temporarily in the context and in fast-updating memory blocks. *Asleep*: unlock extra low-rank experts, **distil** the short-term memory into them, clear the temporary part, then "dream": generate practice data, filter it by gradient and keep learning. Four older techniques (MoE, distillation, rehearsal, RL) arranged into one cycle. The results are the authors' own.

::end::

::more Evolution strategies: learning without gradients::

**Evolution strategies (ES)**: add Gaussian noise to the weights to get $N$ slightly different copies, score each copy, then move the weights toward the noise that scored well:

$$\theta_{t+1}=\theta_t+\frac{\alpha}{N}\sum_{i=1}^{N}Z_i\,\epsilon_i,\qquad Z_i=\text{standardised score of copy }i$$

::math::
**Meaning.** Try $N$ copies, each shifted by a little randomness $\epsilon_i$. Follow the shift of copies that score well ($Z_i>0$) and go against that of copies that score badly.

**Why.** If shifting one way tends to raise the score, that way is uphill. Averaging many tries estimates the slope without any derivative.

**Example.** $\theta=1$, two copies: shift $+0.1$ gets $Z=+1$, shift $-0.1$ gets $Z=-1$. With $\alpha=0.5$: $\theta=1+\frac{0.5}2(0.1+0.1)=1.05$, a move to the better side.
::endmath::

It needs only forward passes, no backpropagation, and the score can be anything you can measure. The price: a very noisy gradient estimate. [OpenAI](https://arxiv.org/abs/1703.03864) tried the idea for RL in 2017, and since 2025 it is used again, now on LLMs.

**Population serving** ([BAIR](https://bair.berkeley.edu/blog/2026/12/21/population-serving/), 12/2026) runs ES during deployment: each group of users meets a slightly different copy, their feedback is the score, and the copies are merged from time to time. Unlike GRPO, each question needs only **one** answer. The authors report that the model still learns when many verdicts are flipped, but forgets a lot (up to 29 points on one benchmark); pulling the weights 0.5% back toward the original after each merge prevents most of it. This is a simulated experiment, not yet a real system.

::play es::

::code 2::

Randomly wrong verdicts only slow learning down. **Systematically** wrong ones (users who enjoy flattery) are different: ES will learn exactly that.

::end::

## Continued pretraining for a new domain or language

1. Mix new data with some general data. 2. Small learning rate, slow warm-up. 3. Measure old abilities too. 4. Start from the **base** model, then redo SFT/RL; or transfer the "chat" part by adding weight vectors ([[peft]]).

```quiz
Q: What are the three families of remedies for catastrophic forgetting?
A: Replaying old data, constraining weight changes (EWC, distillation), and separating parameters per task.
Q: On which three aspects is knowledge editing graded?
A: Efficacy on the original question, generalization to other phrasings, and locality: unrelated knowledge unchanged.
Q: Why is unlearning hard to trust?
A: Many methods only hide knowledge; light fine-tuning or small changes can bring it back.
```
