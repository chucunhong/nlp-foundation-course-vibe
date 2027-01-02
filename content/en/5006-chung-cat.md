---
title: Knowledge distillation and on-policy distillation
---
A large teacher trains a small student. From a compression trick (2015), distillation has become a pillar of post-training in 2026.

## Logit distillation

A hard label says "the answer is cat". The teacher's distribution says "cat 0.8, tiger 0.15, car 0.0001": it also reveals **how similar** classes are ("dark knowledge"). Hinton 2015 raises the temperature to expose the tail:

$$\mathcal L=T^2\,D_{KL}\big(p_{teacher}^{(T)}\,\|\,p_{student}^{(T)}\big)$$

::math::
**Meaning.** It measures how far the student is from the teacher after both distributions have been **softened** by the temperature $T$.

**Why.** $T>1$ lifts the secondary answers, so the student sees what the teacher considers "nearly right". Softening also shrinks the gradient by about $1/T^2$, so we multiply by $T^2$ to keep the pull unchanged.

**Example.** Teacher logits $(5,3,0)$ for cat, tiger, car. $T=1$: 88%, 12%, 0.6%. $T=3$: 59%, 30%, 11%. The second version says far more clearly that a tiger is closer to a cat than a car is.
::endmath::

## Forward or reverse?

A small student cannot match the teacher everywhere and must choose: forward KL **covers all modes** (even saying what the teacher would not), reverse KL **commits to one mode** (says less, but surely). For text generation reverse KL usually fits better (**MiniLLM**).

::play kl::

::code 1::

## The problem with off-policy distillation

Train the student on the **teacher's** sentences. At run time it writes its **own**, makes a small mistake, lands in a situation it never saw, and errors compound. Imitation-learning theory (DAgger): error grows like $O(\epsilon T^2)$ with length, versus $O(\epsilon T)$ when learning on your own trajectories.

## On-policy distillation (OPD)

1. The student writes an answer itself.
2. The teacher reads it and judges **every token**: what would I have written here?
3. Minimize the KL (usually reverse) between student and teacher on that very text.

Origin: **GKD** (2023). Compared with RL: RL gives one number for the whole answer; OPD gives a signal at every token, so it learns much faster. The price is needing a good teacher. Qwen3 and many later models use OPD.

::code 2::

**Early tokens are worth more than late ones.** The longer the student writes, the further it drifts from what the teacher knows, so the feedback near the end is less reliable. In a 2026 experiment ([2606.22600](https://arxiv.org/abs/2606.22600)), using only the **first 30% of tokens** performed on par with using all of them, while using only the last 30% barely taught anything. **IW-OPD** gives each token a weight that shrinks with the teacher–student discrepancy accumulated before it.

::more Many constraints at once: CC-OPD::

**Many constraints at once: CC-OPD** ([Zheng 2026](https://arxiv.org/abs/2609.27421), EMNLP Outstanding Paper). When a prompt has ten requirements ("under 100 words", "no commas"…), the signal of each one gets diluted. The method **removes one requirement at a time** from the teacher's prompt and measures how each token's probability changes. Tokens that change a lot are the ones that requirement decides, so they earn extra reward. No external checker is needed.

::end::

## On-policy self-distillation (OPSD, 2026)

No larger teacher needed: **the same model given extra information** (a worked solution, error feedback, hints) teaches itself without that information. Combined with GRPO this gives **SDPG** and relatives: RL says right or wrong, self-distillation says where it went wrong.

Two concrete recipes, which differ in the extra thing shown:

- **SDFT** (arXiv [2601.19897](https://arxiv.org/abs/2601.19897)): show **a worked example**. Used in place of SFT when all you have is demonstrations. Because the model learns on its own words, it forgets less of what it knew.
- **SDPO** (arXiv [2601.20802](https://arxiv.org/abs/2601.20802)): show **the error message** from the previous attempt, for example from running code. A score of 0 only says "wrong", while the error message says where.

## When OPD fails

- **The teacher grades words, not outcomes.** Lower KL does not mean better answers: the student can shrink to short or repetitive text with low reverse KL. Always track the real score and the length.
- **The teacher gets lost.** When the student writes a poor opening, the teacher must judge in a place it has never been, so its advice is less reliable. A teacher that aces exams may not be good here, and a teacher far stronger than the student is not always better.
- **One-sided signal.** Scoring only the tokens written says *don't write this*, not *what to write*. Add the teacher's top-k probabilities.
- **Several teachers**: one specialist per area (**MOPD**). Pitfall: equal numbers of questions are not equal numbers of tokens; areas with short answers are barely trained.

::more Measuring OPD without fooling yourself::

**Measuring OPD without fooling yourself** (summarized from the survey cited below):

- **Measure pass@k, not only pass@1.** A student can match on the first try yet fall well behind when allowed 16 tries: it has lost the alternative solution paths. This does not happen in every setup, so measure it.
- **Is it really the teacher?** One study penalized only the least likely fifth of the student's tokens with a fixed coefficient, **with no teacher**, and reproduced the OPD result it was testing. So always include a "no teacher" baseline. The finding covers losses on sampled tokens, not matching the full distribution.
- **Measure after the next stage.** If RL follows, the score right after OPD is not enough to choose by: the ranking of forward and reverse KL can flip once RL is done.
- **Count the full cost**, including making the teacher.
- **A dirty teacher makes a dirty student.** A backdoored teacher plus prompts containing the trigger can pass bad behaviour to the student while ordinary safety tests improve.

::end::

**Combining with RL.** Running them in sequence (OPD first to reach a good region, then RL with verifiable rewards) is often simpler than mixing two losses. Cost is the main reason OPD is popular: the Qwen3 report gives about 1,800 GPU hours for the OPD stage of the 8B model, versus 17,920 for RL. The survey [2604.00626](https://arxiv.org/abs/2604.00626) classifies hundreds of variants.

::more Two stories from practice (Together AI, late 2026)::

- **The student copies the teacher's vices too.** A [complete MOPD recipe](https://www.together.ai/blog/multi-teacher-on-policy-distillation) merged three experts into one 27B model that trails each expert by at most 1.5 points. But the instruction-following teacher had learned a reward hack, and the student learned it as well. Read each teacher's outputs **before** merging.
- **Teaching Lao erased Thai.** Qwen3.8-27B answered in Thai when asked for Lao. [Distilling from Kimi](https://www.together.ai/blog/distilling-kimi-into-qwen) fixed Lao within 25 steps, but Thai collapsed. Mixing in about 1,000 Thai translations from the teacher kept both. Because the two models have different tokenizers, they had to distil off-policy. The lesson: **always measure the neighbouring skill** of whatever you are teaching.

::end::

## Other kinds

| Kind | Examples |
|---|---|
| Sequence-level (black box) | SFT on the teacher's text: Alpaca, R1-Distill |
| Feature-level | match hidden states, attention maps: TinyBERT |
| Across tokenizers | ULD, substring alignment |
| Multiple teachers | each specialist teaches one area |
| Across architectures | teach a hybrid model from an attention model |
| For speed | teach a drafter ([[speculative]]) |

> **Legal note:** many providers' terms forbid using outputs to train competing models. Check before distilling from an API.

```quiz
Q: What is "dark knowledge"?
A: The information in the teacher's small probabilities: how similar the wrong answers are to the right one.
Q: How does reverse KL make a student behave when it cannot match both modes?
A: It commits to one mode (usually the largest) instead of spreading over regions the teacher never uses.
Q: How does OPD differ from SFT on the teacher's answers?
A: The student learns on text it generated itself, so it learns in the states it will actually meet at run time.
Q: In on-policy self-distillation, who is the teacher?
A: The same model, given privileged information such as the solution or feedback.
```
