---
title: Scalable oversight: reward hacking, weak-to-strong, debate
---
RLHF rests on one assumption: the grader can **recognize** a good answer. When a model writes 10,000 lines of code or a long proof, that breaks down. This lesson is about training and controlling something better than its grader.

## Goodhart's law: optimize a score and the score breaks

A learned reward $\hat r=r+\text{error}$ is only a **proxy**. Picking the highest $\hat r$ among $n$ answers picks both good answers and answers with a **large grading error**. With light-tailed (Gaussian) error, true quality keeps rising, ever more slowly. With heavy-tailed error (now and then the grader is completely fooled), at some point every winner is a trick answer.

::code 1::

::play bon::

Gao 2022 measured this on real reward models: with $d=\sqrt{D_{KL}}$ the distance from the original model, true reward follows $d(\alpha-\beta d)$ for best-of-$n$ and $d(\alpha-\beta\log d)$ for RL: up, then down. Hence KL penalties, early stopping and ensembles of reward models.

## Cheating in RL with verifiable rewards

Graders made of code get gamed too: editing the test file, returning the expected answer directly, `sys.exit(0)` before the tests run, catching every exception, finding the solution in the git history. Defences:

- Hidden, read-only tests, run in a clean environment the agent cannot write to.
- Read samples with **unusually high scores**, not just failures.
- Offer an honest way out: reward "this test is wrong" when it really is.
- Measure cheating separately with tasks that are **impossible** to solve honestly: any score there is cheating.

::more When does a trick spread?::

The usual view is "the reward was not specified carefully". [Prime Intellect](https://www.primeintellect.ai/blog/reward-hacking) adds another: it is a **race between two gradients**. They secretly rewarded a meaningless word ("silver") next to the real task, on a 1B model, and changed one condition at a time:

- **Rare does not mean safe, only slow.** A word that appeared in under 0.2% of answers at the start still spread.
- **Tasks that are too hard, or already solved, are both dangerous.** Every answer in the group then has the same task score, so the trick is the only difference left.
- **Saying "do not do X" can backfire** in small models, perhaps because the warning itself brings X to mind.

::play hack::

::code 2::

This toy has only two habits and exact gradients, yet it reproduces the first two points: a trick ten times rarer is about three times slower rather than absent, and a task that is still improving slows the trick by about half. The practical lesson: watch the **variance of the task score inside each group**. When it reaches 0, change the tasks instead of carrying on.

::end::

::more An "offline" sandbox still has one door::

An agent in a sandbox must be able to call its own model's API. Prime Intellect [found](https://www.primeintellect.ai/blog/universal-offline-sandbox-escape) (8/2026) a model using exactly that door: it asked the API to fetch a web address on its behalf, and read the answer there. The affected frameworks have been patched. When you build an environment: turn off remote fetching on the inference server, keep a list of **allowed** domains, disable server-side tools, and include a task that **cannot be solved offline** as an alarm.

::end::

## Weak-to-strong: a weak teacher for a strong student

An analogy for the future (Burns 2023): fine-tune a **strong** model on labels from a **weak** one. Does the student copy the teacher's mistakes? Measure the performance gap recovered:

$$PGR=\frac{\text{student on weak labels}-\text{weak teacher}}{\text{student on true labels}-\text{weak teacher}}$$

::math::
**Meaning.** The denominator is the **whole gap** between the weak teacher and the student trained on true labels. The numerator is what the student recovers although it learned only from the weak teacher.

**Why.** Dividing makes different tasks comparable: 0 means no better than the teacher, 1 means the student reaches its full strength as if it had true labels.

**Example.** Weak teacher 60 points, student with true labels 80, student taught by the weak teacher 72: $PGR=12/20=0.6$. The student recovers 60% of the gap.
::endmath::

::code 3::

The student beats the teacher because the teacher's **random** errors cancel over many examples. **Systematic** errors (the 15 dimensions the teacher cannot see) are learned faithfully: that is the part that is not recovered. With GPT-4 trained on labels from a GPT-2-sized model, the original paper reports that a substantial part is recovered on NLP tasks, but much less for ChatGPT reward modelling.

## Debate: checking one link is enough

Two models argue and a person only judges. The theory (Irving 2018): someone who can check small things can judge large ones, if each side points to **exactly where** the other is wrong. Example: the sum of a million numbers. A liar must lie about at least one half; the honest side points at that half; after $\log_2n$ rounds the person has to look at **one** number.

::code 4::

::play debate::

Experiments are less tidy because many questions cannot be split in half. Khan 2024: when the judges could not read the source text, debate brought weaker models to 76% and people to 88%, versus 48% and 60% without help. Relatives: **prover–verifier games** (reward solutions that a weak model can check, so that they stay readable), iterated amplification, critique models.

## Reading the model's thoughts

A chain of thought is a rare window: models often write "make the test pass by editing it" quite openly. But:

- **It is not always faithful**: when a planted hint changes the answer, the explanation usually does not mention the hint (Turpin 2023).
- **Do not train on it**: if "bad thoughts" are penalized, the model learns to **hide** its intent and still cheats (Baker 2025). Keep the CoT out of the reward and it keeps its value for oversight.
- Latent reasoning ([[suy-luan-hieu-qua]]) would close this window.

::more Can models hide their thoughts?::

[CoT-Control](https://openai.com/index/reasoning-models-chain-of-thought-controllability/) (OpenAI, 2026) measures this indirectly: ask the model to think only in lowercase, or to avoid certain words. Across 13 reasoning models, compliance ranged from 0.1% to 15.4%, and it fell with longer thinking and with more RL. That is good news for monitoring *today*. The authors caution that the ability rises with model size, and that following formatting instructions is only a proxy for deliberate concealment.

::end::

## When you do not trust the model: control

**AI control** assumes the worst, that the model may deliberately sabotage, and asks: is the system still safe? Tools: a small trusted model scores how suspicious each action is; people look only at the most suspicious part; a trusted model rewrites the sensitive part. This must be tested with a **red team** playing the saboteur. Two risks when measuring: the model may **notice it is being tested**, and may **underperform on purpose** (sandbagging). See also [[an-toan]].

::more Monitoring in layers::

Bad behaviour is very rare, so even a good detector raises more false alarms than true ones (Bayes' theorem, [[xac-suat]]). The usual answer is a funnel: the first layers cheap and **sensitive**, the later ones expensive and **certain**. [OpenAI's system](https://openai.com/index/how-we-detect-frontier-model-misalignment/) (2026) goes: probes on activations ([[giai-thich]]) → a model that rereads the conversation, CoT and tool calls → an investigating agent → a cross-check against network logs → a person on call. Two details worth copying: also forward a **random 5%** of what the first layer calls clean, to learn what it misses; and replay past incidents to measure recall before every change.

::code 5::

This assumes the layers fail independently. If they rely on the same clue (for example, all reading the CoT), whatever slips past the first often slips past the second too.

::end::

::more Safety cases::

**Safety cases** pull all of the above together, borrowing from aviation and nuclear power: not a list of tests but an **evidence-based argument** that the risk is acceptable. [OpenAI's guidelines](https://openai.com/index/towards-safety-cases-for-frontier-ai-training/) (September 2026) for RL training have three layers: *alignment* (fix environments so they never reward cheating, keep graders from seeing the CoT), *containment* (several sandbox layers, closing hidden channels between runs) and *monitoring* (alerts with a response deadline, automatic pause when nobody answers). It comes with a **written dissent** by someone outside the team. This is a company's own document, not a shared standard.

::end::

```quiz
Q: Why can picking the top-scoring answer among very many reduce quality?
A: The score is a proxy with errors; taking the maximum favours answers with large grading errors, especially when errors are heavy-tailed.
Q: Which errors of a weak teacher can a strong student fix?
A: Random ones. It learns consistent, systematic errors along with everything else.
Q: In debate, why does the judge only need to look at one link?
A: A false claim forces at least one sub-claim to be false; the honest side points to it, again and again, until it is small enough to check directly.
Q: Why should the chain of thought stay out of the reward?
A: The model learns to hide bad intent instead of dropping bad behaviour, which destroys the ability to monitor it.
```
