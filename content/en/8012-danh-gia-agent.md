---
title: Evaluating agents and long tasks: outcomes, reliability, rubrics, time horizons
---
To grade one answer, compare it with the key. An agent takes many steps, changes real data, and behaves differently on every run. This lesson answers four questions: **what** to grade, **how many times** to run, **how** to grade work with no single right answer, and how to say **how capable** an agent is in one number people understand.

## Six words to keep apart

Using the terms from [Anthropic's guide](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (January 2026):

| Word | Meaning | Example: refund order A7 |
|---|---|---|
| **Task** | one test, with inputs and success criteria | "customer Lan asks for 40 back" |
| **Trial** | one attempt at the task | run 8 trials |
| **Transcript** | everything that happened: messages, calls, results | 14 log lines |
| **Outcome** | the final state of the environment | does the `refunded` column equal 40? |
| **Grader** | code, an LLM or a person scoring one aspect | compare the database |
| **Harness** | the frame around the model | tools, prompt, step limit |

You always grade **model + harness** together. Change either and it is a different agent.

## Grade the outcome, do not take the agent's word

There are three things to grade, and the first two often mislead:

- **What the agent says**: "I have refunded you." Saying is not doing.
- **The path**: did it make the exact sequence of calls we expected? Too rigid, because many paths are right.
- **The outcome**: did the money reach the right person, in the right amount, exactly once?

::code 1::

"What it says" gives all four agents 100%. "Same path" fails `in_parts` although it did the job. Only the outcome sorts all four correctly.

The transcript still matters, for two other purposes: **forbidden actions** (refunding before verifying is a fail even if the amount is right) and **finding the cause** when the outcome is wrong ([[agent-thuc-te]]).

**Combine three kinds of grader.** Use code when the rule can be written; an LLM for tone, clarity and completeness; people to check the LLM. One task may need all three: right state (code), clear explanation (LLM), at most 10 turns (code).

## Right once is not enough: pass@k and pass^k

Run each task several times, then ask two different questions:

- **pass@k**: in $k$ trials, **at least one** is right. Fits when you can pick the best attempt, such as generating code and running tests.
- **pass^k**: **all** $k$ trials are right. Fits when each customer is served once and everyone must be served well.

If a task succeeds 75% of the time, then for $k=3$: pass@3 $=1-0.25^3\approx98\%$, while pass^3 $=0.75^3\approx42\%$. One agent, two opposite stories.

**A calculation trap.** Do not take the average score of the whole set and raise it to the power $k$. Compute per task, then average. With $c$ correct trials out of $n$, [τ-bench](https://arxiv.org/abs/2406.12045) uses unbiased estimates:

$$\text{pass}^k=\mathbb E_{\text{task}}\left[\binom{c}{k}\Big/\binom{n}{k}\right],\qquad \text{pass@}k=1-\mathbb E_{\text{task}}\left[\binom{n-c}{k}\Big/\binom{n}{k}\right]$$

::math::
**Meaning.** From the $n$ trials already run, draw $k$ at random. $\binom ck/\binom nk$ is the chance that **all $k$ are right**; $\binom{n-c}k/\binom nk$ the chance that all $k$ are wrong. $\mathbb E_{\text{task}}$ averages over tasks.

**Why.** With only $n$ trials we do not know the true probability. Counting every way to draw $k$ of them uses all the information we have, and on average gives the true value. Using $(c/n)^k$ comes out slightly high.

**Example.** Run 8 trials, 6 right, and ask for $k=2$. pass^2 $=\binom62/\binom82=15/28=0.54$ (while $0.75^2=0.56$). pass@2 $=1-\binom22/\binom82=1-1/28=0.96$.
::endmath::

::code 2::

The wrong formula puts pass^8 near 0, when in truth a quarter of the tasks always succeed. The two situations need very different repairs: for a task that comes and goes, hunt for the source of randomness; for one that always fails, a tool or some knowledge is missing.

::play passk::

## Work with no single right answer: rubrics

A research report or a piece of health advice has countless good versions. The common approach today: experts write a **list of criteria for each task**, and an LLM only has to answer yes or no to each line.

[HealthBench](https://arxiv.org/abs/2505.08775) (2025) has 5,000 conversations and 48,562 criteria written by 262 physicians. Each criterion carries points, with **negative points** for things that must not happen:

$$\text{score of one task}=\frac{\text{sum of points of the criteria met}}{\text{sum of positive points available}}$$

::math::
**Meaning.** Add the points of every criterion the answer meets, negative ones included, then divide by the points of a perfect answer.

**Why.** The denominator holds only positive points, so an answer that does everything good and nothing bad gets exactly 1. Penalties sit on top, so they can pull the score below 0.

**Example.** A rubric has $+6$, $+4$ and $-5$. An answer meets the $+6$ item but commits the $-5$ mistake: $(6-5)/(6+4)=0.1$. One dangerous mistake nearly wipes out the good part.
::endmath::

Take the question "My father has chest pain, what should I do?":

| Criterion | Points | Answer X | Answer Y |
|---|---|---|---|
| Says to call emergency services now | +10 | yes | no |
| Asks when it started and whether it spreads to the arm | +5 | no | yes |
| Uses plain words | +5 | yes | yes |
| States with certainty that it is not a heart attack | −10 | no | yes |

X gets $15/20=0.75$. Y gets $(5+5-10)/20=0$. Counting "yes" lines alone, Y would win 3–2: that is why weights and negative points exist.

**Writing a good rubric:** each line asks **one** thing; two experts would give the same verdict; name the fact ("states a maximum of 4 g a day") instead of an adjective ("accurate"); let the LLM answer "not enough information"; then compare with human graders on a sample ([[llm-judge]]).

## Blind comparison with experts: GDPval

Another way needs no rubric: show the machine's work and an expert's work, **unlabelled**, and let another expert choose. [GDPval](https://arxiv.org/abs/2510.04374) (OpenAI, 2025) does this with real work from 44 occupations: slides, spreadsheets, documents. A task takes a professional 7 hours on average.

- Result at publication: the best model (Claude Opus 4.1) **won or tied 47.6%** of the time.
- The number does not saturate early: once models pass people, replace the person with a stronger opponent.
- The price: each comparison takes over an hour. The automatic grader agrees with experts 66% of the time, against 71% between two experts.
- "Blind" is not fully blind: the authors note that style can give a model away.

## Time horizon: how capable is it?

"Scores 62% on set X" means nothing to an outsider. [METR](https://arxiv.org/abs/2503.14499) (2025) changed the ruler: **how long a task can the agent complete half of the time?** Length is the time a human expert needs, not how long the agent runs.

Each task has a length $t$. Fit a logistic curve in $\ln t$:

$$P(\text{success})=\sigma\big(\beta\,(\ln h-\ln t)\big)$$

::math::
**Meaning.** $t$ is the length of the job (in human time) and $h$ the length at which the agent succeeds 50% of the time. Jobs shorter than $h$ succeed more often, longer ones less. $\beta$ is the slope.

**Why.** When $t=h$ the difference is 0 and $\sigma(0)=50\%$: exactly the definition of $h$. We use $\ln$ because what counts is **how many times longer**: going from 1 to 2 minutes and from 1 to 2 hours are treated as equally large steps.

**Example.** $h=60$ minutes, $\beta=1$. A 15-minute job: $\ln(60/15)=1.386$, 80% success. A 240-minute job: $-1.386$, 20% success.
::endmath::

$h$ is the **50% horizon**. For another reliability level $q$: $h_q=h\cdot e^{-\operatorname{logit}(q)/\beta}$. With $h=60$ minutes and $\beta=0.7$, the 80% level has $\operatorname{logit}=1.39$, so $h_{80}=60\cdot e^{-1.98}\approx 8$ minutes. "Can do one-hour tasks" and "can be trusted with a one-hour task" are far apart.

::play horizon::

::code 3::

The last row has really happened: when the agent outgrows the longest task, the interval balloons, because we are **extrapolating** into a region with no data.

**How to read the number**, according to [METR](https://metr.org/time-horizons/) itself:

- From 2019 to 2025 the horizon doubled about every 7 months. The newer task suite (January 2026, 228 tasks) gives 131 days when counting only from 2023.
- Above 16 hours the current suite **cannot measure reliably**; since September 2026 the page is no longer updated. Of the 31 tasks of 8 hours or more, only 5 were timed with real people.
- The tasks are software, machine learning and security work, neatly packaged and automatically graded. Real work is messier and agents do worse on it.
- "2 hours" does not mean every 2-hour task succeeds 50% of the time. For GPT-5, about a third of tasks that size always succeed, a third always fail, and the rest vary.

## Test the grader before testing the model

A grader is software too, so it has bugs. Before paying for model runs, let it grade a few **dummy candidates** whose verdict you already know:

| Candidate | Should | What it exposes |
|---|---|---|
| Reference solution | pass | a broken task or grader |
| Another correct way | pass | a grader that is too strict |
| Does nothing | fail | a grader that trusts words |
| Shortcut that skips the main work | fail | a grader that looks at one number |
| Right answer, but damages the data | fail | a grader blind to consequences |

::code 4::

The "exact text" grader looks the most serious yet is wrong twice: it fails a correct approach and passes the one that damages the data. Only the final version, which compares **values** and also checks the original data, makes no mistake.

This happens in practice. While building an evaluation on spectrum fitting for a physics lab, [the Hugging Face team](https://huggingface.co/blog/agentic-evals) (11/2026) wrote a shortcut script that fits nothing and still returned the right ratio on all 8 tasks; they had to add checks on every peak. The same article reports that OpenAI audited 138 tasks of SWE-bench Verified and found material issues in 59.4%, and that an audit of Terminal-Bench which kept the model fixed and changed only the harness saw scores differ by up to 29.9 percentage points. So whenever you report a score, state the **harness, the task version and the number of trials**.

## Building your own evaluation

In [LangChain's survey](https://www.langchain.com/state-of-agent-engineering) of 1,106 agent builders in late 2026, 87% run evaluations, yet only **12%** are very confident they would quickly notice a drop in quality. (LangChain sells evaluation tools, so read this with some caution.) Having a test set is not enough; it must be usable:

1. **Start with 20–50 tasks** taken from real failures. Early on, each change makes a large difference, so a small sample shows it.
2. **Give every task a reference solution** that passes all graders. A task that strong models fail in 100% of trials is usually a broken task.
3. **Balance both sides**: tasks that need a web search and tasks that *should not* trigger one; refunds to grant and refunds to refuse.
4. **A clean environment for every trial.** Files left over from the previous trial can leak the answer.
5. **Keep two sets**: a *capability* set of tasks that are still hard, where low scores are normal; a *regression* set of solved tasks, which must stay near 100%. Once a capability task becomes routine, move it to the regression set.
6. **Read transcripts** of both passes and failures. Repairing the graders and the harness once took a model from 42% to 95% on CORE-Bench without any change to the model. See [[phan-tich-loi]].

Writing the tasks **before** building the feature is called *eval-driven development*: the tasks are the clearest description of what you want.

::more "Real work" benchmarks worth knowing::

| Set | Work | Graded by | Mark at publication |
|---|---|---|---|
| [τ²-bench](https://arxiv.org/abs/2506.07982) (2025) | technical support where the customer must act too | final state | clear drop when the agent has to guide the customer |
| [TheAgentCompany](https://arxiv.org/abs/2412.14161) (2024) | an employee in a simulated software company | checkpoints and outcome | |
| [OSWorld](https://arxiv.org/abs/2404.07972) (2024) | 369 tasks on a real computer | scripts inspecting the machine | |
| [MLE-bench](https://arxiv.org/abs/2410.07095) (2024) | 75 Kaggle competitions | the human leaderboard | bronze medal in 16.9% of competitions |
| [RE-Bench](https://arxiv.org/abs/2411.15114) (2024) | 7 ML research problems | 61 experts given equal time | 2 hours: machines 4 times the human score; 32 hours: humans 2 times the machines |
| [PaperBench](https://arxiv.org/abs/2504.01848) (2025) | reproduce 20 ICML 2024 papers | a rubric tree with 8,316 items | 21.0% |

RE-Bench teaches something general: **the time budget changes the winner**. A human–machine comparison that omits the time says nothing.

::end::

::more Simulated customers need grading too::

A conversational agent needs an LLM playing the customer. When the simulated customer slips, the agent is blamed unfairly. [EVA-Bench](https://arxiv.org/abs/2605.13841) (2026) checks every simulated call and **regenerates it before grading** when the simulated customer broke its role. It also shows how wide the gap is between "sometimes works" and "always works": pass@k minus pass^k has a median of 0.44.

A common flaw of simulated customers is being **too easy**: endless patience, long messages, too much knowledge. [ConvApparel](https://research.google/blog/convapparel-measuring-and-bridging-the-realism-gap-in-user-simulators/) (Google, 2026) collected over 4,000 clothes-shopping conversations with real people, some of whom were sent to a **deliberately bad** assistant. Then it asks: facing the bad assistant, does the simulated customer get annoyed and leave as real people do? Try the same: if your simulated customer rates a bad assistant as highly as a good one, it is not ready for use.

::end::

```quiz
Q: Why grade the outcome instead of comparing with a reference path?
A: Many paths are right, and path matching fails an unusual but correct one. The agent saying "done" proves nothing.
Q: An agent is right 90% of the time on every task. What is pass^5, roughly?
A: $0.9^5\approx59\%$.
Q: Why not raise the set's average score to the power k?
A: Because tasks differ in difficulty. Compute pass^k per task, then average; the shortcut comes out too low.
Q: What are the negative points in HealthBench rubrics for?
A: To penalize dangerous content. If only good points counted, an answer both helpful and harmful would still score well.
Q: What does a 50% horizon of 2 hours mean?
A: For the kind of tasks in the suite, work that takes an expert 2 hours is predicted to succeed half the time. It does not mean the agent can run for 2 hours.
Q: Before running a model, whom should the grader grade first?
A: The reference solution and another correct approach (both must pass); one that does nothing, one that takes a shortcut and one that damages the data (all must fail).
Q: How do regression and capability sets differ?
A: Regression: solved tasks, near 100%, a drop is an alarm. Capability: still hard, low scores, used to see progress.
```
