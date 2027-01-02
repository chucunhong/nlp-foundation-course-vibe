---
title: Benchmarks: a map, contamination, and reading leaderboards
---
Benchmarks are the field's shared rulers. They have a life cycle: released, optimized for, saturated, replaced. Understanding that cycle matters more than memorizing names.

## Timeline

| Period | Examples | Measures |
|---|---|---|
| 1990–2010 | Penn Treebank, CoNLL-2003, WMT, TREC | single tasks |
| 2015–2019 | SNLI, **SQuAD**, ARC, **GLUE**, SuperGLUE, WinoGrande | reading comprehension, sentence inference |
| 2019–2022 | HellaSwag, **MMLU**, MATH, BIG-bench, **GSM8K**, HumanEval, TruthfulQA | knowledge, reasoning |
| 2023–2024 | MT-Bench, **Chatbot Arena**, IFEval, **GPQA**, **SWE-bench**, MMMU, LongBench | assistants, experts, engineering |
| 2024–now | yearly AIME, **HLE**, FrontierMath, **ARC-AGI-2**, LiveBench, SWE-bench Pro, Terminal-Bench, τ-bench, BrowseComp, OSWorld, GDPval | agents, real work, contamination resistance |

## By ability

- **Knowledge**: MMLU-Pro, SimpleQA. **Maths**: MATH, AIME, FrontierMath. **Science**: GPQA, HLE.
- **Code**: LiveCodeBench, SWE-bench. **Agents**: see [[agent]].
- **Instruction following**: IFEval, FollowBench. **Long context**: needle, RULER, LongBench, NoCha.
- **Multilingual**: FLORES, Global-MMLU, MMLU-ProX; Vietnamese: VMLU, ViLLM-Eval, VLSP.
- **Safety**: HarmBench, AdvBench, BBQ, AgentHarm.
- **Multimodal**: MMMU, MathVista, DocVQA, ChartQA, Video-MME.

## A dictionary of score tables

Names you meet in papers. The last column is what you need to read the number correctly.

| Name | Asks | Size, format | Reference point |
|---|---|---|---|
| LAMBADA (2016) | guess the last word, needs the whole passage | fill in a word | at release: models below 1% |
| RACE (2017) | reading comprehension from English exams in China | nearly 100,000 questions, 4 options | human ceiling 95% |
| **TriviaQA** (2017) | trivia knowledge | 95 thousand question–answer pairs | run without documents = tests memory |
| Natural Questions (2019) | real questions typed into Google | answers from Wikipedia | answers go stale over the years |
| ARC-Easy / Challenge (2018) | school science | 7,787 questions, mostly 4 options | Challenge = simple lookup gets it wrong |
| OpenBookQA (2018) | science + common sense | about 6,000 questions | people close to 92% |
| CommonsenseQA (2018) | common sense | 12,247 questions, 5 options | people 89% |
| HotpotQA (2018) | combine several documents | 113 thousand questions | many are still solvable from one document |
| **HellaSwag** (2019) | choose the sensible continuation | 4 options | people over 95%; now saturated |
| PIQA (2019) | physical common sense | 2 options | people 95%, chance 50% |
| SocialIQA (2019) | social situations | 38,000 questions, 3 options | chance 33% |
| BoolQ (2019) | yes / no | 2 options | people 90%; always answering "yes" gets 62% |
| DROP (2019) | read, then add, count, compare | 96 thousand questions, F1 | people 96% |
| WinoGrande (2019) | who the pronoun refers to | 2 options | items guessable from statistics were filtered |
| **MMLU** (2020) | 57 subjects | 4 options | chance 25%; some answer keys are wrong |
| MMLU-Pro (2024) | the same, harder | up to 10 options | 16–33 points below MMLU |
| MedQA (2020) | medical licensing exams | 12,723 questions in English | |
| StrategyQA (2021) | yes / no with hidden steps | 2,780 questions | chance 50% |
| TruthfulQA (2021) | commonly misunderstood questions | 817 questions | larger models used to do worse |
| **GSM8K** (2021) | grade-school word problems | 8.5 thousand problems | now close to 100% |
| **MATH** (2021) | competition maths | 12,500 problems; a 500-item subset is common | ask which version |
| BIG-bench, **BBH** (2022) | 204 tasks; BBH is 23 hard ones | many formats | |
| AGIEval, C-Eval, CMMLU (2023) | real exams; the last two in Chinese | multiple choice | |
| **HaluEval** (2023) | detect made-up answers | ChatGPT-generated + human labels | measures *detection*, not the *rate* of fabrication |
| IFEval (2023) | follow machine-checkable instructions | about 500 prompts, 25 types | says nothing about content quality |
| **GPQA** Diamond (2023) | PhD-level science | main set 448 questions; Diamond 198 | whole set: experts 65%, non-experts 34% |
| MathVista, MMMU (2023) | maths on images; 30 subjects with figures | 6,141; 11.5 thousand questions | remove the image and see what score remains |
| OlympiadBench (2024) | olympiad maths and physics | 8,476 problems | |

Scores on sets with different numbers of options are **not directly comparable**. Remove the luck: $\text{corrected}=\frac{\text{accuracy}-c}{1-c}$ with $c$ the chance of guessing right.

::math::
**Meaning.** The first term is the share of right answers and $c$ the part won by blind guessing. The result is the share the model **really knows**: 0 is pure guessing, 1 is knowing everything.

**Why.** Suppose the model knows a share $k$ and guesses the rest: right $=k+(1-k)c$. Solve for $k$ and you get this formula. It treats every guess as blind, so it is only an estimate.

**Example.** 80% right. Four options, $c=0.25$: $0.55/0.75=73\%$. Two options, $c=0.5$: $0.3/0.5=60\%$. 25% right with four options: 0%.
::endmath::

::code 1::

The same 80%, but on PIQA only 60% is real knowledge. And GPQA Diamond has 198 questions: two models 3 points apart **cannot be told apart**.

## How multiple choice is scored

Two methods give different scores for the same model: compare the **log-probability** of each option, or let the model **write** and extract the answer. Number of shots, format and option order all shift results by a few points. Use one harness throughout (lm-evaluation-harness, HELM, lighteval, Inspect).

## Contamination

Test items leak into training data. Signs: high scores on old tests that drop on fresh ones of equal difficulty; the model can recite the question. Detection: long n-gram overlap, comparing items from before and after the data cutoff, rephrasing. Prevention: private tests, continual refresh (LiveBench), templated items (GSM-Symbolic).

::code 2::

::play lucky::

## How leaderboards mislead

- **Cherry-picking**: best of 64 tries against a rival's single try. Read the footnotes.
- **Averaging different scales**: the ranking depends on how you aggregate.
- **Odd harnesses**: an agent score measures the scaffold as well as the model.
- **Arenas**: measure preference and are swayed by style; privately testing many variants and publishing only the best skews them.
- **Goodhart**: when a measure becomes a target, it stops being a good measure.

::code 3::

::more Simpson's paradox: win every group, lose overall::

| | Easy | Hard | Total |
|---|---|---|---|
| Model A | 95/100 = **95%** | 160/400 = **40%** | 255/500 = 51% |
| Model B | 360/400 = 90% | 30/100 = 30% | 390/500 = **78%** |

A is better in **both** groups yet far behind in total, only because A was handed mostly hard questions. Difficulty is a **confounder**: it affects both who gets which question and the score. This happens when comparing models from production logs ([[bandit]]), or when each model skips different questions. The fix: give both the **same questions**, or compare group by group and combine with equal weights. Here equal weights give A 67.5% and B 60%.

::end::

::more Is anonymous really anonymous?::

Voting leaderboards rely on raters not knowing which model wrote which answer. **InterPol** ([Cho & Kim 2026](https://arxiv.org/abs/2603.15220)) trains a style detector that can separate even models of the same family. Whoever can recognize a model can cast votes in bulk to push it up. Treat a voting rank as one signal, never as the only evidence.

::end::

::more Understanding the question, or the person asking?::

**XYBench** ([Yerukola 2026](https://arxiv.org/abs/2609.06842), EMNLP Best Resource Paper) has 8,115 questions built on a misconception, such as "how do I parse XML with regex?". Strong models answer the literal words 75–92% of the time but point to the solution the person needs only 33–71% of the time. Oddly, in multiple choice they pick the better reply: **recognizing** and **doing** are different abilities, so measure both.

::end::

## IRT: not all questions are equal

$$P(\text{right})=\sigma\big(a_i(\theta-b_i)\big)$$

::math::
**Meaning.** The chance of getting question $i$ right depends on **ability minus difficulty**. $a_i$ says how sharply the question separates strong from weak.

**Why.** Ability equal to difficulty gives $\sigma(0)=50\%$. With a large $a$, being slightly above the difficulty makes success nearly certain, so the question separates well. With $a$ near 0 everyone does the same, and the question can be dropped.

**Example.** A model with $\theta=1$. Easy question $b=0$, $a=1$: 73%. Hard question $b=3$: 12%. Easy but sharp, $a=2$, $b=0$: 88%.
::endmath::

$\theta$: model ability, $b_i$: difficulty, $a_i$: discrimination. This allows choosing 100 questions that nearly reproduce the result of 14,000 (tinyBenchmarks).

> **Does the conclusion depend on how the experiment is set up?** A NeurIPS 2026 runner-up reran 1,134 variants of studies on bias in résumé screening: changing **one** design choice reversed the original conclusion up to 26% of the time in some settings. Try several reasonable setups and report the whole range.

::more Several abilities at once: multidimensional IRT::

One question may need both safety and reasoning, so replace $a_i\theta$ with the dot product $a_i^\top\theta$. [BenchMIRT](https://huggingface.co/blog/allenai/benchmirt) (Ai2, September 2026) fits this model to 100 LLMs and more than 34,000 questions from 16 benchmarks. Without being told, it found two axes: safety and general reasoning. Some surprises: BBQ (bias) follows **reasoning** more than safety; on WMDP stronger reasoners score *lower*, because that set counts knowing dangerous facts against the model. Keeping 10% of the questions is enough for nearly the same ranking. The lesson: a benchmark's name is not what it measures.

::end::

::more Adaptive testing::

Once you know how hard each question is, do not ask at random: a question that is far too easy or too hard tells you almost nothing. The information in a question is $P(1-P)$, largest when the model has a 50% chance. So estimate the ability, pick the question whose difficulty is closest, ask, and estimate again. [HELM](https://crfm.stanford.edu/2025/06/04/reliable-and-efficient-evaluation.html) (Stanford) has published precomputed difficulties for 22 datasets.

::play cat::

::code 4::

The gain becomes clear after a few dozen questions: the same error needs fewer of them. Two warnings: difficulties must be measured beforehand on many models, and if the questions leaked into the training data, adapting will not save you.

::end::

::more How many raters per item?::

You can afford 3,000 ratings: 3,000 items × 1 person, or 300 items × 10 people? [Forest vs Tree](https://research.google/blog/building-better-ai-benchmarks-how-many-raters-are-enough/) (Google, 2026) ran simulations on real toxicity and safety data:

- If you only need to know whether a model matches the **majority view**, more **items** help more.
- If you need the **spread of opinion** ("7 out of 10 people find this offensive"), add **people**; 3–5 are often not enough, aim for more than 10.

::code 5::

In this simple simulation, measuring the "share of opinion" works best at about 3–5 people, not above 10. The best number depends on the data and the metric; what is certain is the **direction**: measuring the spread of opinion needs more people per item than measuring the majority.

Disagreement between annotators is mostly not noise to erase but information. Store **every vote**, not only the final label ([[do-do-phan-loai]] covers measuring agreement).

::end::

::more Measuring the ability to do research::

Two benchmarks from December 2026 show how tasks are built now that quiz-style tests are saturated:

| | [FrontierCS 2](https://bair.berkeley.edu/blog/2026/12/03/fcs2/) | [FantasticML](https://bair.berkeley.edu/blog/2026/12/05/fantasticml/) |
|---|---|---|
| Task | delete a paper's contribution from its repo and have the agent write it back | a **research question**, with many competing methods reproduced (median 10) |
| Pass | beat the authors' code on **every** metric and every hidden workload | beat the best method, with experts reading the result |
| Self-reported result | the top model passes 28 of 48 | agents beat the bar on nearly every task, but mostly by combining known techniques |

Three lessons for your own tasks: (1) keep the grader and the reference on another machine, out of the agent's reach; (2) **require every criterion** instead of averaging, because an average hides a drop; (3) you are grading the harness too: the same model in another harness is another agent.

::end::

## Your own test set

Worth more than any leaderboard. 50–200 cases from real work with clear answers, kept private, extended whenever a new failure appears. Run it every time you change model or prompt.

```quiz
Q: Why can two reports give different MMLU scores for the same model?
A: Different scoring (log-probability or generation), number of shots, prompt format, and answer extraction.
Q: Name one way to detect contamination.
A: Compare scores on items from before and after the data cutoff at equal difficulty, or look for long n-grams shared with training data.
Q: What does picking the best of 20 variants cause?
A: An inflated score from selecting luck, even when all variants are identical.
Q: What is Goodhart's law for benchmarks?
A: Once the score becomes the optimization target, it stops reflecting true ability.
```
