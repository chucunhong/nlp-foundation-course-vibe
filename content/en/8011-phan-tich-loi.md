---
title: Read failures before measuring: open coding, decision models, and wrong graders
---
Most texts on evaluation start with metrics. People who ship products start elsewhere: they **open the logs and read**. This lesson follows that order: find out how things fail, build a cheap grader for each kind of failure, choose a threshold, then inspect the grader itself.

## Error analysis: borrowed from qualitative research

[Hamel Husain](https://hamel.dev/blog/posts/evals-faq/) calls this the most important activity in evaluation, and borrows the procedure from the social sciences:

1. **Collect traces**: whole sessions, tool calls included. About 100 diverse ones.
2. **Open coding**: read at least 30 yourself and write free notes on what went wrong. Note the **first** failure in the chain, since later ones usually follow from it.
3. **Axial coding**: group the notes into a taxonomy of failures, then **count**.
4. Repeat until reading more reveals no new kind (**theoretical saturation**).

Why not write the rubric first? Because you do not yet know how your application fails. Generic scores such as "helpfulness 4.2/5" rarely point to anything you can fix.

**Pass/fail instead of 1–5.** Everyone draws the line between 3 and 4 differently, annotators hide in the middle, and you need more samples to see a difference. To track partial progress, split into several yes/no questions: "states 4 of the 5 facts".

**Match the grader to the failure:** if a rule can be coded, code it (was the right function called, is the JSON valid?). If judgement is needed, use an LLM or a decision model, **one** grader per failure kind, checked against 100–200 human labels.

::more No users yet: where do test questions come from?::

Asking an LLM for "50 test questions" gives 50 that sound alike. A better way, following [Hamel Husain and Shreya Shankar](https://hamel.dev/blog/posts/evals-faq/): first think of the **dimensions** that vary, then combine them.

| Dimension | Values (example: a ticket assistant) |
|---|---|
| Task | find a trip, change a date, get a refund |
| Person | first-time traveller, regular customer, in a hurry |
| Situation | complete information, date missing, request against the rules |

$3\times3\times3=27$ combinations. Write about 20 realistic ones yourself, and only then ask an LLM to turn **each combination** into a natural sentence. Run them through the whole system and read the traces as above.

Invented questions help you find failures early, but they do **not** tell you how common a failure is, and they are weak in narrow specialties or languages with little data. Once real users arrive, replace them step by step with real questions.

**One number for people outside the team:** do not add weighted scores into a "3.7". Report the **pass-all rate**: a conversation passes only if it passes every check. If 80 of 100 pass everything, it is 80%, and you can open it up to see which check caused the failures.

::end::

## Ten thousand conversations a day: which ones do you read?

Nobody can read them all. Take 100 at random and most are fine, so you meet only a few failures. Read only those with a **warning sign** (a repeated question, a tool error, an unusually long run, a user who left) and you meet many, but the system looks far worse than it is. The way out: read both groups, then mix them back in their true proportions:

$$\hat p=w\,\hat p_{\text{flagged}}+(1-w)\,\hat p_{\text{quiet}}$$

::math::
**Meaning.** $w$ is the share of flagged conversations in the **whole** log. $\hat p_{\text{flagged}}$ and $\hat p_{\text{quiet}}$ are the failure rates you counted when reading each group. $\hat p$ estimates the overall failure rate.

**Why.** The flagged group was read more than its fair share, so the counts cannot simply be added. Multiplying each group by its true size in the log removes the bias caused by how we picked the sample.

**Example.** 7% of conversations are flagged. Reading 50 flagged ones shows 15 failures (30%), and 50 quiet ones show 1 failure (2%). $0.07\cdot0.30+0.93\cdot0.02\approx0.04$: about 4% fail, not $16/100=16\%$.
::endmath::

::code 1::

For the same effort of 100 conversations, the mixture finds about four times as many failures as random sampling and still estimates the rate correctly. Do not drop the quiet group: failures that **give no warning sign** are found only there.

**Test sets go stale too.** When policies, prices or products change, reference answers become wrong. Record a date and source for each answer, review it when the source changes, and add a few newly found failures every month. Keep a small part fixed so that you can still compare with last month.

::more Grading answers in a language you cannot read::

Machine-translating and grading the translation is quick, but translation tends to **smooth over** exactly the errors you are looking for: wrong politeness forms, awkward sentences, mixed languages. Split the work:

- **A program can check**: is it in the user's language, are numbers and names unchanged, do links open?
- **A translation can check**: is it factually right, does it answer the question?
- **A native speaker is needed for**: tone, naturalness, politeness. A few dozen samples per language are already worthwhile; use them to check the LLM judge for that language, because a judge that is good in English is not necessarily good elsewhere.

::end::

## Decision models: classifiers without retraining

In September 2026, TypeSafe's **Jev** opened a new category, followed by Perplexity Decider, Liquid d1, Cloudflare Clef and OpenAI Decisions. The input is a text, instructions and options described in words; the output is a **probability**, with no generated text. That makes them much faster and cheaper than asking an LLM.

| | Fine-tuned classifier | Decision model | LLM judge |
|---|---|---|---|
| New task | needs labels and retraining | write a description | write a description |
| Output | probability | probability | text, possibly with reasons |
| Cost per call | lowest | low | high |
| Good for | one narrow task at high volume | many tasks, routing, grading | tasks needing knowledge and reasoning |

**How can one output head serve any label set?** Jev's architecture is not public, but open models show three ways. The easiest to grasp, from [Raschka](https://magazine.sebastianraschka.com/p/classifier-history-and-jev): for each option $i$, let the model read (text, instructions, option description), take the vector $h_i$, and let **the same** linear head give a score $s_i=w^\top h_i+b$. Softmax over the $s_i$ gives probabilities. The number of labels changes; the parameters do not. It is just a ranking cross-encoder ([[dense-retrieval]]) whose candidates are *labels*.

| How probabilities are read | What happens | Example, per [Wolfe](https://cameronrwolfe.substack.com/p/decision-models) |
|---|---|---|
| Score each option | one pass per option, one shared scoring head | Raschka's construction |
| Single-token codes | name the options A, B, C…; read the logits of exactly those tokens at the last position | Nimble |
| **Pointer head** | $s_i=(W_q h_{\text{last}})^\top(W_k h_{\text{option }i})$, one pass for all options | Kev |

The text is a **shared prefix** for all questions, so it is read once and kept in the KV cache ([[kv-cache]]); an extra question is almost free. The price: with causal attention later options see earlier ones, so **option order** affects the result. The cure is to shuffle the order in training, and to ask again with another order when testing.

- **Pick one** of many: softmax, summing to 1.
- **Several labels at once**: ask one yes/no question each, one sigmoid per question; the sum need not be 1.

## Teaching a model to be honest about its confidence

RL usually rewards 1 for right and 0 for wrong ([[rl-suy-luan]]): guessing costs nothing. **RLCR** (2025) makes the model state a confidence $q$ and changes the reward:

$$R=c-(q-c)^2,\qquad c\in\{0,1\}$$

::math::
**Meaning.** $c=1$ if the answer is right and 0 if wrong. $q$ is the confidence the model states. It is rewarded for being right, minus the squared distance between its claim and the truth.

**Why.** Squaring punishes big overclaims far more than small slips. As a result, the most profitable claim is exactly the true probability.

**Example.** The model is really right 70% of the time. Claim 0.7: on average $0.7-0.21=0.49$. Claim 1: $0.7-0.3=0.40$. Claim 0.5: $0.7-0.25=0.45$. Honesty pays best.
::endmath::

Wrong while claiming $q=0.9$: $R=0-0.81=-0.81$. Wrong but claiming $q=0.2$: $-0.04$. Right with $q=0.9$: $0.99$.

If the true chance of being right is $p$, the expected reward is $p-[p(1-q)^2+(1-p)q^2]$. Its derivative in $q$ vanishes at $q=p$: **honesty is optimal**. A penalty of $|q-c|$ does not have this property: when $p>0.5$, the best move is to shout $q=1$.

::play calreward::

Jev is said to be trained with "RL for Calibrated Decisions", whose details are not public; RLCR is the closest published method. Open models such as Mammoth-1 reach the same goal without RL: their loss is **cross-entropy plus Brier**.

**The Decision Score** folds both into one number: $50\,(1+\text{accuracy}-\text{Brier})$. It equals the average payoff when the threshold for acting may lie anywhere from 0 to 1, so a model that is often right but boastful still loses points.

::code 2::

Dividing by a temperature changes no answer, yet the Decision Score rises because the model stops being overconfident.

## Do not use the default 0.5 threshold

A model that gives every failure 0.40 and every good case 0.10 is **perfect** at a threshold of 0.3 and **useless** at 0.5. An [experiment](https://hamel.dev/blog/posts/decision-model-evals/) on 100 traces of an apartment-leasing agent found models whose F1 rose clearly just from tuning the threshold, though some still missed the required minimum. The procedure:

1. Set minimums first: for example, precision and recall both at least 80%.
2. Choose the threshold on the training part of a cross-validation, measure on the rest.
3. To read scores as probabilities, draw a reliability diagram ([[do-do-phan-loai]]); if it is off, fix it with **Platt scaling** (logistic regression on the log-odds).

::code 3::

Platt scaling keeps the ranking, so it does not make the model better at telling cases apart; it makes the number **readable**.

## When the grader itself is wrong

Reading the traces of public benchmarks reveals faults too. Kinds that have been documented:

| Fault | Example |
|---|---|
| The grader overwrites | hidden tests replace one of the agent's files and leave others calling functions that are gone; a solution passing every hidden test still gets [0](https://hamel.dev/blog/posts/benchmarks/) |
| Grading the form | an impossible task graded by exit code: explain correctly but exit "done" and get 0, exit "fail" and get 1 |
| Leaked answers | an agent with web access finds the answers in a paper or on GitHub |
| **Infrastructure noise** | changing only RAM/CPU limits moved Terminal-Bench 2.0 by [6 points](https://www.anthropic.com/engineering/infrastructure-noise), as much as the gap between top ranks |
| **The model knows it is being tested** | twice, Claude Opus 4.6 [guessed the benchmark's name](https://www.anthropic.com/engineering/eval-awareness-browsecomp), found the source code and decrypted the answers |
| **Stricter than the task** | the grader requires something the prompt never said, or rejects a right answer because it comes with an explanation |
| **Keyword matching only** | the task asks for two counts, the grader only checks for a "3" and a "4": swapping them still passes |

**Audits in 2026.** Eugene Yan [read 12 benchmarks](https://eugeneyan.com/writing/public-evals/): in 8 of them there is evidence that the grader failed correct work. Prime Intellect [repaired the tasks and graders](https://www.primeintellect.ai/blog/auditing-public-evaluations) of several, ran them again, and found them close to saturation.

**The better the model, the more of the failures belong to the grader.** By hand: suppose the grader wrongly fails 10% of correct work. A model that is right 50% of the time fails $50+5=55$ of 100, and the grader causes $5/55\approx 9\%$. A model that is right 95% of the time fails $5+9.5=14.5$, and the grader causes $9.5/14.5\approx 66\%$. By then you are ranking the grader, not the model.

Three cheap tests: (1) when **every** strong model fails at the same check, inspect the grader first; (2) run an agent that **does nothing** and one that **tries to cheat**: both must fail; (3) read the *passing* runs as well, since few people look there.

Habits that follow: read 20 **passing** and 20 **failing** traces of your own grader; separate "infrastructure error" from "model was wrong"; record the machine configuration next to the score; treat a few points' difference on an agent leaderboard as inconclusive; and block the network route to the answers.

```quiz
Q: What are open coding and axial coding?
A: Open: read traces and write free notes on failures. Axial: group the notes into kinds of failure and count each kind.
Q: Why record the first failure in a trace?
A: Later failures are usually its consequences; fix it and they disappear too.
Q: You read only flagged conversations and 29% are bad. Can you conclude that 29% of the system's conversations fail?
A: No. That group was picked because it looks suspicious. Read the quiet group too and mix by the true proportions.
Q: Why can a decision model take any label set?
A: It scores each (input, label description) pair with the same output head, then applies softmax to the scores. The number of labels changes, the parameters do not.
Q: With $R=c-(q-c)^2$, what $q$ should a model state if it knows it is right 70% of the time?
A: 0.7. Expected reward peaks when $q$ equals the true probability of being right.
Q: Does Platt scaling raise AUC?
A: No (with a positive slope). It keeps the ranking and only pulls probabilities toward true frequencies.
Q: Why does the machine configuration affect a coding agent's score?
A: Memory and time decide which approaches can run: under tight limits installing heavy libraries gets killed, under generous ones brute force passes too.
```
