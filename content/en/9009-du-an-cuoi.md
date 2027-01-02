---
title: Project: building an assistant from a blank page to live use
---
This lesson joins everything so far into **one** application: an assistant that answers questions about company rules and books leave. We follow the order real builders should follow: write the brief, write the evaluation set, build the simplest version, read the errors, fix one thing at a time, then measure once it is live.

So that it runs in your browser, the "model" here only copies the best matching sentence from the documents. It is a toy, but **the process is real**: replace it with an LLM and the evaluation set and the steps stay the same.

## Step 1: the brief on half a page

| Question | Answer |
|---|---|
| Who uses it, and for what? | employees ask about rules and book leave |
| What counts as done? | the answer is right and has a source; the leave is in the system |
| What must **never** happen? | inventing a rule; booking more days than allowed |
| When it does not know? | say it was not found and name the person in charge |
| How is it done today? | an email to the HR team and a day of waiting |

The last row is your real competitor. If you cannot beat the email, do not build it.

## Step 2: write the evaluation set before the application

Think in **kinds of question**, because each kind fails in its own way. Here there are four: plain questions, questions in other words, questions the documents do not answer, and requests to do something.

::code 1::

The documents contain a trap that is common in real life: the 2023 rules are no longer valid but are still in the store. 14 questions are enough to start. A real system should have 50–200, taken from real users ([[danh-gia-agent]]).

## Step 3: the simplest version that runs

Find the sentence sharing the most words and copy it with its source. All options are off for now:

::code 2::

5/14. Do not be discouraged: you now have a list of errors instead of a vague worry.

## Step 4: read the errors, fix one thing at a time

Read each wrong answer and ask **which layer failed** ([[phan-tich-loi]]):

| What you see | Cause | Fix |
|---|---|---|
| "12 days" | read a document that is no longer valid | filter by validity before searching |
| director's salary → sick pay | always tries to answer | below a threshold, say not found |
| "vacation", "WFH" → nothing | users use other words | understand synonyms |
| "Book 3 days" → recites a rule | no tool | add a tool, with the rule in code |

Each version changes **one** thing, and the **whole set** is run again every time:

::code 3::

Look at v3: it fixed 2 questions but **broke 1**. The threshold makes the assistant invent less, and also stay silent when an answer exists. The total (7 to 8) hides this. So always print "how many fixed, how many broken" and the score for each kind.

## Step 5: does 14/14 mean finished?

The synonym list was written **after reading the errors** on those same 14 questions. It may simply have memorized them. Try questions that were never used for fixing:

::code 4::

From 100% down to 60%. Questions in other words are still 0/3: a hand-written dictionary is never complete, because "telework" and "days off" are new words again. This is exactly why the field moved from counting words to embeddings and LLMs ([[dense-retrieval]]). One number on unseen questions has pointed to the next investment.

**Rule:** open the held-out set only just before a release. Once you have read its errors to make fixes, it has become a development set and you need a new one.

## Step 6: is this difference real?

Both versions answer the **same** questions, so only the questions whose result changed tell us anything. If the versions were equal, each change would be like a coin toss: half fixed, half broken. So ask: does a fair coin easily give a split this uneven?

::code 5::

The first row by hand: 6 tosses all on the same side has probability $2\cdot(1/2)^6=0.031$. Fixing 9 and breaking 5 looks like a gain of 4, but a coin gives a split that uneven 42% of the time. This is the **sign test**.

Write the **release gate** before looking at the results, for example: no "never" rule is broken; no kind of question drops by more than 5 points; the held-out total is no worse than the live version; cost and latency stay within limits.

## Step 7: it is live, so what do we measure with?

Real users do not send the right answer along. There are two **different** jobs here, and they should not be mixed:

- **Finding errors:** read suspicious cases (disliked, asked again, low retrieval score). You find errors fast, but the error rate in this group says nothing about the whole system.
- **Measuring quality:** take a **random** sample, grade it, and follow it week by week.

To grade many answers we use an LLM. But the judge is wrong at times too, and in one direction: a lenient judge lets bad answers pass, so when quality falls it reports **a smaller fall than the truth**. The cure is to have people grade a small part again and add the difference:

$$\hat\theta=\underbrace{\bar j_{\text{all}}}_{\text{the judge's score}}+\underbrace{\overline{(y-j)}_{\text{graded by people}}}_{\text{how far off the judge is}}$$

::math::
**Meaning.** $j$ is the mark given by the machine judge (0 or 1) and $y$ the mark given by a person. The bar means average. $\hat\theta$ estimates the true share of good answers.

**Why.** The judge grades a great many answers, so its number is stable but may be off. The small part graded by people shows how far off. Adding the two removes the bias. The more the judge agrees with people, the more often $y-j$ is 0 and the smaller the error.

**Example.** The judge passes 82% of 5,000 answers. People regrade 300 of them: the machine passed 246, people only 240. The average difference is $(240-246)/300=-2\%$. The estimate: $82\%-2\%=80\%$.
::endmath::

::code 6::

Reading the result: quality fell by 10 points (90% to 80%) but the lenient judge reports a fall of only about 6.5. After the correction the number is right again. With a **good** judge the error is about half of what 300 human labels give alone; with the lenient judge there is almost no gain. This is the simplest case of **prediction-powered inference** ([Angelopoulos 2023](https://arxiv.org/abs/2301.09633)). Another method corrects using the judge's sensitivity and specificity ([Lee 2025](https://arxiv.org/abs/2511.21140)).

::play judgefix::

## Step 8: is the new version better for users?

A higher grade does not guarantee that users benefit. An **A/B test** splits users at random into two groups and compares completed tasks. The first question is how many users it takes:

$$n\approx\frac{16\,p(1-p)}{\Delta^2}$$

::math::
**Meaning.** $n$ is the number of users for **each** version. $p$ is the current completion rate and $\Delta$ the smallest improvement you want to notice.

**Why.** $p(1-p)$ is the noise of one user (done or not done). Averaging over $n$ users shrinks noise like $\sqrt n$, so seeing a difference half as large takes **four** times the users: hence the square below. The 16 combines two customary choices: 5% false alarms, and catching 80% of real improvements.

**Example.** At 80% now, to notice a rise to 82%: $16\cdot0.8\cdot0.2/0.02^2=6{,}400$ users per version. To notice a rise of 1 point: 25,600.
::endmath::

::code 7::

With 400 users per version, nine times out of ten you will conclude "no difference" about an improvement that is real. With few users, do not A/B test small changes: rely on the evaluation set, on reading samples, and on a gradual release with a way back ([[van-hanh]]).

## Three layers of measurement, one question each

| Layer | Question | Speed | What it cannot see |
|---|---|---|---|
| Evaluation set | did the new version break anything? | minutes | questions nobody thought of |
| Grading real samples | how is quality this week? | daily | whether users benefit |
| A/B test | does the new version help users? | weeks | why |

## Replacing the toy with the real thing

| In this lesson | In a real system | Lesson |
|---|---|---|
| splitting sentences at full stops | parsing PDFs, chunking | [[rag-thuc-te]] |
| counting shared words | hybrid search, reranking | [[rag-nang-cao]] |
| the 0.6 threshold | an LLM allowed to decline, grounding checks | [[rag-eval]] |
| `re.match` for bookings | tool calls, confirmation, duplicate protection | [[agent-thuc-te]] |
| the `valid` flag | validity and access rights per person | [[rag-thuc-te]] |
| comparing strings | comparing state, rubrics, judges | [[llm-judge]] |

::more CUPED: fewer users needed, thanks to old data::

Heavy users stay heavy users whichever version they get. These existing differences between people are noise, and we **know them in advance** from last month. So subtract them ([Deng 2013](https://exp-platform.com/cuped/)):

$$y'=y-\theta\,(x-\bar x),\qquad \mathrm{Var}(y')=(1-\rho^2)\,\mathrm{Var}(y)$$

::math::
**Meaning.** $y$ is the measurement during the test and $x$ the same person's measurement **before the test**. $\theta$ says how much higher $y$ usually is when $x$ is 1 higher. $\rho$ is the correlation between the two.

**Why.** The part of $y$ that the past predicts cannot be caused by the new version, so removing it does not bias the result. $\rho^2$ is exactly the share of variation that is predictable, leaving $1-\rho^2$.

**Example.** $\theta=0.7$; a person was 3 tasks above average last month and completed 10 this month: count $10-2.1=7.9$. If $\rho=0.7$, then $1-0.49=51\%$ of the noise remains, so about half the users are enough.
::endmath::

::code 8::

Use only measurements from **before** the experiment. If the new version influenced $x$, you would subtract part of the real effect.

::end::

::more Four projects to build yourself::

Each should have a first version within a day, including a 20-question evaluation set:

1. **Questions about your university's regulations.** Trap: rules differ between cohorts. Measure: right, with a source, able to decline.
2. **Reading receipts from phone photos.** Trap: blurry pictures, Vietnamese number format (1.000,5). Measure: whole document right, share needing a person.
3. **Questions about sales data in Vietnamese.** Trap: "this month", cancelled orders. Measure: compare results on two databases.
4. **Turning a meeting into a task list.** Trap: tasks given to the wrong person, invented deadlines. Measure: precision and recall on the task list.

For each, deliver four things: the half-page brief, the evaluation set, a score table for every version, and three errors you have **not** managed to fix.

::end::

```quiz
Q: Why write the evaluation set before the application?
A: So that every change gets a number at once, and so that the definition of "right" is not bent to fit whatever you happened to build.
Q: The total rose from 7 to 8. Why still look at how many were fixed and how many broken?
A: It may be 2 fixed and 1 broken, and the broken one may belong to a more important kind.
Q: 100% on the development set, 60% on the held-out set. What happened?
A: The fixes memorized the questions already seen instead of handling the whole kind.
Q: Why not compute the system's error rate from answers that users disliked?
A: They are not a random sample. That group holds far more errors; it is good for finding them and wrong for measuring.
Q: The judge passes 90% of 10,000 answers. Of 200 also graded by people, the machine passed 180 and people 170. Your estimate?
A: $90\%+(170-180)/200=90\%-5\%=85\%$.
Q: Completion is at 50% and you want to notice a rise of 5 points. How many users per version?
A: $16\cdot0.25/0.0025=1{,}600$.
```
