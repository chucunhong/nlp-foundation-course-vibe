---
title: A map of modern LLM applications: how each is built, how it fails, how to grade it
---
You now have all the parts: models, retrieval, tools, metrics. This lesson assembles them into products. For each kind of application we ask the same three questions: **which shape to build**, **where it tends to fail**, **what to grade it with**.

## Three shapes

| Shape | Who decides the next step | Fits | Easy to grade? |
|---|---|---|---|
| **One call** | there is no next step | classification, summaries, short extraction | easy: compare with the key |
| **Fixed workflow** | your code | RAG, reading invoices, bulk translation | fairly easy: grade each stage |
| **Agent** | the model | coding, research, customer support | hard: grade outcomes over many trials |

Choose the **simplest shape that still does the job**. Each row down trades certainty for flexibility.

## A map of eight applications

| Application | Usual shape | Typical failure | Main metric |
|---|---|---|---|
| Questions over internal documents | workflow (RAG) | missed retrieval, stale documents, invention | RAG Triad ([[rag-eval]]) |
| **Customer support** | agent under rules | promises against policy, will not hand over | jobs truly done, pass^k |
| **Document extraction** | workflow | one wrong field among many | per-field accuracy, share needing no review |
| **Questions to data in plain words** | workflow or agent | SQL that runs but means something else | compare query results |
| **Deep research** | agent, often several | a cited source that does not say so | correct citations, coverage, rubric |
| **Voice assistant** | real-time stream | slow, talks over people, mishears names | jobs done *and* conversational rhythm |
| Coding | agent | passes the tests but breaks something else | new tests pass, old tests stay green |
| Content moderation | one call | too many false alarms | precision and recall per category |

The five in bold are covered below. Coding, computer use, moderation, tutoring, code review, meeting notes, live translation and assistants that remember you are in the read-more part.

## Customer support: measure jobs done, not silence

**Build.** Detect the intent → look up the customer and order → look up the policy → act or refuse → confirm. Rules about money live in **code**, not in the prompt ([[agent-thuc-te]]). There is always a way to **hand over to a person**, with a summary so the customer need not repeat everything.

**The metric trap.** The number often advertised is the *share that never reached a person*. But customers who gave up in anger are counted there too. Take 100 conversations: 70 never reached a person, of which 45 were solved, 15 gave up and 10 called back the next day. The advertised rate is 70%; the rate of **jobs truly done** is 45%.

**Grade.** Before release: simulated customers, final-state checks, pass^k. After release: the share solved with no new contact within 7 days, handovers made **at the right moment**, and policy violations (must be 0).

## Document extraction: 98% per field is still failure

**Build.** Image or PDF → the model reads → JSON following a schema → **checks by rule** → doubtful fields go to a person. Two things help most: allow `null` values (otherwise the model invents something to fill the field), and require the **position** or exact quote behind each value.

**Why per-field scores mislead.** With 12 fields at 98% each, a whole invoice is right only $0.98^{12}\approx78\%$ of the time. Accounting needs the whole page right.

**Free rules.** Documents carry redundancy: lines must add up to the total, dates must exist, tax numbers have a check digit. Use them to spot suspicious pages:

::code 1::

The rule catches nearly all errors in the amounts but does nothing for names and dates. For those fields, split the work by **confidence**. Accept automatically when the expected damage is smaller than the price of a review:

$$(1-c)\cdot \text{cost of an error} < \text{cost of a review}$$

::math::
**Meaning.** $c$ is the confidence, so $1-c$ is the chance that the machine is wrong. The left side is the **average damage** of accepting automatically. The right side is what a human review certainly costs.

**Why.** We cannot know in advance whether this page is right, so we compare averages: over thousands of pages the average is what you really pay. Rearranged, the threshold is $c>1-\frac{\text{review cost}}{\text{error cost}}$.

**Example.** An error costs 20, a review 1. A page with $c=0.97$: damage $0.03\cdot20=0.6<1$, accept. A page with $c=0.90$: $0.1\cdot20=2>1$, send it to a person.
::endmath::

If an error costs 50 and a review costs 1, automate only when $c>0.98$.

::play autoreview::

This works only if $c$ is **calibrated** ([[do-do-phan-loai]]). A benchmark for the page-reading stage: [OmniDocBench](https://arxiv.org/abs/2412.07626).

## Questions to data in plain words: running is not the same as right

**Build.** Question → choose the relevant tables and columns → generate SQL → run it with a **read-only** account → repair on error → answer, showing the SQL so the user can check. The hard part is not syntax but **business meaning**: does "revenue" subtract cancelled orders? What is an "active customer"? So write down the definition of each metric for the model to look up.

**Grade.** Comparing the text of two SQL queries is meaningless, because there are many ways to write one. We compare the **results of running them**. But on small data a wrong query can still give the right number:

::code 2::

Two wrong queries slip through the small data and are exposed by data rich in cases. That is the idea of **test-suite accuracy** ([Zhong 2020](https://arxiv.org/abs/2010.02840)): build many small databases, designed to contain cases that separate nearly right queries from right ones.

**How hard it really is.** The same agent with o1-preview: 91.2% on Spider 1.0 but only 21.3% on [Spider 2.0](https://arxiv.org/abs/2411.07763), whose databases often have over 1,000 columns, as in a real company.

## Deep research: every sentence needs support

**Build.** Plan → several branches search and read in parallel → synthesize → **check the citations**. The system by [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system) (2025) has a lead agent handing work to subagents, each with its own context. It beat the single-agent version by 90.2% on an internal evaluation, at roughly 15 times the tokens of ordinary chat.

**Typical failures.** The source exists but **does not say what is attributed to it**; pages written to attract clicks are preferred over original documents; part of the question is forgotten. In [ResearchRubrics](https://arxiv.org/abs/2511.07685), even leading systems meet under 68% of the criteria, mainly because they miss implicit context and reason too little about what they found.

**Grade**, following [DeepResearch Bench](https://arxiv.org/abs/2506.11763): split the report into pairs (claim, source), drop duplicates, and ask whether the source supports the claim.

::code 3::

Look at both numbers. A report with a single correct citation has 100% accuracy and is almost useless. Add a rubric for coverage and depth ([[danh-gia-agent]]).

## Voice assistants: right is not enough, the rhythm must be right too

**Two ways to build.** *Cascade*: speech to text → LLM → text to speech; easy to control, with readable text in the middle, but delays add up. *Direct speech to speech*: fast, keeps intonation, harder to inspect. See [[tieng-noi]].

**Typical failures.** Mishearing names and order numbers (every later step inherits the mistake); talking over a customer who hesitates; silence during tool calls; stopping merely because the customer said "uh-huh".

**Grade two axes at once.** [τ-Voice](https://arxiv.org/abs/2603.13686) (2026) gives the same kind of jobs to text and voice versions, 278 in all:

| | Jobs completed |
|---|---|
| Text version (GPT-5 with reasoning) | 85% |
| Voice, clean audio | 31–51% |
| Voice, with noise and varied accents | 26–38% |

The second axis is rhythm: delay, answering when it is its turn, yielding when interrupted, and **ignoring** murmurs and speech meant for someone else. Test with the accents and background noise of real customers, not in a quiet room.

## When the AI is wrong: the interface has to catch it

Every model is wrong sometimes. So a product builder asks not only "what percentage is right?" but also "**what does the user lose when it is wrong?**". Counted in time:

$$T_{\text{AI}}=T_{\text{check}}+(1-p)\,T_{\text{fix}}$$

::math::
**Meaning.** $T_{\text{check}}$ is the minutes needed to read the result and know whether it is right. $p$ is the share that is right. $T_{\text{fix}}$ is the minutes needed to repair a wrong result. Using AI pays off only when $T_{\text{AI}}$ is less than the time to do the job yourself.

**Why.** Checking is needed every time, because before checking we do not know whether it is wrong. Repairs happen only in a share $(1-p)$ of cases, so they are multiplied by that share.

**Example.** Writing a reply yourself takes 6 minutes. Reading a draft takes 1 minute, it is right 70% of the time, and a repair takes 4: $1+0.3\cdot4=2.2$ minutes, a clear gain. For a long report with no sources, checking takes 25 minutes and repairs 20: $25+0.3\cdot20=31$ minutes, worse than 30 minutes by hand.
::endmath::

::code 4::

(The minutes are assumptions; time your real users.) The last three rows use **the same model**. Attaching a source to each claim shortens checking, and that alone turns the product from a loss into a gain. The formula assumes that users check carefully; if they skip that step, errors get out and the price is a different matter.

::play worthit::

A Microsoft research group distilled [18 guidelines](https://www.microsoft.com/en-us/research/publication/guidelines-for-human-ai-interaction/) (Amershi 2019), organised by four moments. Applied to LLM products:

| When | What to do |
|---|---|
| Before use | say what it can do and **where it tends to fail**; offer sample questions |
| During use | show progress; put sources next to each claim; say so when unsure |
| When it is wrong | make it easy to dismiss, edit one part, or **undo**; offer a way to reach a person |
| Over time | remember preferences but let users view and delete them; announce changes in behaviour |

## Three levels of metrics

Every application needs all three, and you must check that the lower ones actually move the upper ones:

1. **Stage**: did retrieval hit, did the SQL run, was the speech heard correctly? Used to find the fault.
2. **Job**: did the customer get the refund, is the whole invoice right? Used to decide on release.
3. **Business**: cost per finished job, returning customers, hours of work saved. Used to decide whether to continue.

If stage scores rise and job scores stay flat, you are repairing the wrong place.

::more Coding agents and computer-use agents::

**Coding.** The loop: read the repository → edit → run tests → read the errors → edit again. Grade with two groups of tests, as SWE-bench does: tests that **were failing must now pass**, and tests that **were passing must not break**. Passing tests says nothing about readability or safety, so add static analysis and an LLM grading by rubric. At work, also watch the share of changes accepted and the share later reverted.

**Computer use.** The agent looks at the screen, clicks and types. Use it when the software has no API; if there is one, call it, which is both faster and more reliable. Grade the real state: is the order in the database, rather than did the "Thank you" page appear. Web page content is untrusted data and may carry planted instructions ([[an-toan]]).

::end::

::more Content moderation: the base-rate trap::

Suppose 1% of posts break the rules. A filter catches 90% of those and wrongly flags only 2% of clean posts. That sounds excellent, yet among 10,000 posts it catches 90 and wrongly flags $9{,}900\times2\%=198$. Precision is only $90/288\approx31\%$: of every three posts removed, two were innocent.

So work in layers: a cheap filter for every post, an LLM reading the suspicious ones closely, people for borderline cases and appeals. Set a separate threshold per category, write the policy as definitions with examples near the border, and measure each language and dialect separately.

::end::

::more Tutors: giving the answer spoils the job::

A teaching application has the opposite goal of a chatbot: the learner must manage **alone**. [TutorBench](https://arxiv.org/abs/2510.02663) (2025) uses a rubric per task to grade three skills: explaining exactly where the student is stuck, giving feedback on their work, and hinting without revealing the solution. None of 16 models exceeded 56%. The final measurement is still to let students work **without** the assistant a few days later.

::end::

::more Code review: few and right beats many and noisy::

An agent reads a change and leaves comments like a colleague. The typical failure is **noise**: a few wrong comments are enough for a team to switch it off. Grade it in two ways:

::code 5::

Measured against the list of known problems, the bot is punished even for finding **a real problem that people missed**. That is why [ReviewBench](https://github.blog/ai-and-ml/reviewbench-an-open-benchmark-for-ai-code-review/) (GitHub, 2026) reports both: *grounded* scores to compare systems and *augmented* scores for extra finds. In live use they measure the share of comments that **made the author change the code**.

How hard is it? On 350 real changes in [SWE-PRBench](https://arxiv.org/abs/2603.26130), eight leading models saw only 15–31% of the issues human reviewers raised when shown just the change, and adding more context the way the authors did made every model worse. [Another study](https://arxiv.org/abs/2603.00539) finds that LLMs often reject correct code, and more often when asked to explain and propose a fix. A safer design: every comment must come with evidence that runs, such as a failing test.

::end::

::more Meeting notes: who does what, by when::

**Build.** Recording → text with speakers ([[tieng-noi]]) → find where decisions were made → a summary and a task list, each item **pointing to the sentence that was said**. The most fragile step is naming the speaker, because everything after it trusts the result.

A fluent summary can hide serious errors, so grade the task list separately:

::code 6::

Count three errors separately, because their consequences differ: **the wrong person**, **an invented deadline** (nobody said one, yet it was filled in), and **a joke turned into a task**. Allowing an empty "not clear" field sharply reduces the second. People care about different parts of a meeting, so being able to question the notes is more useful than one general summary; that is the task of [QMSum](https://arxiv.org/abs/2104.05938). And ask permission before recording.

::end::

::more Live translation: wait longer or speak now?::

Translating a full sentence waits for its end. Live translation must speak **before the speaker has finished**. Waiting longer is more accurate but slower; speaking early means guessing.

The simplest strategy is **wait-k** ([Ma 2018](https://arxiv.org/abs/1810.08398)): listen to $k$ words first, then speak one word for every further word heard. When speaking word $t$, the machine has heard $\min(t+k-1,\ n)$ words of a source sentence of $n$ words.

**By hand.** German often puts the verb at the end: *Ich habe das Buch **gelesen*** (I **read** the book), 5 words. In a Vietnamese translation the verb is needed at position 3. With $k=2$ the machine has then heard only $\min(3+1,5)=4$ words: *gelesen* has not arrived, so it must guess. With $k=3$ it has heard all 5 and translates with certainty.

**Grade** two axes together: translation quality and delay, then plot the trade-off between them. If the system may **revise** text already on the screen, also measure flicker: text that keeps changing cannot be read.

::end::

::more Assistants that remember you: remember correctly, and know how to forget::

A personal assistant improves by remembering. But facts about a person **change**: they move house, change jobs, stop being busy. So every memory needs a date and a source:

::code 7::

Four rules are already in this code: the newer statement wins; passing matters have an **expiry date**; when nothing is remembered, ask instead of guessing; and when the user says forget, really forget, including copies and indexes.

**Grade.** [LongMemEval](https://arxiv.org/abs/2410.10813) tests five abilities: extracting information, connecting sessions, understanding time, **updating** what has changed, and admitting not to remember. [PersonaMem](https://arxiv.org/abs/2504.14225) (2025) tests answers that fit **changing** preferences: leading models at the time reached only about 50%. Measure the opposite direction too: how often private matters are brought up where they are not needed. A correct reminder at the wrong moment also annoys people.

::end::

```quiz
Q: When should you choose a fixed workflow over an agent?
A: When the steps are known in advance. A workflow is cheaper, can be graded stage by stage, and surprises you less.
Q: Why is the "share that never reached a person" a dangerous metric?
A: Customers who gave up or had to call back count as successes. Measure jobs truly done.
Q: An invoice has 20 fields, each 99% right. How often is the whole page right?
A: $0.99^{20}\approx82\%$.
Q: An error costs 20 and a human review costs 1. From what confidence should you accept automatically?
A: When $(1-c)\cdot20<1$, that is $c>0.95$, provided $c$ is calibrated.
Q: Why run SQL on several databases when grading?
A: A query with the wrong meaning can still hit the right number on small data. Data with cancelled orders and repeat buyers exposes it.
Q: Doing it yourself takes 20 minutes. Checking the AI's result takes 5, it is right 60% of the time, and a repair takes 10. Worth using?
A: $5+0.4\cdot10=9$ minutes, less than 20, so yes. To gain more, shorten the checking, since you pay for it every time.
Q: Is a report with 100% citation accuracy good?
A: Not necessarily. It may cite a single source, or leave many claims without one. Check the number of useful citations and the coverage too.
```
