---
title: Operations: observability, gradual rollout, drift, incidents
---
When ordinary software breaks it raises an error. When an LLM system breaks it still answers, politely and wrongly. So you must **go looking** for failures.

## What to record for each request

One **trace** per request, one **span** per model call, retrieval and tool:

- versions of **model + prompt + index + tools** (miss one and you cannot reproduce);
- input, output and cached tokens, cost; TTFT and total time; stop reason;
- ids of retrieved chunks, tools called;
- feedback: likes, edits, re-asks, abandonment. **Implicit** signals outnumber button clicks many times over.

The common standard is **OpenTelemetry GenAI** (`gen_ai.request.model`, `gen_ai.usage.input_tokens`...). It has [moved to its own repository](https://github.com/open-telemetry/semantic-conventions-genai) and is still in development, so keep attribute names in one place. Message content is usually **not** recorded by default; if you enable it, mask personal data and set a deletion date first.

## Offline and online evaluation

| | Offline | Online |
|---|---|---|
| When | before release | continuously |
| Data | a fixed set + past failures | a sample of real traffic |
| Question answered | did it get worse? | is it getting worse? |

The closed loop: real failure → human review → added to the offline set → never returns. An LLM judge scores part of the traffic, and the judge itself must be **calibrated against humans** ([[llm-judge]]).

## Gradual rollout

**Shadow** (runs in parallel, never shown) → **canary** at 1–5% → 50% → 100%, with a one-minute rollback. A common statistical mistake: checking the dashboard every hour and stopping as soon as it looks "significant".

::code 1::

::play abtest::

Either fix the sample size in advance and look once, or use a stricter threshold (sequential testing). For **safety** metrics, stop immediately: a false alarm beats a miss.

## Drift

Three things can change without you touching anything: **users** (new topics), **the corpus**, **the provider's model**. Monitor the input distribution:

$$\mathrm{PSI}=\sum_i(q_i-p_i)\ln\frac{q_i}{p_i}$$

::math::
**Meaning.** Sort the questions into groups. $p_i$ is the share of group $i$ before and $q_i$ its share now. PSI adds up the change of every group.

**Why.** When a group grows, both $q_i-p_i$ and $\ln\frac{q_i}{p_i}$ are positive; when it shrinks, both are negative. The product is always positive, so groups cannot cancel out. The $\ln$ makes a small group that doubles count as well.

**Example.** Questions about salary rise from 20% to 40%, the rest fall from 80% to 60%: $0.2\cdot\ln2+(-0.2)\cdot\ln0.75=0.139+0.058=0.196$. Between 0.1 and 0.25: worth watching.
::endmath::

By convention: below 0.1 fine; 0.1–0.25 keep an eye on it; above 0.25 investigate now.

::code 2::

Also run a **fixed set of questions** every day: if the inputs are the same and the score changes, the model or the system changed. Pin model versions when the provider allows it.

## Rare but serious failures: not seen is not the same as absent

You try 100 questions and none leaks customer data. Can you say "the system never leaks"? For rare failures, what you can state is an **upper limit**:

$$p_{\max}\approx\frac{3}{n}\qquad\text{(after }n\text{ trials with 0 failures)}$$

::math::
**Meaning.** $n$ is the number of trials, all clean. $p_{\max}$ is the largest failure rate that is still plausible, at 95% confidence. It is known as the **rule of three**.

**Why.** If the true failure rate is $p$, the chance that $n$ trials are all clean is $(1-p)^n\approx e^{-pn}$. Once this drops below 5%, "nothing seen" becomes hard to believe. Solving $e^{-pn}=0.05$ gives $pn=-\ln0.05\approx3$.

**Example.** 100 clean trials: the rate may still be 3%. 300 clean trials: up to 1%. To claim "below 1 in 10,000" takes 30,000 trials. And 100 trials miss a 1% failure in $0.99^{100}=37\%$ of cases.
::endmath::

::play rareerr::

So for failures that must **never** happen, do not rely on testing: block them in code so that they cannot happen. The rule also holds only for the kinds of question you tried; an attacker deliberately looks for the kinds you did not.

**Finding rare failures faster: read by strata.** Split the logs into a suspicious group (many retries, unusually long sessions, disliked) and an ordinary group. Read more of the suspicious one, and when computing the overall rate, **give each group its true weight back**:

$$\hat p=\sum_h W_h\,\hat p_h$$

::math::
**Meaning.** $h$ runs over the groups. $W_h$ is the group's share of **all** logs, and $\hat p_h$ the failure rate you counted while reading that group.

**Why.** You deliberately read more of the suspicious group than its real share, so pooling everything would inflate the failure rate. Multiplying by $W_h$ brings each group back to its true size.

**Example.** The suspicious group is 5% of the logs; reading 100 finds 20 failures. The ordinary group is 95%; reading 100 finds 1. Correct: $0.05\cdot20\%+0.95\cdot1\%=1.95\%$. Pooling gives $21/200=10.5\%$, five times too high.
::endmath::

::code 3::

For the same effort of reading 200 conversations, reading by strata finds about eight times as many failures to fix **and** estimates the overall rate more precisely. Always keep part of the reading random: it is the only place where kinds of failure you do not yet suspect can show up.

## Kinds of cache

1. **Prefix cache**: safe, always turn it on. 2. **Exact match**: same input, return the old output. 3. **Semantic cache**: *similar* questions reuse an answer. Dangerous:

::code 4::

Two questions with **different answers** look more alike than a paraphrase does. Real embeddings do better than word counts, but negation, numbers and names remain weak spots. If you use one: general questions only, separated by customer and permission, and measure the wrong-answer rate.

::more Reading user feedback::

Very few people press the like button. Most feedback lies in behaviour:

| Behaviour | Usually means | Careful |
|---|---|---|
| Asks the same thing again, "no, I meant…" | wrong or off-topic answer | the user's first message may have been incomplete |
| Edits, then uses it | nearly right; the edit is a **valuable data pair** | get consent before training on it |
| Regenerates | not satisfied | or just curious to see another version |
| Copies the answer | useful | or copied to ask somewhere else |
| Leaves halfway | disappointed | or already has what they needed |

- People who give feedback are **not representative**: they are usually very happy or very annoyed.
- Ask at the right moment and ask something specific: "Did this solve it?" beats five stars.
- The data flywheel: real use → find failures → add them to the test set → fix → better use. The value lies in **people reading and selecting**, not in piling up logs.

::end::

::more Humans in the loop: four traps::

**Human-in-the-loop** means people review the risky cases or those the model is unsure about. It is not automatically safe:

- **Automation bias**: after 200 correct cases in a row, case 201 gets "approve" without being read. Mix in a few cases known to be wrong to measure whether reviewers are still alert, and require a reason for important ones.
- **Feedback loops**: the model's suggestions become the next round's training data, so errors reinforce themselves. Mark what the machine wrote, and keep some work done by people from scratch.
- **Proxy metrics**: measuring "likes" instead of "problem solved" optimizes for pleasant answers ([[an-toan]]). Check regularly against real outcomes.
- **Training–serving skew**: in production the text is cleaned differently, a field is missing, or the chat template is wrong. Use **the same preprocessing code** on both sides, and compare the tokenized inputs.

::end::

## Guardrails and security

**Input**: length limits, detection of personal data and attacks. **Output**: valid format, grounded, no secrets, safe links. Guardrails must be **fast** and have a measured false-alarm rate. Checklist: the OWASP Top 10 for LLMs; notable items are prompt injection, data leakage, supply chain, over-trusting output, excessive permissions, and **unbounded consumption** (set a ceiling per user).

## When the provider has an outage

- Explicit timeouts; retries with **exponential backoff and jitter**, a few at most; a **circuit breaker** on repeated failures.
- Fallbacks: another model (already **measured** with your prompts), then a static answer, then a human.
- Tell users honestly when quality is reduced.

## Incident playbook

Detect → **roll back** first, find the cause later → pull the traces → add a test → write it down. A one-minute rollback is only possible if prompts, indexes and configuration are **versioned** like source code.

```quiz
Q: Why record prompt and index versions, not just the model?
A: Changing any of them changes answers; without all of them a failure cannot be reproduced.
Q: What happens if you check an A/B result 20 times with a 1.96 threshold?
A: The false-alarm rate goes far above 5%, because each look is another chance for noise to cross the line.
Q: 600 trials and not one leak. What can you say?
A: For the kinds of question you tried, the leak rate is probably below $3/600=0.5\%$. That is not never.
Q: You read 100 suspicious and 100 ordinary sessions and pool the failure rate. What is wrong?
A: The suspicious group is read far beyond its real share, so the number is inflated. Multiply each group by its true share of the logs.
Q: What is the risk of a semantic cache?
A: Questions with similar words but different meaning (negation, names, numbers) get the wrong answer, or data leaks between customers.
Q: What does a fixed daily question set detect?
A: Changes in the model or the system, because the inputs are the same.
```
