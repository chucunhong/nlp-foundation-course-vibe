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

By convention: below 0.1 fine; 0.1–0.25 keep an eye on it; above 0.25 investigate now.

::code 2::

Also run a **fixed set of questions** every day: if the inputs are the same and the score changes, the model or the system changed. Pin model versions when the provider allows it.

## Kinds of cache

1. **Prefix cache**: safe, always turn it on. 2. **Exact match**: same input, return the old output. 3. **Semantic cache**: *similar* questions reuse an answer. Dangerous:

::code 3::

Two questions with **different answers** look more alike than a paraphrase does. Real embeddings do better than word counts, but negation, numbers and names remain weak spots. If you use one: general questions only, separated by customer and permission, and measure the wrong-answer rate.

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
Q: What is the risk of a semantic cache?
A: Questions with similar words but different meaning (negation, names, numbers) get the wrong answer, or data leaks between customers.
Q: What does a fixed daily question set detect?
A: Changes in the model or the system, because the inputs are the same.
```
