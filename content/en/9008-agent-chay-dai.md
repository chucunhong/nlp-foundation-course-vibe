---
title: Agents with many tools that run for hours: what operators have learned
---
A demo agent has five tools and runs for two minutes. A real one has hundreds of tools and runs across many sessions. Those two changes break different things. This lesson draws mainly on Anthropic's engineering posts and Lilian Weng's survey; the numbers are their own measurements, so treat them as examples of scale.

## When tools eat the context

Tool definitions are tokens too. Five common MCP servers with 58 tools cost about [55,000 tokens](https://www.anthropic.com/engineering/advanced-tool-use) **before** the user says anything. Worse than the money is picking the wrong one: `notification-send-user` or `notification-send-channel`?

**Tool search**: keep only one "find a tool" tool and a few frequent ones in context; mark the rest for deferred loading and find them with regex, BM25 or embeddings. The start of the prompt does not change, so it **still hits the cache** ([[kv-cache]]). This is RAG whose documents are tool descriptions. It is not worth it below about ten tools, or when every tool is used every time.

**Programmatic tool calling** (Cloudflare calls it Code Mode): rather than calling one tool at a time and reading every result, the model writes a script that calls 20 tools, filters, sums, and prints only the conclusion. Intermediate data stays in the sandbox.

| | One call at a time | From code |
|---|---|---|
| Inference passes | one per call | one, to write the code |
| Intermediate data | all of it enters the context | stays in the sandbox |
| Sums and comparisons | the model does them "in its head" | code computes them |
| Also needed | nothing | a safe sandbox |
| Good for | one or two calls; judgement after each step | loops, filters, joining many sources |

::code 1::

::play toolctx::

**Tool-use examples**: a JSON schema says what is *valid*, not what is *customary* (when to fill an optional field, how codes are written). Add a few sample calls for tools with tricky parameters.

## When the job is longer than one context

Picture engineers working in shifts, each arriving with **no memory** of the previous shift. [Two failures](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) recur:

- **Doing everything at once**: the context runs out midway, leaving undocumented half-work.
- **Declaring victory early**: a later session sees many things working and concludes the job is done.

The cure is to keep the state **in files**:

1. **An initializer session** builds the scaffold: a startup script, a progress log, a first commit, and a **feature list** (over 200 items in their example), all marked *failing*. JSON is used because the model is less likely to rewrite JSON than Markdown.
2. **Every later session**: read the log and git history, check that things still run, pick **one** item, do it, test it **end to end as a user would**, mark it passing, commit, write the log.
3. Tests may not be removed or edited; only the pass status may change.

**Compact or reset?** *Compaction* keeps the same agent with a summarized history. A *reset* wipes everything and gives a new agent a handoff note. Some models show **"context anxiety"**: they rush to finish as the window fills. Compaction does not cure that; a reset does, provided the handoff carries enough information.

## Do not let the worker grade itself

Ask an agent "is this good?" and it tends to praise the work, even when an outsider finds it mediocre. [A three-role pattern](https://www.anthropic.com/engineering/harness-design-long-running-apps): **plan → build → evaluate**, where the evaluator has its own context and **uses the real product** (opens the browser, clicks buttons) instead of reading code. The evaluator is still an LLM and still lenient, but tuning a separate grader to be strict is much easier than making the worker critical of itself.

By Bayes' rule, how much bad work gets through depends on two numbers of the grader:

::code 2::

The catch rates above are assumptions chosen to show the shape, not measurements.

## Running in parallel: when is it worth it?

Subagents help when the work **splits cleanly** (reading many sources, testing several hypotheses) and the results are compact. They hurt when the pieces must agree in every detail. [Lilian Weng's](https://lilianweng.github.io/posts/2026-07-04-harness/) advice: make parallelism **visible**. Subagent output must live in files, logs and status records; if it exists only in a passing chat, it is soon lost and cannot be recovered after a crash.

**ACE** (2025) applies the idea to context: a playbook of **numbered items**, added and edited one by one with fixed rules, instead of letting an LLM rewrite the whole block. Repeated rewriting gradually loses detail (**context collapse**).

## Quality drops although the model did not change

Anthropic's [postmortem](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues) of September 2025 describes three overlapping bugs: requests misrouted to servers meant for long contexts, at the worst hour 16% of one model's requests; a misconfiguration that produced Thai or Chinese characters in English answers; and a compiler bug in approximate top-k that **dropped the most probable token**. What to learn:

- "Sticky" routing hit some users hard while most saw nothing, so averages looked fine. Monitor **per user group**, not only the mean.
- The same model on different hardware is **several different systems**. Recheck after every infrastructure change, and run evaluations **on the live system** ([[van-hanh]]).
- Cheap checks catch serious bugs: count unexpected characters in the output.

```quiz
Q: Why does tool search not break the prompt cache?
A: Deferred tools are not in the prompt prefix; they are added only after a search, so the prefix stays the same.
Q: When is calling tools from code better than one at a time?
A: When you loop over, filter or join many large results and the model only needs the conclusion.
Q: What are the two common failures of agents that span many sessions?
A: Trying to do everything at once and leaving it half done, and declaring the job finished too early.
Q: How does compaction differ from a context reset?
A: Compaction summarizes the history for the same agent; a reset clears everything and starts a new agent from a handoff note.
Q: Why separate the grader from the worker?
A: Agents tend to praise their own work. A separate grader is easier to tune to be strict, especially when it can use the product.
Q: What is context collapse, and how is it avoided?
A: Rewriting the whole block of notes again and again loses detail. Avoid it by adding and editing numbered items one at a time.
```
