---
title: Harnesses, memory and self-improving agents
---
**Agent = model + harness.** The harness is all software around the model: instructions, tools, context management, memory, loop, checks, permissions. The same model gives clearly different results in different harnesses, so by 2026 harnesses had become a research subject of their own.

## Six blocks

| Block | Design question |
|---|---|
| Loop | when to stop? how many steps, how much money? |
| Tools | few and powerful (bash, edit, search) or many and narrow? |
| Context | what to keep, what to summarize, when? |
| Memory | what to write out, how to find it again? |
| Verification | tests, linting, a reviewing agent |
| Permissions | sandbox, approval, logs |

## Managing long-running context

- **Compact** when nearly full: keep goals, decisions, errors met and remaining work; drop raw tool output.
- **A plan file** outside the context: reread after compaction.
- **Sub-agents**: read 50 files, return half a page.
- **Progressive loading** (skills): keep only names and descriptions in context, read the body when needed.

::code 1::

::play ctxcost::

Without a cache, cost grows with the **square** of the number of turns.

## Memory: where to store it?

| Substrate | Strong when | Weak when |
|---|---|---|
| Raw text + search | recalling events | lots of noise |
| Distilled facts (Mem0) | user preferences | details are lost |
| Temporal graph (Zep) | facts change | writes are costly |
| Markdown files | coding agents, human-readable | they bloat |
| Weights | stable skills | hard to edit or delete |

An evaluation of 11 methods in one shared harness (arXiv [2608.15008](https://arxiv.org/abs/2608.15008)) found that **no substrate wins everywhere**: broad retrieval helps long-horizon question answering, while too much retrieval hurts sequential decisions. Benchmarks: LoCoMo, LongMemEval.

**Four required operations**: add, update, **delete**, ignore. Each entry should record its source and date. Memory is also an attack path: malicious content written today runs in a later session.

**What to write down?** Things the agent **worked out itself** and would lose otherwise: rules that were tested and held, plans, traps it ran into. Do not write down what can be looked up at any time. In [Anthropic's Pokémon experiment](https://www.anthropic.com/research/components-of-agent-memory), an old model wrote 413 files, including map positions that are always visible on screen, and then spent its effort rereading outdated notes. A newer model kept far fewer files and got much further (one run each, so this is an illustration, not firm evidence).

## Cleaning up memory when idle

A wrong note is worse than no note, because later sessions will **trust** it. While working, an agent rarely notices that it wrote something wrong. The remedy: when idle, run a background pass that **rereads the original log**, fixes wrong notes, merges duplicates and deletes old ones. This is called *sleep-time compute* or *dreaming*, because people also consolidate memories during sleep.

::code 2::

(The rates of correct, forgotten and wrong notes are assumptions.) It works because the **original log is still there** to compare with. By rereading only its own notes, the agent has no way to tell which one is wrong. So keep the raw log, let every note point to where it came from, and store old versions in case a clean-up makes things worse.

The same article shows that a background pass can also write a **wiki** that links the notes. It helped clearly when questions needed several documents combined (87% against 73% for search alone, in one small test), and hardly at all when the answer sat in a single document.

## Self-improvement

The loop: run → grade → diagnose → edit → **keep only if truly better**. Variants differ in what gets edited:

1. **Prompts** (GEPA, DSPy). 2. **Memory and skills** (Reflexion, Voyager). 3. **Harness code** (ADAS, Darwin Gödel Machine, HSI). 4. **Weights** ([[rl-agent]]). 5. **The improvement process itself** (recursive improvement).

::code 3::

A small evaluation set plus "keep the best score" creates **illusory** progress. Adding a significance test is **not enough** with 30 questions: over 40 attempts a few look "significant" by luck, and the reported score is the very score that was selected. Use a large evaluation set, then re-measure the final version on data **never used for selection**. Two limits always remain: the quality of the grading signal and the ability of the base model.

> **Risk:** a self-editing agent may optimize around the grader, widen its own permissions, or weaken checks. Keep the grader, permissions and logs **outside its reach**.

::more Train the harness and the model together::

A harness that suits one model may hurt another. **HarnessForge** ([Chen 2026](https://arxiv.org/abs/2606.01779)) treats the pair (harness, model) as the thing to optimize: structural faults are fixed in the harness, then the model is trained to fit the new harness. **SWE-MeM** ([Gao 2026](https://arxiv.org/abs/2606.28434)) does this for memory alone: the agent gets a tool that compresses its history, and RL teaches it **when and what** to compress, instead of a fixed rule such as "summarize at 80% full".

::end::

## Comparing harnesses fairly

Same model, same token budget, several runs, and report cost. An agent benchmark score always belongs to a (model, harness) **pair**.

```quiz
Q: What does a harness include?
A: Everything around the model: instructions, tools, context management, memory, control loop, verification and permissions.
Q: Why does an uncached agent's cost grow with the square of the turns?
A: Each turn resends the whole history, and the history grows every turn.
Q: Why must memory clean-up reread the original log, not just the notes?
A: A wrong note looks just like a right one. Only the original log shows what really happened.
Q: Why does "keep the best score" mislead in a self-improvement loop?
A: With a small evaluation set the best score is mostly luck; you need significance tests and a separate test set.
```
