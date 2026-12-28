---
title: Agents: tools, loops, memory, multi-agent systems
---
**Agent = LLM + tools + a loop.** The model chooses the next step from the result of the previous one until the job is done.

## The basic loop (ReAct)

```text
repeat:
    the model reads the history ► either answers, or calls a tool (name + JSON arguments)
    the program RUNS the tool ► appends the result to the history
```

The model runs nothing itself; it only **writes a request**. Your program validates and executes, so all authority lives in the program.

::code 1::

The first call uses a wrong item name; the error message **lists the valid values**, so the next step can fix it. (The dialogue orders two coffees and one bánh mì.)

::play agentic::

## Function calling on the inside

There is no magic mechanism: the tool list (JSON Schema) is pasted into the prompt as text by the **chat template**, the model is trained to write a call between two special tokens, and the server cuts that part out and parses it as JSON.

```text
<tools>[{"name": "price", "parameters": {"item": {"type": "string"}}}]</tools>
user:   how much is a coffee?
model:  <tool_call>{"name": "price", "arguments": {"item": "coffee"}}</tool_call>   ► stop generating, hand control to the program
tool:   25000
model:  A coffee costs 25,000 dong.
```

- The **right form** comes from constrained decoding ([[giai-ma]]); the **right meaning** (correct tool, correct arguments) must be learned and measured (BFCL).
- **Parallel calls**: several independent calls in one turn, to cut latency.
- Hundreds of tools fill the context: let the model **search for tools**, then load their descriptions.
- **Toolformer** (2023) is the origin: the model inserts trial API calls into text, keeps only those that **lower the loss on the following text**, and is retrained on that data. Today the main route is SFT on example calls plus RL rewarded by task completion.
- **Computer use**: the tools are a mouse, a keyboard and screenshots. Each turn the model looks at an image and returns an action such as `click(x, y)`. It works with software that has no API, but it is slow, coordinates are easy to miss, and every word on the screen is untrusted content.

## Designing good tools

- Few tools, one clear job each; names and descriptions written for a new colleague.
- Arguments that are hard to misuse; errors that say how to recover.
- Compact, paginated results; never dump 50,000 tokens.
- Irreversible actions (send, delete, pay) need human approval.

**MCP** (Model Context Protocol, 2024) standardizes connecting tools and data. **A2A** standardizes agent-to-agent communication. **Skills**: bundles of instructions + code loaded on demand. **Code-as-action** (CodeAct): write code that calls several tools at once, for fewer loops.

## Design patterns

| Pattern | Idea |
|---|---|
| Chaining, routing, parallel | fixed workflows; use these before reaching for agents |
| Orchestrator–worker | one agent divides the work |
| Evaluator–optimizer | one produces, one grades |
| Plan-and-execute, ReWOO | plan first |
| Reflexion | write down lessons between attempts |
| LATS | tree search |

**Multiple agents** help when work **splits independently** (reading 20 sources) and hurt when parts are tightly coupled (writing one file together). They use many times more tokens. How to organize and measure them: [[nhieu-agent]].

## Memory

- **Working**: the current context. **Episodic**: what happened. **Semantic**: facts. **Procedural**: how to do things.
- Systems: MemGPT/Letta, Generative Agents (score = recency + importance + relevance), Mem0, Zep, A-MEM.
- The hardest part is **forgetting and updating**: old facts contradict new ones.

::code 2::

::more What to write down, what to leave out?::

**What to write, what to leave out?** A note is a **prediction** that it will be needed later. Anthropic [compared two model generations](https://www.anthropic.com/engineering/components-of-agent-memory) playing Pokémon for about 10,000 steps: the older one wrote 413 files in 225 folders and earned one badge; the newer one wrote ten files and earned four. Lessons that apply to any system:

- **Do not record what you can simply look up again** (money, current position): it goes stale at once. Record what had to be **worked out**: tested rules, plans, traps.
- Note whether something is **verified or a guess**, and how you know.
- **Dreaming**: in idle time, a separate pass rereads the original logs, fixes wrong notes, merges duplicates and looks for patterns across sessions. It matters because a wrong note is trusted in every later session.
- Several agents editing one page overwrite each other: in one of their tests only 41 of 57 facts survived. With one writer per page, quoting word for word, all 57 did.

::end::

::more Can the memory find the answer?::

[recall-eval](https://huggingface.co/blog/recall-eval) (Hugging Face, 12/2026) measures this on real transcripts of coding agents. Three good rules for building your own test: a question must share **no run of 4 words** with the passage holding the answer; later restatements of the answer count as well; and always report the **length of what is returned** next to recall, since a tool that dumps whole transcripts into the context also has high recall. There, the top 30 of BM25 still missed 19–33% of the answers, and no reranker can repair that: the first search step has to improve.

::end::

## Evaluation

Grade the **final state** (do the tests pass, was the order placed), not just the reply. **SWE-bench**, Terminal-Bench, **τ-bench** (with policies; $\text{pass}^k$: right all $k$ times), WebArena, OSWorld, GAIA, BrowseComp.

::code 3::

## Safety

The dangerous trio: **private data + untrusted content + a way to send things out**. With all three, prompt injection becomes a data leak. Remove at least one. See [[an-toan]].

```quiz
Q: In tool calling, who executes the tool?
A: Your program. The model only generates the tool name and arguments.
Q: Why return tool errors to the model instead of stopping?
A: Errors are information; the model can often fix itself, especially when the message lists valid values.
Q: What does $\text{pass}^k$ measure?
A: The probability of succeeding in all $k$ independent runs: reliability, not luck.
Q: When should you avoid multiple agents?
A: When the parts depend tightly on each other and need shared context.
```
