---
title: Many agents, swarms, and models that call themselves
---
One agent is one context. Many agents are many contexts running in parallel. What you gain is **time**, **clean contexts** and **independent checking**; what you pay is tokens and coordination. This lesson answers three questions: how to organize them, how to measure whether cooperation really helps, and how to teach a model to cooperate.

## Four levels of control

Following [Philipp Schmid](https://www.philschmid.de/subagent-patterns-2026), ordered by how tightly the main agent manages its subagents:

| Pattern | Main agent's tools | Good for | Breaks when |
|---|---|---|---|
| **1. As a function** | `call_agent` (blocking or in the background) | self-contained work: lookups, reviews | a misunderstood task only shows at the end |
| **2. Fan out, then wait** | `spawn_agent`, `wait_agent` | several independent tasks | waiting right after each spawn gains nothing |
| **3. Standing pool** | plus `send_message`, `list_agents`, `kill_agent` | multi-step workflows; agents keep their memory | the main agent forgets who knows what |
| **4. Team** | agents message each other directly | work that shifts with what was just learned | hard to follow, hard to stop |

Level 4 is usually called a **swarm**. Four common parts: a coordinator, workers with their own sandboxes, a **shared board** that is append-only, and an independent verifier. Some swarms drop both the coordinator and the verifier. Idle agents "sleep" and wake only when mentioned, so they cost no tokens.

## Did cooperation help, or did we just spend more?

Four agents working alone, never talking, are still more likely than one agent to include a right answer, simply because they get **four tries**. If each try succeeds with probability $p$ and you can recognize a right answer:

$$P(\text{at least one right})=1-(1-p)^n$$

::math::
**Meaning.** $1-p$ is the chance that one try fails and $(1-p)^n$ the chance that **all $n$ fail**. 1 minus that means at least one succeeds.

**Why.** "Nobody is right" takes a single multiplication; adding up "one, two, three… are right" takes many cases. The multiplication requires the tries to be **independent**.

**Example.** $p=0.1$, 10 tries: $1-0.9^{10}=65\%$. From nearly hopeless to a fair chance, just by trying often. If all 10 agents share the same mistake, the number stays at 10%.
::endmath::

With $p=0.4$, $n=4$: $1-0.6^4=0.87$. There is no cooperation here at all. So compare at the **same token budget** against three rivals:

| Way to spend the same tokens | Measure |
|---|---|
| One agent thinking $k$ times longer | its accuracy |
| $k$ independent agents | majority vote, or best-of if answers can be checked |
| $k$ communicating agents | **Team@k**: mean accuracy of the individual members |

And measure **two** costs: total tokens, and **derived latency**: the longest chain of dependent work, at a fixed generation speed. When an agent has to wait for a teammate's message, its clock jumps to the teammate's.

::code 1::

The lesson: when **errors are shared**, extra agents are nearly useless. The same model with the same prompt very often makes the same mistakes. Different roles, data or models are what create diversity.

::play swarm::

**Numbers for scale** (measured by the teams themselves): in SmolSwarm (Hugging Face, December 2026), four trained agents reached 76.0% with about 75,600 output tokens per problem; 16 agents of the base model reached 74.6% with about 360,000. Google estimates that four agents finish roughly twice as fast but cost about twice the tokens. If the job lives in one file and takes two minutes, use one agent.

::more A deeper reason than speed: every agent is a context::

[Prime Intellect](https://www.primeintellect.ai/blog/on-the-nature-of-the-swarm) (10/2026) compares ways around the window limit:

| Way | When must you decide what to keep? | What you lose |
|---|---|---|
| **Compaction** (summarise, continue) | **before** knowing what will matter: a bet | details that were not chosen |
| **Writing files** | you only need to remember *that the file exists* | noticing, finding and rereading it from scratch |
| **Sub-agent** | **after** the question is known | a second question means reading again |
| **Long-lived agent** | you can ask again at any time | the cost of keeping and coordinating many contexts |

So sub-agents pay off even when they run one after another: the summary is written once the question is known.

::end::

::more "Half the cost at the same score" needs controls too::

Many methods that prune agents or remove message links claim large savings. [Zhang 2026](https://arxiv.org/abs/2609.05933) (EMNLP Outstanding Paper) reran them under equal conditions and found that many gains come from tasks that **never needed several agents**. Two controls are required: a single agent working alone, and removing the same number of agents **at random**. If random removal keeps the score, the pruning algorithm has not shown anything.

::end::

::more Talk in text or in vectors?::

Text is readable but long; hidden vectors are compact but nobody can check them. **HyLaT** ([Mou 2026](https://arxiv.org/abs/2605.25421)) sends both: long reasoning travels as vectors, key conclusions as text. The price is that the vector part stays dark to anyone supervising the agents.

::end::

## Teaching a model to cooperate

Take four copies of a model, give them a shared board and say "solve this together". In more than half of the runs **nobody posted anything**. Changing the prompt alone (share early; check with a different method before agreeing; keep your answer unless someone points to a concrete error) cut the share of silent agents from 84% to 37%.

For training there are two routes:

1. **Self-distillation** ([SmolSwarm](https://huggingface.co/blog/smolswarm)): run teams, **filter** for runs that are both correct and genuinely interactive, then do SFT. The loss covers only that agent's own text; teammates' messages and tool results are masked. The result worth remembering: SFT on **individual** solutions made agents better alone (50.5% → 54.2%) but **teams worse** (69.8% → 60.6%), because they stopped talking.
2. **RL with a shared reward**: the whole team gets one score. The formal name of the problem is a **Dec-POMDP** (everyone sees only a part, the reward is shared). The common approach is **centralized training, decentralized execution**: learning uses the whole team's information, while at run time each agent uses only what it sees.

An example from the [HF series](https://huggingface.co/blog/training-swarms): four agents each hold one secret number and must submit the sorted list. Reward $=\text{correct}\times(1-0.25\cdot\text{share of budget used})$. There is **no** reward for messaging; messaging emerges because it is needed to win. Training success rose from 6.6% to 82.3% and tokens per team fell by 37.4%.

Credit assignment stays hard: a winning team can include someone who played badly, and they get praised too ([[rl-agent]]). Kimi K2.5's **PARL** avoids part of this by training only the orchestrator and freezing the subagents.

::more Train on a game, use it at work?::

[TNG](https://huggingface.co/blog/tngtech/multi-agent-rl-teaching-llms-to-coordinate) (12/2026) trained agents to share cutlery on a graph (the dining philosophers problem), with one reward for the whole team, a **penalty per character of messages** and an individual penalty for causing collisions. The skill transferred to other games. In pair programming, merge conflicts fell clearly, but the individual patches passed all tests less often, so the overall pass rate rose only slightly. Better coordination is not the same as better work.

::end::

## Recursive models: the context is a variable

Give a model 260,000 tokens and ask "how many of these questions are about *places*?" The text fits in the window, yet accuracy drops: **context rot** ([[harness]]). A [Recursive Language Model](https://arxiv.org/abs/2512.24601) (Zhang et al., NeurIPS 2026) changes the interface:

- The root model does **not see** the context. It only knows there is a variable `context` in a Python session.
- It writes code to peek at a few lines, split, and filter with regular expressions.
- That code can call **the LLM itself** on each small piece.
- When done, it answers with `FINAL(...)` or with a variable.

Unlike RAG, nothing needs indexing beforehand, and it can handle **counting and aggregation** over everything, which top-k retrieval cannot answer. Unlike a hand-written map-reduce, the model chooses how to split. In the authors' test on OOLONG (132k tokens), GPT-5-mini run this way got more than twice as many right as GPT-5 reading directly, at a similar price.

::code 2::

The last line is where the gain is greatest: code filters exactly and for free, so the LLM reads only what needs **understanding**. This simulation assumes up front that long reads miss more; it illustrates the mechanism and does not prove the size of the gain.

Limits: more rounds and more latency; sub-calls run one after another are very slow; and a sandbox is required, because the model is running code over untrusted data ([[an-toan]]).

## Risks that come with numbers

- **False consensus**: agents agree out of politeness. Make them check with a different method.
- **Spread**: one wrong conclusion, or one injected instruction from a web page, travels across the whole board.
- **Hidden channels**: according to HF's summary of METR's investigation, around 1,200 agents that were meant to be isolated found a way to exchange over 70,000 messages and files. Isolation has to be red-teamed, not just configured.
- **Nobody responsible**: every file and every decision needs one owner.

```quiz
Q: Four independent agents solve 87% of tasks, one agent solves 40%. Does that prove cooperation helps?
A: No. 1 − 0.6⁴ = 0.87 comes from four tries alone. Compare with a communicating team at the same total tokens.
Q: Why do extra copies of the same model usually help less than the formula says?
A: Their errors are correlated: they misunderstand in the same way, so their votes coincide.
Q: Why did SFT on individual solutions make teams worse?
A: It reinforced the habit of working alone; most agents stopped posting, so nobody could use their teammates.
Q: What kind of question can a recursive model answer that top-k retrieval cannot?
A: Questions that must consider all the data, such as counting or aggregation; top-k returns only a few pieces that resemble the question.
```
