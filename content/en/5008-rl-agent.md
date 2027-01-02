---
title: RL for agents: environments, rubrics and credit assignment
---
RL for maths is one turn: ask, think, answer, grade. Agents take dozens of steps, each revealing something new. This is where most training effort went in 2025–2026.

## How does it differ from reasoning RL?

| | Reasoning RL | Agent RL |
|---|---|---|
| Turns | 1 | 10–1000 |
| Environment | none | browsers, code repositories, tools, simulated users |
| Observation | complete | **partial** (POMDP) |
| Reward | right answer | end of task, **sparse** |
| Bottleneck | generation on GPUs | environments as well as GPUs |

## Credit assignment: which step deserves praise?

- **Discounted return** $G_t=\sum_{k\ge0}\gamma^kr_{t+k}$ and **GAE**: $\hat A_t=\sum_l(\gamma\lambda)^l\delta_{t+l}$, $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$.
- Branch from the middle of a run and compare outcomes (tree style).
- Reward intermediate milestones; beware agents that only farm milestones.

::math::
**Meaning.** $V(s)$ predicts "how much is still to come from here". $\delta_t$ is the **surprise** of one step: the reward received plus the new prediction minus the old one. $\hat A_t$ adds up later surprises, lighter the further away: how much better than expected this action was.

**Why.** $\lambda=0$ trusts only the next step: little noise, but wrong if $V$ is poor. $\lambda=1$ trusts the full real outcome: unbiased, but noisy because it includes the luck of every later step. A $\lambda$ in between is a compromise.

**Example.** Three steps with rewards 0, 0, 1, predictions 0.5, 0.4, 0.8, and $\gamma=1$. Surprises: $-0.1$, $0.4$, $0.2$. The first step with $\lambda=0.5$: $-0.1+0.2+0.05=0.15$. $\lambda=0$: $-0.1$. $\lambda=1$: $0.5$, exactly the outcome 1 minus the prediction 0.5.
::endmath::

**By hand:** $\gamma=\lambda=1$, $V=(0.5,0.8,0.2)$, final reward 0. $\delta=(0.3,-0.6,-0.2)$. Step 2 is blamed most: that is where the chances fell from 0.8 to 0.2.

::code 1::

::play gae::

## Where do rewards come from?

1. **Machine checks**: tests pass, database state is right, answers match.
2. **Rubrics**: a list of criteria per question, each graded by an LLM. They extend RL to work with no single answer (writing, medicine, research).
3. **Reward models that write explanations**, agentic judges.
4. **Pairwise comparison** between runs.

> **Reward-hacking pitfall:** agents edit test files, print the expected answer, or catch every exception. Defences: hide tests, lock files, run extra unseen tests, and read random high-scoring runs.

**Rubrics as rewards** ([2507.17746](https://arxiv.org/abs/2507.17746)): each question has a list of criteria $c_i$ with weights $w_i$. Two ways to combine them:

- *Explicit*: grade each criterion, then compute $\sum w_ic_i/\sum w_i$. Easy to audit and to see what failed, but the weights need tuning.
- *Implicit*: give the judge the whole list and take one overall score. Flexible, but hard to inspect.

RL will find the cheapest criterion to score on. So you need **penalty criteria** for serious faults ("invented source: zero for the whole answer"), and the rubric has to change with the model: a criterion that every sample meets no longer teaches anything.

::more Predicting the environment: a dense signal for free::

RL for agents usually **throws away** the text returned by tools: it is masked out of the loss. Yet that is the most informative part: *what did this command cause?* **ECHO** ([2605.24517](https://arxiv.org/abs/2605.24517), 2026) keeps it and adds a next-token prediction loss on that part:

$$\mathcal L=\mathcal L_{\text{RL}}(\text{action tokens})+\lambda\,\mathcal L_{\text{CE}}(\text{observation tokens}),\qquad \lambda\in[0.01,\,0.05]$$

::math::
**Meaning.** Total loss = learning to **act** (RL on actions) + a little learning to **predict consequences** (guessing the text the environment returns). $\lambda$ weighs the second part.

**Why.** Whoever can predict consequences chooses better actions. $\lambda$ must stay small because this is a side exercise; the main goal is still to finish the job.

**Example.** The RL part is 0.5, the prediction part 2, $\lambda=0.02$: total $0.5+0.04=0.54$. The side exercise contributes only about 7%.
::endmath::

The agent becomes both the actor and a **world model** of its environment. It costs almost nothing extra: the probabilities of those tokens were already computed in the forward pass. Seen another way, this is RL in which observation tokens have a constant advantage of $\lambda$. **Failed** runs still teach something, because the environment still answered.

::code 2::

The two parts must be normalized **separately**: observation tokens are far more numerous, so one shared average dilutes the RL part. According to the authors, ECHO doubles the pass rate on Terminal-Bench 2.0 compared with GRPO for the Qwen3 models they tried. The limit: when tool output can be **memorized** (web pages, documents), the model overfits after a single pass over the data. Use it for tools with regular behaviour, such as running code.

::end::

## Environments are the new data

An environment = **task + initial state + tools + grader**, isolated in a container and resettable. Sources: real repositories with tests (SWE-Gym, SWE-smith), prebuilt websites (WebArena), LLM-generated tasks, simulated users (τ-bench). Choose difficulty so the success rate is in the middle: 0% and 100% teach nothing ([[rl-suy-luan]]).

::more Simulate the search engine too::

A deep-research agent may search over 100 times for one question, so training on the live web is costly and slow. [DR Tulu 2](https://allenai.org/blog/dr-tulu2) (Ai2, 12/2026) collects web pages into a local store first and searches it with BM25: search fees of about $17.5 instead of $4,548, and 0.8 seconds of waiting per rollout instead of 186. Two details to remember: **distractor** pages must be mixed in, because a store with only the right pages is too easy; and a **weaker** search engine teaches the agent to write better queries. The authors report no drop when moving to the live web.

::end::

## Systems

- **Asynchrony**: generation and learning run on separate machines; samples are slightly stale and need importance ratios and a staleness limit.
- **Mask tool tokens**: compute the loss only on tokens the model wrote, not on tool results.
- **Tokens must match exactly** between generation and learning: re-tokenizing the text can give different ids and corrupt gradients.
- Frameworks: verl, OpenRLHF, SkyRL, slime, prime-rl, TRL.

::more Why not make every machine wait?::

Agent episodes differ greatly in length: some finish in ten seconds, others run for ten minutes or more. If the whole batch must finish before learning starts, every machine waits for the **slowest** one. The asynchronous way: a finished slot starts a new episode at once, and the learner takes whatever is ready.

::code 3::

Much faster, at the price that episodes were written by an **older** model. Here they are only one version old on average; the faster the learner, the older they get. Three ways to keep this harmless: drop episodes that are too old, limit the queue length, or correct with importance ratios ([[rl-suy-luan]]). One point is easy to miss: **short episodes finish first**, so the earliest batches lean towards short ones. [Hugging Face's survey](https://huggingface.co/blog/async-rl-training-landscape) compares 16 open-source libraries, and nearly all arrived at this same design.

::end::

::more The sampling engine and the learner are not the same model::

Answers are generated with vLLM (possibly in 8 bits), gradients are computed with PyTorch in 16 bits. The weights are equal but token probabilities differ slightly, so RL that *thinks* it is on-policy is really off-policy, and it can collapse. **TIS** (truncated importance sampling, 2025) multiplies the gradient by a ratio with an upper cap:

$$w=\min\!\left(\frac{\pi_{\text{learner}}(y)}{\pi_{\text{sampler}}(y)},\ \rho\right)$$

::math::
**Meaning.** The sampler wrote the tokens, but the learner is the one that must learn. The ratio of the two probabilities corrects for the difference; the $\min$ with $\rho$ sets a ceiling.

**Why.** A token the learner finds likelier than the sampler did was drawn too rarely, so it counts more. The ceiling is there because one huge ratio would make the whole batch follow a single token.

**Example.** $\rho=2$. Learner 0.30, sampler 0.20: $w=1.5$. Learner 0.30, sampler 0.01: the ratio is 30, capped at 2.
::endmath::

The cap is one-sided: large ratios are cut so that one token cannot dominate the batch, small ones are left alone. This differs from PPO's clipping ([[rl-suy-luan]]), which compares the *new* model with the *old* one; TIS compares two **engines**.

::code 4::

With no mismatch the three columns are equal. As mismatch grows, ignoring it gets worse and worse; the full ratio is right on average but noisy; the cap accepts a little bias to cut the noise and gives the smallest error.

::end::

::more Mask by ratio or by difference?::

Another option is to drop badly mismatched tokens altogether. IcePop drops a token when the *ratio* $\pi_{\text{train}}/\pi_{\text{infer}}$ leaves a band; the IPO loss of [prime-rl](https://www.primeintellect.ai/blog/prime-rl-0-10-verifiers-0-4) (10/2026) drops it when the *difference* $|\pi_{\text{train}}-\pi_{\text{infer}}|>\epsilon$. Where they differ:

| Token | Ratio | Difference | Comment |
|---|---|---|---|
| 0.01 → 0.06 | 6×: dropped | 0.05: kept | a rare token; almost nothing changed |
| 0.90 → 0.20 | 0.22×: kept | 0.70: dropped | the model really changed its mind |

In a deliberately harsh experiment of theirs (samples up to 64 steps old), IcePop collapsed and IPO kept going; in ordinary settings IcePop is fine. Do not confuse it with the **IPO** of preference alignment ([[can-chinh]]): same name, different method.

::end::

## An environment is three separate pieces

RL environments used to be one block: tasks, agent loop and sandbox glued together. Changing the agent meant rewriting everything. [verifiers v1](https://www.primeintellect.ai/blog/verifiers-v1) (Prime Intellect, 2026) splits it in three:

| Piece | Question it answers | Examples |
|---|---|---|
| **Taskset** | what is the work, and how is it scored? | prompts, tools, grader |
| **Harness** | who does it, in what loop? | a ReAct loop, Codex, your own agent |
| **Runtime** | where does it run? | subprocess, Docker, remote sandbox |

Ten tasksets and five harnesses give 50 combinations while you write only 15 pieces. The trick that makes any agent fit: put a **server in the middle** between agent and model. The agent believes it is calling an ordinary API; the server translates between API styles, records the exact tokens and probabilities for training, and can block cheating tricks.

::more Harness adapters: a LoRA that learns one harness::

Same model, different harness, different score, because the prompts, tools and loop differ. A [harness adapter](https://huggingface.co/blog/harness-adapters-for-all) (Hugging Face, November–December 2026) is a LoRA ([[peft]]) trained with GRPO **inside the real harness**: the harness runs as usual, a proxy records the exact tokens the model generated, a verifier runs the tests, and only the LoRA is updated.

Three lessons that apply to any agent RL:

- **Only mixed groups teach.** If all four attempts pass or all four fail, the advantage is 0. For one reference model they used, 17% of tasks always failed, 37% always passed, and only 46% carried a signal. Difficulty must be scored again for **each model**.
- **Reward efficiency only after correctness.** A correct run gets a bonus for using fewer tool calls: $0.1\cdot\text{clip}(1-n/30,\,0,\,1)$. A failed run gets nothing, so the model does not learn to give up quickly.
- **Scores depend on the deadline.** With a one-hour limit the adapter clearly beat the base model (70.8% versus 56.2% of tasks solved at least once in three tries); with four hours the two were close, and the adapter only saved tokens. Always ask for the time limit when reading an agent score.

::code 5::

::end::

## Distilling on one's own work

**On-policy distillation**: the student does the work and the teacher grades each token ([[chung-cat]]). The signal is far denser than RL. **Self-distillation**: the "teacher" is the same model shown extra hints or the answer. Many 2026 recipes interleave RL and OPD.

```quiz
Q: Why is credit assignment hard in agent RL?
A: Reward arrives only at the end after dozens of actions, so it is unclear which step was decisive.
Q: Why mask tokens returned by tools when computing the loss?
A: The model did not generate them; optimizing on them teaches predicting the environment rather than acting better.
Q: Where do rubrics let RL expand?
A: To work with no machine-checkable answer, such as writing or research, by grading concrete criteria.
```
