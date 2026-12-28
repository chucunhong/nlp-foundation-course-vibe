---
title: Bandits: try something new, or use what works?
---
You have three prompts and do not know which is best. Each user turn can test only one. Splitting evenly wastes turns on bad prompts; settling early risks settling on the wrong one. This is the **multi-armed bandit**: the simplest form of RL, with no state, only actions and rewards. It sits underneath tree search (MCTS), adaptive A/B tests, recommendation, model routing and training-data selection.

## Measuring with regret

Arm $a$ has mean reward $\mu_a$, and the best arm has $\mu^*$. **Regret** after $T$ turns is what you lost compared with someone who knew the answer in advance:

$$R_T=\sum_{t=1}^{T}\left(\mu^*-\mu_{a_t}\right)$$

Choosing at random makes $R_T$ grow **linearly** in $T$. Good algorithms grow as $\log T$, and no "consistent" algorithm can beat that order (the Lai–Robbins lower bound, 1985).

## Four strategies

| Strategy | Selection rule | Remarks |
|---|---|---|
| Greedy | arm with the highest average | can get stuck on a bad arm forever |
| **ε-greedy** | with probability ε, pick at random | easy; with a fixed ε, regret still grows linearly |
| **UCB1** | $\hat\mu_a+\sqrt{\dfrac{2\ln t}{n_a}}$ | "optimism under uncertainty": rarely tried arms get a large bonus |
| **Thompson** | draw $\tilde\mu_a$ from the posterior, pick the largest | often the best in practice; copes well with delayed feedback |

**UCB1 by hand** at turn $t=100$. Arm A: tried 80 times, average 0.60. Arm B: tried 20 times, average 0.50. $\ln 100=4.605$. A's bonus is $\sqrt{9.21/80}=0.34$, B's is $\sqrt{9.21/20}=0.68$. Scores: A 0.94, B **1.18**. Pick B, despite its lower average, because we know too little about it.

**Thompson with success/failure**: each arm keeps a Beta distribution. Start at Beta(1, 1); a success adds 1 to $\alpha$, a failure adds 1 to $\beta$ ([[xac-suat]]). An uncertain arm has a wide distribution, so it sometimes draws a high number and gets another try; an arm that is clearly bad almost never does.

::code 1::

Notice three things. Greedy is only a little better than random, and its **worst run** is terrible: it got stuck. UCB1 has a theoretical guarantee but explores a lot when the arms are close, so over the first 5,000 turns it even loses to ε-greedy; its guarantee is about the long run. Thompson wins here with no parameter to tune.

::play bandit::

## Contextual bandits: routing between models

A small model is enough for easy questions; only hard ones need the large one. The best arm **depends on the question** $x$. **LinUCB** (2010, originally for news recommendation) assumes reward is linear in $x$, keeps one ridge regression per arm and adds a bonus for uncertainty:

$$\text{score}_a=\hat\theta_a^\top x+\alpha\sqrt{x^\top A_a^{-1}x},\qquad A_a=I+\sum x x^\top$$

The square root is large when $x$ is unlike anything arm $a$ has seen. This lets a **router** ([[chon-model]]) learn while serving, needing only a good/bad signal for the model that *was chosen*.

::code 2::

## Learning from old logs: off-policy evaluation

You have logs from the old router and want to know how good a new one is **without running it**. Averaging the reward where the two agree is biased, because the old router did not choose uniformly. **Inverse propensity scoring** (IPS) corrects this:

$$\hat V(\pi)=\frac1n\sum_i \frac{\pi(a_i|x_i)}{\pi_0(a_i|x_i)}\,r_i$$

Turns the old router rarely chose count for more. It is right on average, but its variance is large when $\pi_0$ is small. **SNIPS** divides by the sum of the weights; **doubly robust** combines it with a model that predicts reward. The hard requirement: logging must involve randomness, and you **must store the probability used**.

::code 3::

The naive average is below the truth: the large model was handed all the hard questions. The same trap awaits anyone comparing two models from production logs.

## Where you meet it again

| Place | Arms | Reward |
|---|---|---|
| **MCTS** (UCT, 2006) | next branch | win/loss; every node is a UCB |
| Early stopping in hyperparameter search (successive halving, Hyperband) | configurations | score after a few steps; drop the worse half |
| Prompt selection (APE and OPRO use related ideas) | prompts | score on a small set |
| Online ranking ([[do-do-truy-hoi]]) | order of results | clicks |
| RLHF, GRPO ([[rl-suy-luan]]) | whole responses | score; a "contextual bandit" if the response counts as one action |

**A/B test or bandit?** An A/B test splits evenly, so it estimates the difference cleanly and is easy to explain. A bandit loses less while testing, but bad arms collect little data, so their confidence intervals are wide and the estimates are biased. For a long-lived decision that needs a convincing number: A/B. For many short-lived options: a bandit.

> **Trap:** rewards drift over time (the model is updated, seasons change). A standard bandit trusts the past too much; use a sliding window or discount old data.

Further reading: [Lilian Weng, The Multi-Armed Bandit Problem](https://lilianweng.github.io/posts/2018-01-23-multi-armed-bandit/).

::more Adding states: MDPs, the Bellman equation, Q-learning::

A bandit has a single step. When today's action changes tomorrow's situation we have an **MDP** (Markov decision process): states $s$, actions $a$, rewards $r$, and a discount factor $\gamma$ (later rewards are worth less). If the state is only partly visible, as for an agent that has read just part of a codebase, it is called a **POMDP**.

The **value** $V(s)$ is the total reward expected from $s$ onwards under the best play. The **Bellman equation** says: value today = immediate reward + discounted value of where you land.

$$V(s)=\max_a\big[r+\gamma V(s')\big]$$

**By hand**, a corridor of 6 cells with a prize of 1 in the last one, $\gamma=0.9$: the cell next to the prize is worth 1; the one before it $0.9$; then $0.81$; $0.73$; $0.66$. If the rules are unknown, use **Q-learning**: learn $Q(s,a)$ by trying, each time pulling the estimate towards $r+\gamma\max Q(s',\cdot)$.

::code 4::

| Family | Learns | In LLMs |
|---|---|---|
| **Value-based** (Q-learning, DQN) | $Q(s,a)$, then takes the largest | rarely used: there are tens of thousands of tokens to choose from |
| **Policy-based** (REINFORCE, GRPO) | the action probabilities directly | [[rl-suy-luan]] |
| **Actor–critic** (PPO) | both: a critic predicts $V$ to reduce the actor's noise | [[can-chinh]] |

::end::

```quiz
Q: Why can pure greedy fail forever?
A: If the best arm is unlucky in its first few turns, its average is low and it is never tried again to correct the estimate.
Q: In UCB1, what favours an arm that was rarely tried?
A: The square-root term (2 ln t / n): a small n gives a large bonus, which shrinks as the arm is tried more.
Q: To use IPS later, what must the system log?
A: The context, the chosen action, the reward, and the probability with which the old system chose that action; every action you want to evaluate must have had a probability above 0.
Q: When should you use an A/B test rather than a bandit?
A: When you need a trustworthy, easily explained estimate of the difference for a long-lived decision.
```
