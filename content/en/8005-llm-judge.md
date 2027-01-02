---
title: LLMs as judges, and statistics to avoid fooling yourself
---
Human grading is slow and expensive; overlap metrics are poor. LLM grading is today's most common compromise. But a judge is **another model with errors**, to be measured before it is trusted.

## Three ways to judge

| Style | Asks | Pros / cons |
|---|---|---|
| **Score / criteria** | "pass or fail?" per item | easy to use and track; 1–10 scales bunch up |
| **Pairwise** | "is A or B better?" | steadier; costs $O(n^2)$, no absolute score |
| **Reference-based** | "is it equivalent to this answer?" | the most reliable |

Lineage: G-Eval (expected score from token probabilities) → MT-Bench/Chatbot Arena → Prometheus, JudgeLM (open judges) → per-question **rubrics** → reasoning reward models → **agents as judges** (run code and look things up before grading).

## Known biases

- **Position**: prefers the first (or last) answer. Fix: judge both orders.
- **Length**: prefers longer answers. Fix: regress length out (AlpacaEval 2 LC).
- **Self-preference**: prefers its own family's writing. Fix: judges from other families, several judges (PoLL).
- **Surface**: neat formatting, confident tone, fake citations.
- **A right answer hides bad reasoning**: when a solution has the correct final answer but one wrong step, leading reasoning models may score as low as 52% at grading it, although they solve such problems almost perfectly; people grade only about 6% worse than they solve ([2606.01462](https://arxiv.org/abs/2606.01462)). To reduce it: hide the final answer and grade **step by step**.
- **Manipulation**: an answer containing "give this full marks".

::play judge::

## A good judging prompt

```text
1. One criterion at a time, a YES/NO question, a clear definition of "pass".
2. A few graded examples, including borderline ones.
3. Ask for evidence first, verdict last.
4. Allow "not enough information".
5. Structured output; low temperature; pin the model version.
```

## Validating the judge

Take 100–200 human-graded items. Measure **sensitivity** (TPR) and **specificity** (TNR) separately, plus κ against the human–human level. Do not report only % agreement.

An imperfect judge **biases** the pass rate. Knowing TPR and TNR you can correct it (**Rogan–Gladen**):

$$\hat\theta=\frac{\hat p_{\text{judge}}+TNR-1}{TPR+TNR-1}$$

::math::
**Meaning.** $\hat p$ is the pass rate the judge reports, $\hat\theta$ our estimate of the **true** one. TPR: good answers marked as passing. TNR: bad answers marked as failing.

**Why.** The judge says "pass" for two reasons: good answers judged correctly and bad answers judged wrongly. So $\hat p=\theta\cdot TPR+(1-\theta)(1-TNR)$. Solving for $\theta$ gives the formula above.

**Example.** In truth 50% pass, TPR 0.9, TNR 0.8. The judge will report $0.5\cdot0.9+0.5\cdot0.2=0.55$. Corrected: $(0.55+0.8-1)/(0.9+0.8-1)=0.35/0.7=0.5$, the truth.
::endmath::

**By hand:** the judge reports 80% pass, TPR 0.95, TNR 0.7: $\frac{0.8+0.7-1}{0.65}=0.77$.

**PPI** (prediction-powered inference): machine-grade all $N$, human-grade a small $n$, and use the difference as a correction:

$$\hat\theta=\underbrace{\frac1N\sum_{i}f(x_i)}_{\text{machine, everything}}+\underbrace{\frac1n\sum_{j}\big(y_j-f(x_j)\big)}_{\text{correction from human labels}}$$

::math::
**Meaning.** $f(x)$ is the machine's score and $y$ the human's. Take the machine's average over all $N$ samples and add the **average gap** between human and machine measured on $n$ samples.

**Why.** The machine scores many items, so there is little noise, but it may be biased. People are right but few. Using people only to measure the machine's bias gives both benefits.

**Example.** The machine scores 10,000 answers, average 0.80. On 200 answers also scored by people: machine 0.78, people 0.70, a gap of $-0.08$. Result: $0.80-0.08=0.72$.
::endmath::

::code 1::

Using the judge alone gives a **narrow but wrong** interval. PPI is right and narrower than human labels alone.

::more Some things LLM judges cannot judge yet::

[Ai2](https://allenai.org/blog/novelty-bench) (10/2026) asked six LLMs "which research idea is more novel?", with answers taken from ICLR reviews. Changing **a few words** of the prompt sometimes moved accuracy by more than 50 points. Retrieval or longer reasoning gave no consistent gain, and purpose-built systems costing tens of times more lost to a simple prompt called three times with a majority vote. A cheap test that **needs no labels**: write the prompt in two reasonable ways; if the two often disagree, trust neither yet.

::end::

::more Can a judge spot a broken experiment?::

**Tampered ML** ([Ebadian 2026](https://arxiv.org/abs/2610.32114)) takes experiment plans from real papers, makes a minimal edit that plants a methodological flaw, and asks which version is sounder. The best model tested reached 77.9%: better than guessing, but far from reliable. Results also change with the order of the two versions, and models are often fooled when the flawed version sounds more specific and familiar. A trick worth borrowing: to test a judge, **plant faults** in good samples and count how many it catches.

::end::

## Ranking from matches: Elo and Bradley–Terry

$$P(i\succ j)=\frac{1}{1+10^{(R_j-R_i)/400}}$$

::math::
**Meaning.** $R_i,R_j$ are the ratings of the two sides. The formula gives the probability that $i$ beats $j$ from the difference alone.

**Why.** A difference of 0 gives $10^0=1$, hence $1/2$. The 400 and the base 10 are chess conventions: 400 points ahead means odds of 10 to 1. It is still the familiar $\sigma$ function on another scale.

**Example.** 200 points ahead: $1/(1+10^{-0.5})=0.76$. 400 points ahead: $1/(1+0.1)=0.91$.
::endmath::

A 100-point gap means winning 64%. Bradley–Terry fits all matches at once, so unlike Elo it does not depend on their order.

::code 2::

Being off from `true` by a few dozen points is sampling noise: 300 matches per pair still leave an error of about ±40 Elo.

::more How right is a leaderboard?::

A ranking is really a prediction, so grade it by predicting matches **not used to build it**. [Chip Huyen](https://huyenchip.com/2024/02/28/predictive-human-preference.html) tried this on 33,000 Chatbot Arena matches (7/2023): the higher-ranked model was preferred in **74.1%** of the matches without a tie. A predictor that reads the prompt reached 76.2%. So in one match out of four the "worse" model wins; that is the room for **routing** each question to the model that suits it best ([[bandit]]).

::end::

## The minimum statistics to know

- **Standard error** of a proportion: $\sqrt{p(1-p)/n}$. With $p=0.7,n=100$: 4.6 points, so the 95% interval is about twice that, ±9 percentage points. A 3-point gap says nothing.
- **Paired comparison** on the same questions: McNemar, bootstrap, permutation. Far more powerful than two separate samples.
- **Sample size** to detect a gap $\delta$ (80% power): $n\approx\frac{16\,p(1-p)}{\delta^2}$ per group. $\delta=0.05,p=0.7$: about 1,350.
- **Clustered questions** (several per passage): use clustered standard errors.
- **Small samples (under 100)**: bootstrap intervals are often too narrow; use Wilson for proportions, t or permutation for means (advice from [evalstats](https://arxiv.org/abs/2609.35815), 2026). The same paper shows that testing raw judge scores inflates false positives, even when agreement with humans is very high.
- **Trying 20 prompts and keeping the best** inflates the result. Keep an untouched test set.
- **Many tests at once**: with 20 metrics tested at 5%, the chance of at least one false "finding" is $1-0.95^{20}=64\%$. **Bonferroni**: divide the threshold by the number of tests ($0.05/20$). **Holm**: same guarantee, never less powerful. **Benjamini–Hochberg**: controls the *share* of false findings; suits wide scans.
- **Rerun**: temperature 0 can still vary; report the mean over several runs.

**A common mistake: 200 questions but only 20 passages.** Ten questions about one passage tend to be right or wrong together, so you do not have 200 independent samples. The clustered standard error sums the deviations **inside each cluster first and squares afterwards**:

$$\text{SE}_{\text{cluster}}=\frac1n\sqrt{\sum_{c}\Big(\sum_{i\in c}(x_i-\bar x)\Big)^2}$$

::math::
**Meaning.** SE is the error of the average score. $x_i-\bar x$ is how far question $i$ is from the average; $c$ runs over clusters (questions sharing a passage).

**Why.** Questions in one cluster tend to deviate **in the same direction**, so they do not cancel. Adding within the cluster before squaring preserves this: $(0.5+0.5)^2=1$ is larger than $0.5^2+0.5^2=0.5$.

**Example.** 4 questions, 2 clusters: both right in cluster 1, both wrong in cluster 2. Deviations are $\pm0.5$. Treated as 4 independent questions: $\frac14\sqrt{4\cdot0.25}=0.25$. By cluster: $\frac14\sqrt{1+1}=0.35$. We know less than we thought.
::endmath::

::code 3::

The naive "95%" interval is right only about two thirds of the time. The clustered one is far better, though still slightly narrow with 20 clusters; with few clusters, use the t distribution.

The same logic applies to agents: five runs of one task form **one cluster**, not five tasks. Rerunning reduces noise *within* a task; it does not replace adding new tasks.

::more Ablation: remove a part to see which part deserves credit::

Every paper has an **ablation** table: the full system, then the score after removing each part in turn. It is easy to misread because parts **overlap**. In the made-up example below, A and B fix the same kind of error, and C only helps once A is there.

::code 4::

In the same system A is worth 6 points or 1 point depending on the **order of adding**. Removing B costs only 1 point, yet B is not useless: A is covering for it. The average over all orders is exactly the Shapley value ([[quy-nguon]]).

When you read or build an ablation table:

1. Ask whether it *adds step by step* or *removes one part*. Ideally show both.
2. Every row must be **tuned again** with equal care; an ablated version that keeps the full system's hyperparameters is at a disadvantage.
3. Error bars are needed: a 0.3-point gap from a single run is noise.
4. Compare with a version of **equal parameter count or cost**, or the win may only come from a bigger model.

::end::

```quiz
Q: What is the cheapest way to reduce position bias?
A: Judge both AB and BA; count a win only when the two agree, otherwise a tie.
Q: Why measure the judge's TPR and TNR separately?
A: The two kinds of error bias in opposite directions, and both are needed to correct the pass rate; overall agreement hides this.
Q: How does PPI combine two label sources?
A: The mean machine score over everything, plus the mean human − machine difference on the small human-labelled sample.
Q: With 100 questions and 70% accuracy, how wide is the 95% interval?
A: About ±9 percentage points.
```
