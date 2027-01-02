---
title: Retrieval metrics: Recall@k, MRR, MAP, nDCG
---
A search system returns an **ordered list**. Metrics must answer two questions: was it found, and is it near the top?

## The metrics

| Metric | Asks | Use when |
|---|---|---|
| **Hit@k** | is at least one right result in the top $k$? | FAQ |
| **Recall@k** | what share of the relevant documents was found? | candidate retrieval, RAG |
| **Precision@k** | how many of the $k$ results are right? | tight context |
| **MRR** | where is the **first** right result? | one answer is enough |
| **MAP** | mean precision at each relevant position | several relevant documents, yes/no labels |
| **nDCG@k** | how good is the order, with several relevance **levels**? | ranking, BEIR/MTEB |
| ERR, RBP | users stop once satisfied | web search |

## Formulas

$$\text{MRR}=\frac1{|Q|}\sum_q\frac1{\text{rank}_q}\qquad \text{AP}=\frac{1}{R}\sum_{k}P@k\cdot rel_k\qquad \text{DCG@}k=\sum_{i=1}^k\frac{2^{rel_i}-1}{\log_2(i+1)}$$

::math::
**Meaning.** **MRR**: at what rank is the first right result? Take the inverse. **AP**: each time a right document appears, note the precision so far, then average ($R$ is the number of right documents, $rel_k$ is 1 if rank $k$ is right). **DCG**: add up each document's value, divided by more the lower it sits.

**Why.** People read from the top and stop midway, so higher places must be worth more. $\log_2(i+1)$ grows slowly: rank 1 divides by 1, rank 3 by 2, rank 7 by 3. $2^{rel}-1$ makes one "very relevant" document beat several "slightly relevant" ones.

**Example.** Three queries have their first right result at ranks 1, 2 and 5: MRR $=(1+0.5+0.2)/3=0.57$. A level-3 document is worth $2^3-1=7$ points at rank 1 but only 3.5 at rank 3.
::endmath::

nDCG divides DCG by the DCG of the ideal order, so it lies in $[0,1]$. There are two DCG formulas: the one above uses $2^{rel}-1$, while `trec_eval` (and BEIR) uses $rel$ directly. They agree on 0/1 labels and differ on graded ones, so say which you used.

**By hand:** labels in returned order: right, wrong, right; 2 relevant documents in total.
$\text{RR}=1$; $\text{AP}=\frac12(\frac11+\frac23)=0.833$; $\text{DCG}=1+0+\frac1{2}=1.5$; ideal $1+\frac1{1.585}=1.631$; $\text{nDCG}=0.920$.

::play ndcg::

::code 1::

"best first" and "worst first" are identical on every metric except **nDCG**: only it understands levels of relevance.

## Where do labels come from?

- **Pooling** (TREC): merge the top $k$ of many systems and have people judge the pool.
- **LLM judges** (UMBRELA): cheap, high correlation at system level, but biased towards systems using the same LLM.
- **Synthetic**: an LLM writes questions from each passage. Too easy, since questions share words with the passage.
- **Clicks**: plentiful but position-biased; needs inverse propensity weighting.

> **Label-hole pitfall:** **unjudged** documents count as wrong. A new system that finds good things the old pool missed is unfairly punished. Check the share of judged results in the top k (judged@k), or use bpref.

::code 2::

Compare two systems on the **same queries**, with a confidence interval. 50 queries are rarely enough to see a 0.02 difference.

## Measuring with real users: A/B and interleaving

Offline labels are not users. **A/B**: split users into two groups and compare clicks or task completion; users differ a lot, so large samples are needed. **Interleaving**: mix the results of two systems into **one** list for the **same** person and count whose items get clicked. **Team draft** works like picking football teams: each round a coin flip decides who picks first, and each system takes its highest document not yet in the list.

::code 3::

Each person compares both systems, so differences between people (some click 50 times more than others) cancel; A/B has to absorb them in full. The price: interleaving only tells which system is preferred, not the effect on revenue or return visits.

## Choosing for RAG

Retrieval step: **Recall@k** with $k$ equal to the number of candidates sent to the reranker. After reranking: nDCG or precision at the number of passages the LLM really receives. Then measure the answers: [[rag-eval]].

```quiz
Q: When would you use MRR instead of nDCG?
A: When the user needs only one right answer and you care where it ranks.
Q: Why does nDCG divide by the ideal DCG?
A: So queries with different numbers of relevant documents are comparable on a 0–1 scale.
Q: Whom do label holes hurt?
A: New systems that find good documents nobody has judged; those count as wrong.
Q: Which metric matters most when fetching candidates before reranking?
A: Recall@k, because a reranker cannot rescue documents that were never fetched.
```
