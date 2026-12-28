---
title: Inside a search engine: indexes, probability, links and clicks
---
[[bm25]] gives a scoring formula. This lesson answers the other three questions: where the formula **comes from**, how an engine **runs it** over billions of pages, and what it **learns** from links and users.

## Positional indexes

A list of documents containing a word is not enough to find the phrase "machine learning": you must know whether the words are **adjacent**. A **positional index** also stores where each occurrence is. Phrase search = intersect the two lists, then check that the second position equals the first plus 1.

::code 1::

Tricks for running at scale:

| Problem | Remedy |
|---|---|
| Collection larger than RAM | **SPIMI**: build the index block by block in RAM, write to disk, then merge |
| A steady stream of new documents | a small in-memory index + periodic merges (Lucene calls these *segments*) |
| Intersecting long lists | **skip pointers**: jump over stretches that cannot match |
| Only the top 10 is needed | WAND; **tiered indexes**: search the tier of good documents first, go lower only if needed |
| Many machines | split by document, each returns its top k, one machine merges |

## Where BM25 comes from

The **probability ranking principle** (PRP): if documents' relevance is independent, ranking by decreasing $P(\text{relevant}\mid d,q)$ is optimal. Assume words occur independently (the **Binary Independence Model**), and let $p_t,u_t$ be the probability that a relevant / non-relevant document contains word $t$. The score becomes a sum of weights:

$$w_t=\log\frac{p_t(1-u_t)}{u_t(1-p_t)}$$

Knowing nothing about relevance, set $p_t=0.5$ and estimate $u_t\approx n_t/N$: $w_t\approx\log\frac{N-n_t}{n_t}$. That is BM25's **IDF**. Frequency saturation and the length penalty were added later.

**By hand:** $N=1000,n_t=10$: $w_t=\ln\frac{990}{10}=4.6$. A word found in 500 documents: $w_t=0$.

**The second road, language models**: each document is a unigram model; rank by the probability that it **generates the query**. Dirichlet smoothing: $P(t\mid d)=\frac{tf+\mu P(t\mid C)}{|d|+\mu}$ ([[ngram]]). In practice the two roads perform about equally.

## Relevance feedback and query expansion

Users type 2–3 words; documents use other words. **Query expansion** adds related words from a thesaurus, query logs or an LLM. **Rocchio** pulls the query vector towards good documents and away from bad ones. **Pseudo-relevance feedback** (RM3) simply assumes the top 10 are good: it usually helps, but if the top 10 are wrong the query is dragged off course (*query drift*).

## Links as votes: PageRank and HITS

Picture a random surfer: with probability $d=0.85$ they follow a random link on the page, otherwise they jump to a random page. **PageRank** is the share of time spent on each page:

$$PR(j)=\frac{1-d}{N}+d\sum_{i\to j}\frac{PR(i)}{\text{number of links out of }i}$$

**By hand:** A→B, A→C, B→C, C→A. Solving gives $PR(A)=0.388$, $PR(B)=0.215$, $PR(C)=0.397$. C is highest with two votes; A is close behind with a single vote, because that vote comes from C.

::code 2::

::play pagerank::

**HITS** separates two roles: *hubs* (pages pointing to many good places) and *authorities* (pages pointed to by good hubs). Link farms are why real engines use hundreds of signals, not PageRank alone. The idea lives on in TextRank ([[hoi-dap]]) and HippoRAG ([[rag-nang-cao]]).

## Learning from clicks

Clicks are cheap and plentiful but **biased**: people click the first result because it is first. The **position-based model** (PBM): $P(\text{click})=P(\text{position }k\text{ is seen})\times P(\text{relevant})$. To recover relevance, divide by the probability of being seen (**IPW**). The **cascade model**: users read from the top and stop at the first satisfying result.

::code 3::

Here the viewing probabilities are given; in real life they must be estimated, from those very random swaps or with EM.

## From a formula to learning to rank

**Learning to rank**: feed BM25, PageRank, freshness, click rates and so on as features to a model ([[cay]]). There are three kinds of loss: per document (*pointwise*), per pair (*pairwise*: RankNet), and per list (*listwise*: LambdaMART). Today a cross-encoder is usually the strongest feature ([[dense-retrieval]]).

**Diversity**: "jaguar" may be a car or a cat, so the top 10 should contain both. **α-nDCG** discounts documents that repeat an aspect already covered. **Cranfield-style evaluation** (since the 1960s): a fixed collection + queries + relevance labels; TREC and BEIR follow this mould ([[do-do-truy-hoi]]).

::more Writing to be cited by answer engines: GEO::

SEO optimizes a page's rank. When the search engine writes the answer itself, web authors want their page **cited** in that answer: **generative engine optimization** ([Aggarwal 2023](https://arxiv.org/abs/2311.09735)). The original paper reports visibility gains of up to 40% in its experiments, depending on the domain; adding source citations, quotations and statistics helped. For anyone building RAG this is a warning: web content may be written to please the model, or even carry injected commands ([[an-toan]]), so score a source's trustworthiness separately from its relevance.

::end::

```quiz
Q: What does a positional index add to an ordinary inverted index, and why?
A: The position of every occurrence, so that exact phrases and nearby words can be found.
Q: Where does BM25's IDF come from?
A: From the Binary Independence Model weight when nothing is known about relevance (p = 0.5) and u is estimated by the share of documents containing the word.
Q: Why can a page with a single incoming link have a high PageRank?
A: A vote is multiplied by the voter's score: one vote from a very important page is worth more than many weak ones.
Q: Why not use raw click rates as relevance labels?
A: They mix in position bias: higher results are seen more. Divide by the probability of being seen.
```
