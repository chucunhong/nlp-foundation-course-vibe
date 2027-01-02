---
title: Search craft: chunking, filtering, score fusion, noticing a miss
---
This lesson collects techniques found less in papers than in the blogs and docs of people who build vector databases, because they only show up in running systems: filters that break the graph, passages that lose their context, two score scales that cannot be added, and misses nobody notices.

## Search with one thing, read another

The unit you **search** need not be the unit the LLM **reads**. Most chunking tricks are ways to separate the two:

| Technique | What is indexed | What the LLM gets |
|---|---|---|
| **Sentence window** | single sentences | the sentence and a few around it |
| **Auto-merging** | child chunks in a tree | the parent, once enough of its children are found |
| **Contextual chunk header** | document title + section title + chunk | the same |
| **Propositions** | self-contained facts rewritten by an LLM | the fact, or the chunk around it |
| **HyPE** | pre-generated **questions** each chunk answers | the original chunk |
| **Relevant segment extraction** | ordinary chunks | a contiguous span, including chunks sandwiched between hits |

**HyPE differs from HyDE** ([[rag]]) in when you pay: HyDE calls an LLM on **every query**, HyPE calls it once at indexing time and then compares questions with questions.

The cheapest thing to try is the contextual header. It needs no change of architecture and fixes a common fault: a chunk that says "the company" or "this" without saying which.

**Do not send five passages that say the same thing.** MMR ([[hoi-dap]]) penalizes passages similar to those already chosen. **Dartboard** (2024) restates the goal: choose a set such that *at least one* passage is close to what the user needs; diversity emerges without a separate term.

## Filters break the graph

"Find contracts like this one, **only from the Hue branch**." HNSW walks from a point to its neighbours ([[ann]]). If only 4% of points pass and each has 21 links, on average $21\times0.04=0.84$ usable links remain: the graph falls into islands and the walk stops on the first one.

| Method | Idea | Price |
|---|---|---|
| Post-filtering | find 10, then drop the wrong ones | may leave 0 results |
| Direct scan | read the list of passing points, compare each | excellent when few remain |
| **ACORN-1** | when a neighbour is rejected, look at **its neighbours** | slower search |
| **Extra links** at indexing time | connect points that share an attribute value | slower indexing |

[Qdrant](https://qdrant.tech/articles/filtered-vector-search-acorn/) measured one million vectors (Recall@10, `ef`=64):

| Kept by the filter | Plain graph | + ACORN | Extra links |
|---|---|---|---|
| 20% | 62.9% | 98.9% | 94.8% |
| 10% | 20.6% | 98.1% | 99.0% |
| 1% | 0.1% | 67.7% | 99.8% |

That is one machine and one dataset, measured by the vendor: read the **trend**, not the decimals. When a few hundred points remain, a direct scan beats every graph; a good query planner picks the method per query.

::code 1::

::play filterhnsw::

> **Pitfall:** do not measure recall only on unfiltered queries. Real systems filter almost every query (customer, permissions, date), and this failure is **silent**: you still get 10 results, just the wrong 10.

::more PathSeer: choosing how to filter at every node::

**PathSeer** (SIGMOD 2026, [explained by Weaviate](https://weaviate.io/blog/pathseer-filtered-vector-search)) treats this as a choice **at every node** rather than for the whole query: *distance first* (never breaks the graph but wastes work) or *filter first* (cheap but easily disconnected)? The version in Weaviate: while the candidate list is not yet full, also look at second-hop neighbours; once full, from a node that does **not** match the filter, skip neighbours that do not match either. Non-matching nodes next to matching ones are kept as **bridges**.

::end::

::more Trimming sparse queries::

With SPLADE, most of the weight sits in a few dimensions. Keeping only the $N$ heaviest dimensions of the **query** means reading fewer posting lists. The idea comes from SEISMIC; Qdrant exposes it as [`max_sparse_dims`](https://qdrant.tech/articles/sparse-query-cutting/). It trims the query, not the documents, so you can change your mind at any time without reindexing.

::end::

## Many vectors per document, searched as one: MUVERA

ColBERT ([[dense-retrieval]]) keeps one vector per token and scores with MaxSim. It works well, but HNSW cannot serve that score. **MUVERA** (2024) turns the whole bag of vectors into **one** long vector:

1. Split the space with a few random planes (SimHash): each token falls into a cell.
2. Query: **sum** the tokens in a cell. Document: take their **mean**; an empty cell borrows the closest token.
3. Concatenate the cells and repeat with other sets of planes. The dot product of two such vectors approximates MaxSim.

Search with that vector, then rescore the top group with true MaxSim.

::code 2::

## Fusing scores: three ways

| Method | Formula | What is lost |
|---|---|---|
| **RRF** | $\sum 1/(60+\text{rank})$ | all information about score **gaps** |
| **Relative score** (min–max) | stretch each list to 0–1, then add with weights | one outlier flattens the rest |
| **DBSF** | stretch by mean ± 3 standard deviations | needs a long enough list |

RRF is safe when you have no labels. With a few hundred labelled queries, try relative score with tuned weights.

::code 3::

`a` is far ahead in BM25. RRF cannot see that and picks `b`; the other two pick `a`.

## Knowing you just missed, without asking an LLM

**Query performance prediction** reads the results themselves to guess whether they are usable:

- **Spread** of scores: on a hit the top few pull away; when lost, the group bunches together.
- **Agreement**: do BM25 and dense search share results? Do two embedding models?
- **Coverage**: do the names in the question appear in the passages?

In [Qdrant's experiment](https://qdrant.tech/articles/predicting-weak-retrieval/) on three collections, the best signal for each reached an AUC of only about 0.73–0.76, and **no signal was best on all three**. For multi-hop questions the first search looks confident while a link is missing, so cheap signals can hardly see it. How to use this: measure on your own labels, then let the signal **decide when** query rewriting, reranking or an agent is worth paying for.

**Relevance feedback** is the next step, and a very old one: Rocchio (1970s) pulls the query vector toward good documents and away from bad ones, $q'=\alpha q+\beta\,\overline{d^+}-\gamma\,\overline{d^-}$. The modern version lets a reranker or an LLM judge the first few results in place of a person.

::math::
**Meaning.** $q$ is the query vector, $\overline{d^+}$ the average of documents judged **relevant**, and $\overline{d^-}$ the average of irrelevant ones. $\alpha,\beta,\gamma$ are three weights.

**Why.** Users often use other words than the documents. Pulling the query towards good documents borrows their wording. $\gamma$ is usually small because "irrelevant" comes in endless forms and does not say where to go.

**Example.** $\alpha=1,\beta=0.75,\gamma=0.15$. The two dimensions are "car" and "automobile". $q=(1,0)$, relevant document $(0.5,1)$, irrelevant one $(1,0)$: $q'=(1+0.375-0.15,\ 0.75)=(1.225,0.75)$. The query now finds "automobile" too.
::endmath::

## The BM42 story: read the correction too

In 2024 Qdrant announced **BM42**, which replaces term frequency in BM25 with attention, along with a benchmark saying it was better. The evaluation script had a bug. [The article today](https://qdrant.tech/articles/bm42/) opens with a correction: BM42 does **not** beat BM25 and should be treated as an experiment. The team went on to **miniCOIL**: keep the BM25 formula, add a very small vector per word to separate meanings (the flying animal "bat" and the baseball "bat").

Two lessons. Engineering blogs give you what papers do not, but **nobody reviews them before publication**. And when an old baseline like BM25 loses easily, suspect the evaluation first.

```quiz
Q: How do HyPE and HyDE differ?
A: HyDE generates a hypothetical answer at query time, one LLM call per query. HyPE generates questions for each chunk in advance, at indexing time.
Q: Why does filtering make HNSW lose results?
A: Most neighbours are rejected, so the graph falls into islands and the search is stuck on one of them.
Q: How does ACORN-1 repair this?
A: When a neighbour is rejected it looks at that neighbour's neighbours, stepping over the gap. The price is a slower search.
Q: What is MUVERA for?
A: It turns many token vectors into one long vector whose dot product approximates MaxSim, so an ordinary index can search fast before rescoring.
Q: What information does RRF throw away?
A: Score gaps: a result that is far ahead counts the same as one that wins narrowly.
Q: When does the spread signal fail to reveal a miss?
A: On multi-hop questions: the first search looks confident but lacks a link the question never mentions.
```
