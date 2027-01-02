---
title: Neural retrieval: dense, ColBERT, SPLADE, reranking
---
BM25 needs shared words. Search "car" when the document says "automobile" and you miss. Neural models compare **meaning**. There are four architectures, differing in **when** the query and the document meet.

| Architecture | Interaction | Speed | Quality |
|---|---|---|---|
| **Bi-encoder** (dense) | only at the end: one dot product | very fast, precomputable | good |
| **Late interaction** (ColBERT) | token by token, after encoding | fast, large index | very good |
| **Learned sparse** (SPLADE) | through vocabulary words | fast, inverted index | good |
| **Cross-encoder** (rerank) | from the first layer | slow: rerun per pair | best |

Real systems chain them: quickly find 100 candidates, then rerank down to 5–10.

::play retrieval::

## Bi-encoders: contrastive training

Encode query and document separately, pool tokens into one vector (**mean pooling**, `[CLS]`, or the last token for GPT-style models), normalize. The **InfoNCE** loss treats other people's documents in the batch as free negatives.

$$\mathcal L=-\log\frac{e^{q\cdot d^+/\tau}}{\sum_{d\in\text{batch}}e^{q\cdot d/\tau}}$$

::math::
**Meaning.** This is a softmax over the batch: what share does the right document $d^+$ win against all the others? The loss is $-\log$ of that share. $\tau$ is a temperature.

**Why.** If we only pulled right pairs together, the model would collapse every vector to one point. The denominator makes it push wrong documents away as well. A small $\tau$ puts most attention on the closest rival.

**Example.** Similarities: right document 0.8, two wrong ones 0.6 and 0.2. $\tau=0.1$: the right one takes 88%, loss 0.13. $\tau=1$: only 42%, loss 0.86 even though the order is right: the signal is too blurred.
::endmath::

A small $\tau$ (0.01–0.05) makes the model focus on the hardest negatives.

**Hard negatives** (similar but wrong, mined with BM25 or the model itself) are the key to quality: DPR, ANCE, RocketQA. Beware of **false negatives**: documents that are actually right but unlabelled.

::code 1::

::more The 2026 training recipe, through one open example::

[SPECTER3](https://allenai.org/blog/specter3) (Ai2), for scientific papers and patents: InfoNCE with in-batch negatives → extra candidates from BM25 → **filter false negatives** with a cross-encoder (drop documents that may in fact be relevant) → distil scores from a stronger reranker → Matryoshka and binary quantization to shrink the index. A useful lesson: distillation helped *unseen* tasks but hurt some *trained* ones, so they switched it off for those only.

::end::

## The line of sentence embeddings

Averaged word2vec → InferSent, USE → **Sentence-BERT** (2019) → **SimCSE** (the same sentence under two dropout masks is a positive pair) → **E5, BGE, GTE** (hundreds of millions of pairs) → **BGE-M3** (dense + sparse + multi-vector) → LLM-based embeddings: E5-Mistral, NV-Embed, **Qwen3-Embedding**, Gemini Embedding, EmbeddingGemma.

**Matryoshka (MRL)**: trained so the first $m$ dimensions work on their own. Store 256 instead of 1024 dimensions at little loss. **Instruction embeddings**: prepend a task description to the query. Read the model card: forgetting E5's `query:`/`passage:` prefixes visibly hurts quality.

## Late interaction: ColBERT

Keep a vector for **every token**. The score sums, for each query token, its best similarity to any document token:

$$\text{MaxSim}(q,d)=\sum_{i\in q}\max_{j\in d}\ q_i\cdot d_j$$

::math::
**Meaning.** For **each** query word $i$, find the most similar word in the document ($\max_j$), then add these scores up ($\sum_i$).

**Why.** $\max$: an idea in the question needs to be mentioned in only one place, and the rest of the document does not dilute it. $\sum$: every idea must be answered; miss one and you lose its points.

**Example.** The query is "probation salary". Document X matches "salary" 0.9 and "probation" 0.8: 1.7. Document Y matches "salary" 0.95 but "probation" only 0.1: 1.05. X wins because it answers both parts.
::endmath::

**By hand:** 2 query tokens; similarities to 3 document tokens are $(0.9,0.1,0.2)$ and $(0.3,0.8,0.1)$. Score $=0.9+0.8=1.7$. A long document on many topics can still match in parts, which a single vector blurs away.

The index is dozens of times larger; ColBERTv2/PLAID compress with centroids + residuals, and token pooling merges tokens. **ColPali/ColQwen** apply this to **page images**: no OCR needed.

::more Token pooling: fewer vectors for ColBERT::

**Token pooling** merges similar document tokens by Ward clustering and averages them; a factor of 4 keeps about a quarter of the vectors. [Pooling-aware training](https://huggingface.co/blog/token-pooling) (November 2026) borrows the Matryoshka idea: compute the loss on the pooled version as well. At factor 4, the share of nDCG@10 retained rose from 94.6% to 97.8% in the author's test.

::end::

## SPLADE: the vocabulary as the space

Use BERT's MLM head to give each document weights over the whole vocabulary, including words that **do not appear**: a document about "automobile" gets weight on "car".

$$w_t=\max_{i}\log\big(1+\text{ReLU}(z_{i,t})\big)$$

::math::
**Meaning.** $z_{i,t}$: on reading token $i$, how strongly does the model think of word $t$? $w_t$ is the final weight of word $t$ for the whole document.

**Why.** ReLU sends negative numbers to 0, so most words weigh 0 and the index stays light. The $\log$ keeps one word from drowning the rest, the same idea as saturation in BM25. $\max$ keeps the strongest hint. The 1 inside makes $\log1=0$.

**Example.** $z=7$ gives $\ln8=2.08$. $z=1$ gives $\ln2=0.69$. $z=-3$ gives 0. A raw score 7 times larger weighs only 3 times more.
::endmath::

A penalty keeps vectors sparse, then an inverted index works as for BM25. Relatives: doc2query, DeepCT, DeepImpact, uniCOIL. No labels for your own domain? Give an LLM a few examples so that it **writes questions** for each passage, filter them, and train the retriever on the result ([Promptagator](https://arxiv.org/abs/2209.11755), with at most 8 examples).

::code 2::

## Reranking

- **Pointwise**: monoBERT, bge-reranker, Cohere Rerank: score each pair.
- **Pairwise**: duoT5, PRP: compare two documents.
- **Listwise**: RankGPT, RankZephyr: an LLM orders a whole list with a sliding window.
- **Reason before scoring**: Rank1, ReasonRank; helpful on hard queries such as BRIGHT.
- **Classic LTR**: RankNet, LambdaMART: learn to rank from features.

## Evaluation

BEIR, **MTEB/MMTEB**, MS MARCO, MIRACL (multilingual), BRIGHT (reasoning-heavy); for Vietnamese, Zalo Legal and VN-MTEB. Metrics: [[do-do-truy-hoi]]. A high MTEB score may come from training near the test: try it on your own data.

```quiz
Q: Why are cross-encoders more accurate than bi-encoders but not used to search a whole collection?
A: They let query and document interact from the first layer, but the model must rerun for each pair, so nothing can be precomputed.
Q: What are in-batch negatives?
A: The correct documents of other queries in the batch, used as wrong answers at no extra encoding cost.
Q: How is MaxSim computed?
A: For each query token take the maximum similarity to any document token, then sum.
Q: Name two ways SPLADE differs from BM25.
A: A network learns the term weights, and it expands to related words that never appear in the text.
```
