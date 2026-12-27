---
title: RAG in practice: from a demo to a system people can use
---
A RAG demo takes an afternoon. The distance to a system people trust lies in four places: **ingestion**, **access rights**, **knowing when to stay silent**, and **measuring before changing**.

## System map

```text
Nguồn → trích chữ → làm sạch → cắt đoạn + siêu dữ liệu → nhúng → chỉ mục (vector + BM25)
Source → parse    → clean    → chunk + metadata        → embed → index (vector + BM25)
                                                                      │
Câu hỏi → viết lại → lọc QUYỀN → truy hồi lai → rerank → đủ bằng chứng? → sinh + trích dẫn → kiểm → trả lời
Question → rewrite → ACL filter → hybrid search → rerank → enough evidence? → generate + cite → check → answer
```

## Ingestion: where most things break

- **Open 20 parsed documents and read them.** Broken tables, two columns interleaved, repeated page headers: no model can rescue that.
- Scanned PDFs and complex tables: use a vision model for document reading, or retrieve directly over page images ([[rag-nang-cao]]).
- Minimum metadata: source, section title, effective date, version, **who may see it**.
- **Incremental updates**: hash each chunk, re-embed only what changed, and remember to **delete** chunks that are gone.

::code 1::

Three things to notice: editing one line re-embeds one chunk; the old "12 days" **disappears** instead of sitting beside the new number; someone outside HR gets "could not find", not "you may not see salaries", because the latter already reveals that the document exists.

> **Pitfall, security:** permission filtering belongs in the retrieval layer. Handing everything to the model and saying "don't reveal it" is not access control.

## Knowing when to stay silent

A refusal threshold is a **trade-off**: higher means fewer fabrications but more refusals of answerable questions. Set it with data: include questions with **no answer** in the corpus (about 20–30%) and plot both error rates against the threshold. See [[rag-eval]] and the `threshold` playground.

::play threshold::

## Measure before changing

A gate: every change (chunk size, embedding, prompt, model) reruns the whole question set. Compare **in pairs**, because the noise of a given question cancels out:

::code 2::

Read **the questions that newly broke**, not just the average.

::more Changing the embedding model without downtime::

Vectors from two models **cannot be compared**, even with the same number of dimensions. The safe way: build a new index alongside, measure, then switch; it takes twice the space meanwhile. When there is no room, you migrate gradually, and at some point half the corpus uses the old model and half the new one. How do you merge the two lists?

- **Raw scores**: different scales, so one side always wins.
- **RRF**: breaks, because it assumes the same document can appear in both lists. When only 5% has moved, the top document of that 5% still counts as much as the top of the other 95%.
- **z-scores against a reference set** ([Weaviate, December 2026](https://weaviate.io/blog/migrating-embeddings-in-place)): embed a few thousand documents with **both** models beforehand. For each query, take the mean and standard deviation of the highest scores on that set, and turn every score into "how many standard deviations above a typical good result".

::code 3::

If the new model is only a **light fine-tune** of the old one, try the cheapest option first: switch the query model now and re-embed documents gradually. Whether that works has to be measured.

::end::

## When an answer is wrong: find the broken layer

| Check in order | If not | Fix |
|---|---|---|
| Is the answer in the corpus? | missing document | ingest it |
| Is it in one readable chunk? | parsing/chunking | parser, chunk size |
| Is it in the top 50? | retrieval | BM25 hybrid, query rewriting, embedding |
| Is it in the top 5? | ranking | reranker |
| Did the model use it correctly? | generation | prompt, model, fewer noisy chunks |

This is the RAG triad seen by the person debugging: do not swap the model when the parser is at fault.

## Latency and money

An example budget: rewriting 200 ms, retrieval 50 ms, reranking 100 ms, first token 500 ms. Run BM25 and vector search in parallel; skip rewriting when the question is already clear; show sources before the text streams. A longer context is **not** automatically better: 5 right passages usually beat 50 mixed ones.

## Small corpus? Do not build RAG

Everything fits in a few hundred thousand tokens and rarely changes? Put it **straight into the context** with prompt caching: no retrieval errors at all. Compare cost and quality before building a system.

```quiz
Q: Why filter by permission before ranking?
A: Forbidden passages must never reach the model; telling a model to keep a secret is not access control.
Q: One line of a document changes. What should the index do?
A: Compare hashes: add the new chunk, delete the old one, leave the rest untouched.
Q: Why must the evaluation set contain unanswerable questions?
A: To measure fabrication when it should refuse, and to set the threshold.
Q: The answer sits at retrieval position 30. Which layer needs fixing?
A: Ranking: retrieval found it, and the reranker must move it up.
```
