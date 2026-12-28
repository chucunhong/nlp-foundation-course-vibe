---
title: Advanced RAG: GraphRAG, Self-RAG, CRAG and agentic RAG
---
Basic RAG searches once and answers. It fails on three kinds of question: **multi-hop** ("which university did the spouse of company X's founder attend?"), **global** ("what are the main themes of this collection?") and **unanswerable**.

## A map of RAG families

| Family | Main idea | Representatives |
|---|---|---|
| Naive → Advanced → Modular | add rewriting, reranking, then break into modules | |
| **Self-assessing** | the model decides whether to search and whether evidence is good | **Self-RAG**, **CRAG**, Adaptive-RAG |
| **Graph** | extract entities and relations | **GraphRAG**, LightRAG, HippoRAG |
| **Hierarchical** | a tree of summaries | **RAPTOR** |
| **Iterative** | interleave search with reasoning | IRCoT, FLARE, Self-Ask, Iter-RetGen |
| **Agentic** | an agent picks tools and decides when to stop | ReAct + search |
| **RL-trained** | reward correct answers | **Search-R1**, R1-Searcher, DeepResearcher |
| **Multimodal** | search over page images | ColPali, VisRAG |
| **Architectural** | retrieval inside the model | REALM, RETRO, Atlas, kNN-LM |

## Self-RAG and CRAG

**CRAG**: a light grader sorts results into *correct* (distil the key points), *incorrect* (discard, switch to web search) and *ambiguous* (do both).
**Self-RAG**: the model learns to emit **reflection tokens**: do I need to search? is this passage relevant? is the sentence I just wrote supported?

## Agentic RAG

Search becomes a **tool** the model calls in a loop: think → search → read → what is missing? → search again → answer.

::play agentic::

The toy knowledge base says: company Sao Mai was founded by Trần An; Trần An married Lê Bình; Lê Bình graduated from Bách khoa University.

::code 1::

A single search misses `d2` ("Trần An married Lê Bình"), the link joining both ends, because the question mentions neither name. It may stumble on a passage about "graduated" but cannot tell whether that is the right person. The `x in text` check matters too: remove it and the agent confidently answers about "Hoa Đào", a company that is not in the collection. Try it.

::more Do not give the agent only a search button::

**Do not give the agent only a search button.** If a snippet comes from the right document but misses the table, searching again will not help. The usual tool set looks like a file system:

| Tool | Job |
|---|---|
| `search` | find documents in the whole collection, using the existing index |
| `open` | open one document |
| `navigate` | jump to a page, section or region |
| `read` | read what is there |
| `grep` | find a string inside the open document |

[Mistral](https://mistral.ai/news/agentic-search/) measured this on FinanceBench (financial filings, about 147 pages on average): going from one-shot RAG to a loop with `search` alone raised accuracy by 47–53 points; adding navigation tools cut p90 latency from 255 to 154 seconds. These are the vendor's own numbers. Note too that 154 seconds is still very long: for simple lookups in short documents, one-shot RAG remains the right choice.

::end::

## GraphRAG

1. An LLM extracts (entity, relation, entity) triples from each chunk.
2. Detect communities in the graph (**Leiden** algorithm); an LLM summarizes each one.
3. Local questions: walk outwards from entities. Global questions: combine community summaries.

Indexing is expensive. **LazyGraphRAG and LightRAG** cut the cost. **HippoRAG** runs **Personalized PageRank** from the question's entities: several hops in one search.

::code 2::

## Reading many passages: in the prompt, or fused in the decoder

The usual way is to concatenate $k$ passages into the prompt: attention cost grows with $(kL)^2$ and passages in the middle are easily ignored. **Fusion-in-Decoder** (FiD, 2020) lets a T5 encoder read **each (question, passage) pair separately**, and the decoder then attends to all encoded states at once: the encoder costs $kL^2$, and passages have no order, so there is no position bias. FiD could read 100 passages in 2020. The idea lives on in **reusing per-passage KV caches** (Block-Attention, CacheBlend): compute the KV of each passage in advance and join them at question time, accepting lost interaction between passages or recomputing part of it.

::more Divide and conquer for long text::

Instead of putting a whole book into one prompt, split it among several readers and combine. A [study at ICLR 2026](https://www.together.ai/blog/plan-divide-conquer) separates three sources of error:

| Source of noise | When it is large | How to reduce it |
|---|---|---|
| **Model** | the longer the chunk, the faster it gets confused (faster than linear) | smaller chunks |
| **Task** | one chunk needs information from another | larger chunks, or no splitting |
| **Aggregator** | partial answers lack what is needed to combine them | **rewrite the question for the partial readers** |

An example of the third: find the **second smallest** number in $[5,1,9]$ and $[2,8,7]$. Ask each reader for "the second smallest" and you get 5 and 7, which combine to a wrong answer. Ask for "the **two smallest**" and you get $\{1,5\}$ and $\{2,7\}$, which combine to the right one, 2. A weak model that splits well can beat a strong one reading in a single pass; but if a clue on page 1 only makes sense on page 100, one reader of the whole book still wins.

::end::

## How much is enough?

Each step adds cost, latency and another chance to fail. An agent that errs 5% per step is right only 60% of the time after 10 steps ($0.95^{10}$). Start with hybrid RAG + reranking, measure, and add loops only for the questions that need them.

```quiz
Q: Why does one-shot RAG fail on multi-hop questions?
A: The needed passage mentions an intermediate entity absent from the question, so it does not resemble the question.
Q: What does CRAG do when evidence is graded incorrect?
A: It discards it and switches to another source such as web search.
Q: How does GraphRAG answer global questions?
A: By combining the summaries of each community in the entity graph.
Q: How does Search-R1 differ from ReAct prompting?
A: The model is trained with RL to know when and what to search, rewarded for correct answers.
```
