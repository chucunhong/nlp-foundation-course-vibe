---
title: Evaluating RAG: the RAG Triad, RAGAS, RAGChecker, nuggets
---
RAG has two halves that fail separately: **finding** and **writing**. A single score does not say which to fix. Every RAG evaluation framework is a way of comparing **four things**: question $Q$, context $C$, answer $A$, gold answer $G$.

## The RAG Triad

```text
              Q  question
            ↗   ↖
 1 context      3 answer
   relevance      relevance
        ↙         ↖
  C context ◄───── A answer
        2 groundedness
```

1. **Context relevance** (Q–C): is the retrieved context relevant?
2. **Groundedness / faithfulness** (C–A): is each claim in the answer supported by the context?
3. **Answer relevance** (Q–A): does it answer what was asked?

It needs no gold answer, so it runs on real user questions.

> **Biggest pitfall:** an answer can pass all three and **still be wrong**. If the retrieved document is outdated or false, a faithful answer is wrong too. The Triad measures consistency, not truth. Nor does it reveal which documents were **missed**. For that you need $G$.

::play triad::

## Reading the symptoms

| Context | Grounded | On topic | Diagnosis | Fix |
|---|---|---|---|---|
| ✗ | ✓ | ✗ | bad retrieval | chunking, hybrid search, reranking |
| ✓ | ✗ | ✓ | made things up | prompt, model, mandatory citations |
| ✓ | ✓ | ✗ | off topic | prompt, question rewriting |
| ✗ | ✗ | ✓ | answered from memory | allow "I don't know" |
| ✓ | ✓ | ✓ but disagrees with $G$ | wrong, old or missing source | data, recall |

## RAGAS

- **Faithfulness** = claims of $A$ inferable from $C$ / all claims of $A$.
- **Answer relevancy**: an LLM guesses questions back from $A$; average their cosine with $Q$.
- **Context precision**: mean precision@k at positions holding useful passages (like AP).
- **Context recall**: claims of $G$ found in $C$ / all claims of $G$. Needs $G$.

**By hand:** $A$ has 4 claims, 3 in the context → faithfulness 0.75. $G$ has 5 claims, the context holds 4 → context recall 0.8. Useful passages at ranks 1 and 3 → precision $\frac12(1+\frac23)=0.833$.

## RAGChecker: claim by claim

Compare each claim of $A$ and $G$ with each other and with every passage:

| Group | Metrics |
|---|---|
| Overall | claim precision, recall, F1 |
| Retriever | claim recall, context precision |
| Generator | **faithfulness**, **context utilization** (in the context and used), **hallucination** (wrong, not in the context), **noise sensitivity** (wrong because copied from the context), **self-knowledge** (right although absent from the context) |

::code 1::

"faithful, outdated": faithfulness = 1 but precision is only 0.5. That is exactly the pitfall above.

## Nuggets (TREC RAG)

People or an LLM list the **nuggets** (facts an answer should contain), marked *vital* or *okay*; each is graded as fully / partly / not supported. AutoNuggetizer automates this; correlation is high at system level and weaker per question.

**Citations** (ALCE): citation recall (do the attached sources support the sentence?), citation precision (which sources are superfluous?).

## Abstaining and penalizing errors

The test set must include **unanswerable** questions. The CRAG benchmark scores: right 1, acceptable 0.5, no answer 0, **wrong −1**. Plain accuracy rewards guessing; this does not.

::code 2::

## More metrics in RAGAS

- **Factual correctness**: split the answer and the reference into claims, then compute precision, recall and F1. **Answer correctness**: a weighted average of that F1 and semantic similarity.
- **Context entities recall**: **entities** of the reference found in the retrieved passages / all entities of the reference. Suits questions about names, dates and places.
- **Summarization score**: generate questions from the source text, see how many the summary can answer, then mix with a conciseness score (half and half by default).
- **Aspect critic, rubrics**: a yes/no verdict on a criterion you write yourself, or a scale with a description for each score.

## Other frameworks

**ARES**: trains small judges on synthetic data and uses a few human labels + **PPI** for confidence intervals ([[llm-judge]]). **RGB**: noise robustness, refusal, integration, counterfactual robustness. **RAGTruth**: a labelled hallucination corpus. **FRAMES**, MultiHop-RAG: multi-hop. **BRIGHT**, MIRAGE. Tools: TruLens, RAGAS, DeepEval, Phoenix.

**Agentic RAG**: also count searches, cost and whether it stopped at the right time; run it **several times**, since results vary.

## A practical procedure

1. Collect 50–100 **real** questions, including hard, unanswerable and multi-hop ones.
2. Label the right passages and answers. Measure retrieval **first** (Recall@k).
3. Measure generation with the **gold context** (oracle) to learn the writer's ceiling.
4. Measure the full pipeline. The gap between steps 3 and 4 is due to retrieval.
5. Run the Triad on live traffic, read the low scorers by hand, and add them to the test set.

```quiz
Q: What are the three edges of the RAG Triad?
A: Context relevance (question–context), groundedness (context–answer), answer relevance (question–answer).
Q: Why can an answer pass all three and still be wrong?
A: The retrieved source may be false or outdated. The Triad measures consistency, not agreement with the truth.
Q: What does low faithfulness with a correct answer mean?
A: The model answered from its own knowledge, not the context. Right this time, but unverifiable.
Q: How do you separate retrieval errors from writing errors?
A: Give the model the gold context. Remaining errors are writing errors; the gap to the full pipeline is retrieval.
Q: Why score wrong answers −1?
A: So that guessing is not more rewarding than admitting ignorance.
```
