---
title: Question answering, summarization and dialogue: from rules to assistants
---
Three of the oldest NLP applications. Modern systems still reuse the way they split the problem.

## Question answering

| Type | Method |
|---|---|
| **Over knowledge bases** | question → SQL/SPARQL |
| **Extractive** (SQuAD) | predict start and end of the answer |
| **Open domain** (DrQA 2017 → DPR → RAG) | retrieve, then read |
| **Closed-book** | answer from the weights |
| **Conversational, multi-hop** | CoQA, HotpotQA, MuSiQue |

An **extractive reader** gives each token two scores and picks the pair $\arg\max_{i\le j}\ s_i+e_j$. For unanswerable questions, compare with the `[CLS]` score. Before BERT the reference model was **BiDAF** (2016): attention in both directions, question to passage and passage to question.

::code 1::

::play mmr::

## Summarization

- **Extractive**: select important sentences. **LexRank/TextRank**: a sentence similar to many others is important, i.e. PageRank on a sentence graph. **MMR** balances relevance and novelty: $\lambda\,\text{sim}(s,q)-(1-\lambda)\max_{s'\in S}\text{sim}(s,s')$. MMR is still used to pick RAG passages.
- **Abstractive**: seq2seq → pointer-generator → BART, PEGASUS → LLMs.
- **Long documents**: map-reduce, rolling refinement, summary trees.
- **A stubborn baseline** for news: the first three sentences (**Lead-3**).

::math::
**Meaning.** $s$ is the sentence considered, $q$ the topic and $S$ the sentences already chosen. Score = relevance **minus** overlap with the most similar chosen sentence. $\lambda$ divides the weight between the two.

**Why.** Taking only the most relevant ones yields three sentences saying the same thing. $\max$ is used rather than an average because overlapping with **one** chosen sentence is enough to be redundant.

**Example.** $\lambda=0.7$. Sentence A has relevance 0.9 but similarity 0.95 to a chosen one: $0.63-0.285=0.345$. Sentence B has relevance 0.7 and similarity 0.2: $0.49-0.06=0.43$. Choose B.
::endmath::

::code 2::

## Dialogue

**Task-oriented** (booking, call centres): the frame architecture from GUS (1977) to Rasa.

```text
listen ► NLU (intent + slots) ► state tracking ► policy ► generation ► speak
"fly to Hue tomorrow morning" → book{to: Hue, date: tomorrow, time: morning}; missing: origin → ask
```

LLMs merge these blocks through **tool calling**: slots are the tool's arguments ([[agent]]). State, policies and permissions should still live in code.

**Chit-chat**: ELIZA (1966, rules) → retrieving canned replies → seq2seq (bland: "I don't know") → Meena, BlenderBot, LaMDA → ChatGPT. The lesson of ELIZA: people readily attribute understanding to machines.

**Concepts to know**: turns, speech acts (ask, request, confirm), grounding, clarifying when ambiguous. Evaluation: task completion, number of turns, satisfaction; for agents, τ-bench.

## Fact checking and error correction

**Fact checking** (FEVER): split into claims → find evidence → NLI. This is exactly how RAG faithfulness is graded. **Grammatical error correction**: graded by $F_{0.5}$, since a wrong correction is worse than a miss.

```quiz
Q: How does an extractive reader choose its answer?
A: It scores each token as start and as end, then picks the pair with start ≤ end and the largest total.
Q: What does MMR solve?
A: It avoids picking several sentences or passages with the same content by subtracting similarity to those already chosen.
Q: What do slots in classic dialogue correspond to in an LLM agent?
A: The tool's arguments.
```
