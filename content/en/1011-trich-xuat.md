---
title: Information extraction, semantic roles and word senses
---
Turn free text into a table: who did what to whom, and when. Businesses need this more than anything else, and today it is usually done with an LLM + JSON.

## The chain of tasks

| Task | Example output |
|---|---|
| **NER** | [Trần An]PER, [Sao Mai]ORG |
| **Entity linking** | "Paris" → the city or Paris Hilton? |
| **Relation extraction** | (Trần An, founded, Sao Mai) |
| **Event extraction** | Acquisition{buyer, seller, price, date} |
| **Time** | "next Monday" in a text dated 29 Dec 2026 → 2027-01-04 |
| **Semantic roles (SRL)** | [An]agent [gave]verb [Bình]recipient [a book]theme |
| **Coreference** | "he" = Trần An |

## Relation extraction: five ways, in historical order

1. **Hand patterns** (Hearst 1992): "X such as A, B and C" → A, B, C are kinds of X. High precision, low recall.
2. **Supervised**: classify every entity pair.
3. **Bootstrapping**: a few seed pairs give patterns, patterns give more pairs. The risk is **semantic drift**.
4. **Distant supervision** (Mintz 2009): any sentence containing a pair from a knowledge base counts as positive; noisy but plentiful.
5. **LLMs**: describe the schema and ask for JSON.

The Vietnamese text says: big cats such as tigers, lions and leopards; fruit such as mango, guava and jackfruit; Hanoi/Paris/Tokyo is the capital of …; Lyon is a city of France.

::code 1::

From two seeds the system finds (Paris, France) by itself. Had it learned the bare pattern " of ", it would also pick up (Lyon, France): that is semantic drift.

::play drift::

## Word senses (WSD)

Is "bank" a river side or an institution? (The code uses Vietnamese "đường": sugar or road.) **WordNet** splits meanings into synsets. Methods: **Lesk** (count overlap between definition and context) → supervised classifiers → nearest neighbour among BERT embeddings of each sense. The baseline to beat: always choose the **most frequent sense**.

::code 2::

## Formal semantics

- **Predicate logic**: "Every student read a book" has two meanings depending on the order of $\forall,\exists$.
- **AMR**: a graph of sentence meaning, ignoring wording.
- **Semantic parsing**: sentence → SQL/commands. Today this is **text-to-SQL** (Spider, BIRD), graded by execution results.
- **NLI**: does A entail B? Reused everywhere for fact checking ([[rag-eval]]).

## Sentiment

Lexicons (VADER, SentiWordNet) → Naive Bayes → BERT → LLMs. **Aspect-based**: "great battery but awful screen" → (battery, +), (screen, −). Hard cases: negation and sarcasm.

## Extraction with LLMs

Give a schema, constrain decoding ([[giai-ma]]), require a **verbatim quote** as evidence, then check in code that the quote really occurs in the text. Allow `null`. For high volume and stable labels, distil to a small model such as GLiNER or BERT.

```quiz
Q: What is semantic drift in bootstrapping?
A: An over-general pattern picks wrong pairs, which create wrong patterns, and the error grows each round.
Q: How does distant supervision create labels, and why are they noisy?
A: Every sentence containing a related pair from a knowledge base counts as an example, but it may mention both without expressing the relation.
Q: What is a cheap way to catch fabricated extractions?
A: Require a verbatim quote as evidence and check in code that it appears in the source.
```
