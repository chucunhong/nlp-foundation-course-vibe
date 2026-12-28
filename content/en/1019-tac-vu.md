---
title: A map of NLP tasks: inputs, outputs, grading
---
Most text problems in a company are one of about thirty familiar tasks. Once you know its **name**, you can find existing data, metrics and baselines instead of reinventing them.

## Five shapes

| Shape | Output | How to grade |
|---|---|---|
| Classification | one or more labels | F1, AUC ([[do-do-phan-loai]]) |
| Sequence labelling, span extraction | a label per span | span-level F1 |
| Pair comparison | similarity, entailment | correlation, F1 |
| Ranking | a list | nDCG, Recall@k ([[do-do-truy-hoi]]) |
| Generation | text | COMET, LLM judges, people ([[do-do-sinh]]) |

One LLM can do all five, but grading **still follows the shape of the output**.

## A lookup list

| Task | Question | Data, metrics | Pitfall |
|---|---|---|---|
| Sentiment, **emotion** | praise or blame? joy or anger? | SST, GoEmotions | sarcasm; several labels at once |
| **Stance** | for or against *this*? | SemEval-2016 T6 | not sentiment: an angry sentence may still be in favour |
| Hate speech, toxicity | does it break the rules? | HateXplain | annotators disagree; dialects are wrongly flagged ([[an-toan]]) |
| **Argument mining** | which part is a claim, which a premise? | student essays | fuzzy boundaries |
| Fact checking | true, false, not enough evidence? | FEVER | outdated evidence |
| Paraphrase, similarity | do two sentences mean the same? | MRPC, PAWS, STS-B | same words, different meaning |
| **NLI** | does A entail B? | SNLI, MNLI | models can guess from B alone |
| Keyphrases | which phrases represent the document? | Inspec, F1@k | many right answers |
| **Simplification** | rewrite it to be easier | **SARI** | losing content |
| **Data-to-text** | table → prose | WebNLG, ToTTo; PARENT | inventing numbers not in the table |
| **Question generation** | passage → question | SQuAD reversed | copied wording, too easy |
| Grammar correction | fix errors, keep meaning | CoNLL-14, BEA-19; $F_{0.5}$ | over-correction |
| Style transfer | formal ↔ informal | GYAFC | changing the content too |
| **Metaphor**, idioms | literal or figurative? | VUA, MAGPIE | word-for-word translation |
| **Propaganda** techniques | which span uses which persuasion trick? | SemEval-2020 T11 | confusing opinion with technique |
| **Essay scoring** | what grade does it deserve? | ASAP; QWK | rewards length; can be gamed |
| Interlinear **glossing** | annotate an under-documented language | SIGMORPHON 2023 | very little data ([[da-ngu]]) |
| **Transliteration** | "Moskva" ↔ "Москва" | accuracy, CER | several valid spellings |
| Text-to-SQL | question → query | Spider, BIRD; execution accuracy | right result by luck |
| Table and document QA | table, page image → answer | WikiTableQuestions, DocVQA | structure lost when extracting text |

## Keyphrases without training: RAKE

Cut sentences at stopwords and punctuation to get candidate phrases. A word's score = (total length of the phrases containing it) ÷ (its count); a phrase's score = the sum over its words. **TextRank** uses PageRank on a graph of nearby words instead; **YAKE** uses statistical features; **KeyBERT** compares phrase embeddings with the whole document.

::code 1::

This version likes long phrases. It is still a good baseline for checking whether an LLM is really better.

## Simplification: SARI also looks at the source

BLEU compares only with the reference, so **copying the source** scores well. **SARI** compares with the source too and grades three things: words correctly **added**, correctly **kept**, and correctly **deleted**.

::code 2::

Look at the last line: the truncated sentence has the **highest** word overlap because every word in it appears in the reference. SARI punishes it on the keep part.

::more Splitting text by topic: TextTiling and the Pk metric::

A long meeting transcript has no headings: where does the topic change? **TextTiling** ([Hearst 1997](https://aclanthology.org/J97-1003/)) relies on something simple: within one topic, words repeat. At every gap between two sentences, compare the few sentences before with the few after. Cut where there is a **deep valley** (much less similar than on both sides).

::code 3::

Replace word counts with embeddings and you get the "by meaning" chunking of [[rag]].

F1 on cut positions is too harsh: being off by one sentence counts as completely wrong. **Pk** slides a window and asks whether its two ends belong to the same segment; lower is better, and near misses cost little. **WindowDiff** ([Pevzner & Hearst 2002](https://aclanthology.org/J02-1002/)) repairs some of Pk's biases by counting the boundaries inside the window.

::end::

::more Four more tasks people forget::

| Task | Question | Pitfall |
|---|---|---|
| **Temporal relations** (TimeML, TempEval) | which event came first? what date is "next Tuesday"? | you need the date of writing |
| **Multi-document summarization** | ten articles on one event → one paragraph | repeated points, sources that contradict each other |
| **Referring expression generation** | say "it", "the cat" or "the black cat" so that the listener finds the right thing? | too little is ambiguous, too much misleads |
| **Dropped pronouns** (zero pronouns) | Vietnamese "Ăn chưa? Rồi." (Eaten yet? Yes.) Who ate? | Vietnamese, Chinese and Japanese omit subjects; translating into English means guessing them |

::end::

## Dialogue state tracking

A booking assistant must remember every slot filled over many turns: `{city: Hue, date: tomorrow, people: 2}`. This is **dialogue state tracking** (DST). Its metric is **joint goal accuracy** (JGA): a turn counts only if **every slot** is right.

**By hand:** 5 slots, each right 95% of the time, independent errors: $0.95^5=77\%$. The per-slot number looks good, while users see one wrong turn in four.

::play jga::

The standard dataset is **MultiWOZ**. Its labels contained so many errors that they were corrected over several versions, a reminder that label quality is the ceiling of any metric. With LLMs the state is simply the **tool-call arguments** ([[agent]]), graded by the final state of the database.

## Before you start building

1. Name the task and the shape of its output. 2. Find the closest public dataset and read 50 examples. 3. Run silly baselines (most common label, copy the source, first 3 sentences). 4. Run an LLM with a simple prompt. 5. Only if both fall short should you think about training ([[it-nhan]], [[fine-tune-thuc-te]]).

> **The "half the input" pitfall:** on SNLI, a model that sees only the hypothesis and never the premise is still right about two thirds of the time, because the writers left traces (contradictions often contain "not"). Always try hiding part of the input.

```quiz
Q: How does stance differ from sentiment?
A: Stance is a position towards a specific target; an angry sentence can still support that target.
Q: Why does SARI suit simplification better than BLEU?
A: It also compares with the source, so it punishes plain copying, and it grades adding, keeping and deleting separately.
Q: 10 slots, each right 95% of the time: what is JGA, roughly?
A: About 0.95^10 = 60% if errors are independent.
Q: What does a "hypothesis-only" baseline in NLI tell you?
A: The dataset carries traces of how it was written, so a high score does not prove the model understands the relation between the sentences.
```
