---
title: A history of NLP: overpromises, and the ideas that survived
---
[[ban-do]] gives the frame. This lesson tells why the field changed direction, so that you recognize the old plot when you read a 2026 press release.

## Timeline

| Year | Event | What it left behind |
|---|---|---|
| 1948–1951 | Shannon: language as a random source; people guess the next letter | entropy, language models |
| 1950 | Turing: the imitation game | evaluation by behaviour |
| 1954 | Georgetown–IBM translation demo; Harris: meaning lies in distribution | inflated expectations; the root of embeddings |
| 1957 | Chomsky, *Syntactic Structures* | formal grammars |
| 1958, 1969 | Perceptron; Minsky and Papert show the limits of one-layer networks | the XOR problem |
| 1966 | ELIZA; the ALPAC report | the ELIZA effect; US machine-translation funding cut |
| 1970–1972 | SHRDLU, LUNAR | good understanding inside a **small world** |
| 1972–1975 | IDF, the vector space model | modern search |
| 1980–1993 | the IBM group: HMMs for speech, statistical translation; Penn Treebank | shared data and evaluation |
| 1986 | backpropagation becomes popular | every later neural network |
| 1997–2003 | LSTM, CRF, Bengio's neural language model | foundations of the neural era |
| 2013–2017 | word2vec, seq2seq, attention, Transformer | learned representations |
| 2018–2020 | GPT, BERT, GPT-3 | pretraining, in-context learning |
| 2022 | ChatGPT | LLMs reach the public |
| 2024–2026 | o1, R1, agents | RL with verifiable rewards, tools |

## The lesson of 1954: small demos do not extrapolate

The Georgetown–IBM system translated more than 60 Russian sentences with **250 words and 6 rules** ([Hutchins 2004](https://aclanthology.org/www.mt-archive.info/00/AMTA-2004-Hutchins.pdf)). Its authors said machine translation might be solved in three to five years. Twelve years later ALPAC concluded that machine translation was slower, less accurate and more expensive than people.

Why did it not extrapolate? Vocabulary follows Zipf's law: the word of rank $r$ has probability proportional to $1/r$.

::code 1::

A 250-word dictionary already covers more than half of the words on a page, so the demo looks convincing. Yet almost no 10-word sentence is fully covered. This is the pattern behind every "we are at 90%, only 10% to go": the long tail is the hard part. (The calculation assumes independent words; real sentences need rules as well.)

## ELIZA: looking as if it understands

ELIZA has no model of meaning: it matches patterns and swaps pronouns.

::code 2::

::play eliza::

"I am a glass of water" still gets a fluent answer. The **ELIZA effect**: people fill the gaps with meaning. Today's LLMs are far more capable, but this bias sits in the **reader**, so it is fully present whenever you grade by feel.

## Two winters, one mould

| | First | Second |
|---|---|---|
| Promise | fully automatic translation | expert systems replacing experts |
| Broke on | ambiguity, the long tail | hand-written rules: expensive, brittle, hard to maintain |
| Consequence | ALPAC 1966, Lighthill 1973 | the late 1980s |
| Survived | parsing algorithms, IR | knowledge representation, constraint solvers |

The shared mould: win in a small world → extrapolate → meet the long tail → funding cut → the core idea returns once data and machines suffice.

## Ideas that had to wait

| Idea | Appeared | Took off | Waited for |
|---|---|---|---|
| Predict the next symbol | 1951 | 2018–2020 | web data, GPUs |
| Meaning from distribution | 1954 | 2013 | a fast way to learn it |
| Neural networks | 1958 | 2012 | backprop, GPUs, data |
| MoE | 1991 | 2021–2024 | models large enough |
| Distillation, RL for sequences | 1992–2015 | 2023–2025 | base models good enough |

**The bitter lesson** (Sutton 2019): general methods that exploit computation usually beat hand-built knowledge. Read it correctly: human knowledge is not useless, it moves elsewhere: choosing data, designing rewards, writing evaluations.

> **Pitfall:** retold history is too tidy. Minsky and Papert did not "kill" neural networks alone, and statistics did not replace rules overnight. Treat the dates as places to hang memories, not as single causes.

## A checklist for new claims

1. How many samples was it tested on, and who chose them?
2. A small world or an open one? Where is the long tail?
3. Are the judges filling in meaning themselves?
4. What does the simplest baseline score?

```quiz
Q: Why was the 250-word Georgetown–IBM demo convincing yet impossible to scale?
A: By Zipf's law a few hundred common words cover more than half of all words, but the probability that a whole sentence is in the dictionary is near 0; ambiguity comes on top.
Q: What is the ELIZA effect and why does it still matter?
A: Readers attribute understanding to fluent answers. Grading by feel is therefore unreliable; check against answers and compare blind.
Q: What did ALPAC conclude in 1966?
A: Machine translation was slower, less accurate and more expensive than people, after which most US funding for it was cut.
Q: What does the "bitter lesson" say?
A: In the long run, general methods that exploit computation usually beat hand-built knowledge.
```
