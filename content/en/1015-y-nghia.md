---
title: From morphology to pragmatics: finite-state machines, meaning, knowledge graphs
---
"Do you have a pen?" To understand this you must know that "pen" is a writing tool and not an enclosure, know who has what, and know that the speaker probably wants to **borrow** one. Each step is a layer of linguistics.

## The layers of language

| Layer | Question | NLP task | Classical tool |
|---|---|---|---|
| Phonology | which sounds change meaning? | speech recognition, synthesis | HMM |
| Morphology | which pieces build a word? | stemming, segmentation | finite-state machines |
| Syntax | how do words connect? | parsing | CKY ([[cu-phap]]) |
| Semantics | what does the sentence say? | WSD, SRL, AMR | dictionaries, logic |
| Discourse | how do sentences connect? | coreference, RST relations | rules, pair ranking |
| Pragmatics | what does the speaker **want**? | intent, implicature, sarcasm | game theory |

The field used to build one module per layer, and errors in lower layers piled up in higher ones. LLMs learn all layers at once, but this table is still the best way to **name an error**: did the model fail on word sense, on roles, or on implicature?

## Finite-state machines

A **finite automaton** (FSA) is a graph of states in which each arc reads one symbol; regular expressions are another way to write it. A **finite-state transducer** (FST) also has an output on each arc, so it turns one string into another. The nice part: swap input and output and the same machine runs **backwards**, so it both generates and analyses words.

::code 1::

The machine proposes several analyses; a lexicon picks one. FSTs were the backbone of morphological analysis (Koskenniemi 1983), spell checking and speech recognition (**WFST**: sounds, dictionary and language model composed into one graph). They are alive again in **constrained decoding** ([[giai-ma]]): a regex is compiled into an automaton that tells which tokens are still valid.

The **Chomsky hierarchy** ranks power: regular (automata) ⊂ context-free (a stack) ⊂ context-sensitive ⊂ recursively enumerable (Turing machines). An automaton cannot track brackets nested to arbitrary depth; a stack can ([[bieu-dat]]).

## Word meaning, and who did what to whom

- **WordNet**: sets of synonyms linked by *is a kind of* (hypernym), *is a part of* (meronym) and antonym relations.
- **Word sense disambiguation** (WSD): choose the right sense in context. A baseline that is hard to beat: always take the most frequent sense. **Lesk**: choose the sense whose definition shares the most words with the sentence.
- **Discovering senses** (WSI): without a dictionary, cluster the contexts of a word and treat each cluster as a sense ([Schütze 1998](https://aclanthology.org/J98-1004/)). **Lexical substitution** asks which word could replace this one here, so it needs no list of senses.
- **Semantic role labelling** (SRL): "An gave Binh a book" and "Binh was given a book by An" have the same roles: giver, recipient, thing. Data: PropBank, FrameNet.
- **AMR**: the whole sentence becomes a graph of concepts; two sentences with the same meaning get the same graph. Measured by **Smatch** (F1 over triples).
- **Logical forms**: `∃x. book(x) ∧ gave(An, Binh, x)`; today semantic parsing usually means text-to-SQL.

::code 2::

The Vietnamese word *đường* means both "sugar" and "road". The third sentence ("this road is so bad") shares no word with either definition, so Lesk is stuck. That is why contextual embeddings ([[ho-model]]) replaced it.

## Knowledge graphs

An **ontology** fixes the types of entities and relations; a **knowledge graph** (Freebase, Wikidata, DBpedia) is a set of triples (head, relation, tail). Graphs are always incomplete, so we **predict missing edges**. **TransE** (2013) treats a relation as a translation: $\mathbf h+\mathbf r\approx\mathbf t$, trained by pulling true triples closer than corrupted ones by a margin $\gamma$.

::code 3::

The model never saw "Lima is the capital of Peru", but it saw "Lima is located in Peru" and saw the two relations go together in six other countries. TransE has trouble with **symmetric** relations ($h+r=t$ and $t+r=h$ force $r=0$) and **one-to-many** ones. Later models fix this: DistMult, ComplEx, **RotatE** (a relation is a rotation). Measured by MRR and Hits@k. For their use in RAG see [[rag-nang-cao]].

**Graph neural networks** (GNNs) go beyond single triples: each node gathers information from its neighbours, $h_v\leftarrow\phi\big(h_v,\sum_{u\in N(v)}\psi(h_u)\big)$, and after $L$ rounds it sees $L$ steps away. A Transformer can be viewed as a GNN on the **complete** graph, with attention weights as learned edges.

## Pragmatics: what is left unsaid

- **Speech acts** (Austin, Searle): "It's cold in here" can be a request to close the window.
- **Grice's maxims**: say enough, be truthful, be relevant, be clear. Implicatures arise when listeners assume that speakers follow them. "Some students passed" suggests *not all*.
- **Presupposition**: "An quit smoking" quietly says that An used to smoke.

**Rational Speech Acts** (Frank & Goodman 2012) turn Grice into Bayes. A naive listener $L_0$ takes words literally; a speaker $S_1$ picks words that help $L_0$ guess right; the real listener $L_1$ reasons backwards from $S_1$.

**By hand.** There are three objects: a blue square, a blue circle and a red square. You hear the single word "blue". Literally it is 50/50 between the two blue objects. But a speaker who meant the *blue circle* had a much clearer word, "circle": $S_1(\text{blue}\mid\text{blue circle})=\frac{0.5}{0.5+1}=\frac13$. For the *blue square*, "blue" and "square" are equally vague: $\frac12$. So $L_1(\text{blue square}\mid\text{blue})=\frac{1/2}{1/2+1/3}=0.6$.

::code 4::

In the code, *xanh* = blue, *đỏ* = red, *vuông* = square, *tròn* = circle.

::play rsa::

LLMs handle ordinary implicature fairly well thanks to training on human preferences, but they still tend to take indirect requests literally, miss false presuppositions in questions, and struggle with sarcasm.

## Discourse

**Coreference**: group all phrases that refer to the same entity ("Lan … she … the doctor"). The end-to-end neural version (Lee 2017) scores all pairs of spans. **Winograd schema**: "The trophy doesn't fit in the suitcase because *it* is too big": what the pronoun means depends on everyday knowledge. **RST** links sentences by relations (cause, contrast, elaboration). In RAG, coreference is why follow-up questions must be rewritten and chunks need added context ([[rag]]).

**Local coherence.** *Centering theory* (Grosz, Joshi, Weinstein 1995): every sentence has a central entity, and a paragraph is easy to read when the centre rarely changes. The **entity grid** (Barzilay & Lapata) builds an entity × sentence table with roles (subject, object, absent) and counts the transitions to score coherence. It can be used to detect paragraphs that were stitched together badly.

**Conversation** has its own structure: turns, **adjacency pairs** (question–answer, greeting–greeting), repair ("I mean…"), and building **common ground** (confirming understanding). A voice assistant that interrupts at the wrong moment fails at this layer ([[tieng-noi]]).

```quiz
Q: How does an FST differ from an FSA, and why can it run backwards?
A: Each FST arc has both an input and an output symbol. Swapping them gives the inverse machine: word generation becomes word analysis.
Q: Which relations does TransE represent poorly?
A: Symmetric ones (they force $r=0$) and one-to-many ones (many tails are pushed onto the same point).
Q: Why is "some students passed" understood as "not all"?
A: Listeners assume the speaker gives enough information; if all had passed, they would have said "all".
Q: In RSA, what does a larger $\alpha$ mean?
A: The speaker picks the most informative word more decisively, so the listener draws a stronger implicature.
```
