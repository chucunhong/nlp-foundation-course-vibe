---
title: Syntax: grammars, CKY, dependency parsing
---
"I saw the man with binoculars": who holds the binoculars? A sentence is a tree, not just a string. LLMs do not need explicit trees, but the idea still matters for generating valid JSON, for linguistic analysis, and for studying what models have learned.

## Two ways to draw the tree

- **Constituency**: nested phrases. `[S [NP I] [VP eat [NP rice]]]`.
- **Dependency**: every word points to its head. `eat → I (subject)`, `eat → rice (object)`. Suits free word order; the shared standard is Universal Dependencies.

## CKY: Viterbi on trees

With a context-free grammar in Chomsky normal form (each rule has exactly 2 children or 1 word), fill a table by span length. Span $[i,j)$ is an $A$ if there is a rule $A\to BC$ and a split $k$ with $[i,k)$ a $B$ and $[k,j)$ a $C$. The cost is $O(n^3|G|)$. Attach probabilities to rules (**PCFG**) and take the max to get the best tree.

::code 1::

::play cky::

The Vietnamese sentence is "I see him with binoculars". Because rule `VP → VP PP` (0.4) outweighs `NP → NP PP` (0.3), the model reads it as "see using binoculars". Swap the two numbers, rerun, and the tree flips.

## Dependency parsing

- **Transition-based** (arc-standard, arc-eager): a stack and a buffer; at each step choose SHIFT, LEFT-ARC or RIGHT-ARC. $O(n)$, greedy. Neural version: Chen & Manning 2014.
- **Graph-based**: score every word pair, then find the maximum spanning tree (Chu–Liu/Edmonds or Eisner). Neural version: **biaffine** (Dozat & Manning 2017).

::code 2::

**Evaluation:** UAS (correct head), LAS (correct head and relation label); constituency trees use phrase-level F1 (PARSEVAL).

## Other layers of analysis

Coreference resolution, semantic role labelling (SRL), word sense disambiguation (WSD), AMR (meaning graphs), discourse structure (RST). These used to be separate modules in a pipeline; today one model usually learns them together.

## Other grammars

- **CCG** (combinatory categorial grammar): every word carries a "function type". The verb *eat* has type `(S\NP)/NP`: it takes an NP on the right, then an NP on the left, and becomes a sentence. There are very few combination rules, all information sits in the words, and syntax runs in parallel with logical meaning. **Supertagging** assigns a type to each word and almost finishes the parse.
- **TAG, HPSG, LFG**: richer than context-free grammar, able to describe long-distance dependencies and agreement.
- **Lexicalized grammars** (Collins, Charniak): attach the head word to each PCFG rule, because "eat pasta with a fork" and "eat pasta with sauce" need different trees although the parts of speech are the same.

**Companion algorithms:**

- **Shift-reduce**: read left to right, push words on a stack, and reduce when the top matches the right side of a rule. It is the root of the transition-based parsing above and of compilers.
- **Inside–outside**: EM for a PCFG when there are no example trees. *Inside* is the probability that a node generates exactly its span (CKY with max replaced by a **sum**), *outside* covers the rest of the sentence. It is the forward–backward of [[hmm-crf]], on trees.
- **Synchronous grammars** (synchronous CFG): each rule produces **two** sides at once, one per language, for example `NP → ⟨ADJ N, N ADJ⟩` for "red car" ↔ "xe đỏ". The basis of hierarchical phrase-based translation, Hiero ([[dich-may]]).

## Links to the present

- **Grammar-constrained decoding**: the LLM may only choose tokens the grammar allows. This is how JSON output becomes 100% valid ([[giai-ma]]).
- **Structural probes** (Hewitt & Manning 2019): distances in the syntax tree show up in BERT's embedding space, although nobody taught them.

```quiz
Q: How does CKY scale with sentence length, and why?
A: $O(n^3)$: there are $O(n^2)$ spans and each tries $O(n)$ split points.
Q: How does a dependency tree differ from a constituency tree?
A: It links words directly to words (head → dependent), with no intermediate phrase nodes.
Q: How does LAS differ from UAS?
A: UAS only needs the correct head; LAS also needs the correct relation label.
Q: Where do context-free grammars still appear with LLMs?
A: Constrained decoding: each step only allows tokens that keep the output valid, e.g. JSON or SQL.
```
