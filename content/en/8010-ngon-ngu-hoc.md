---
title: Do models process language like people? Surprisal, minimal pairs, other minds
---
A benchmark score tells you which **jobs** a model can do. Linguistics and psychology ask something else: which **rules** does it know, and does it process sentences the way people do? This lesson collects the tests of those two fields, along with the ways they fool us.

## Surprisal: unexpected words take longer to read

$$S(w_i)=-\log_2P(w_i\mid w_1\dots w_{i-1})$$

::math::
**Meaning.** How many bits of surprise word $w_i$ brings after reading everything before it.

**Why.** Each bit is one halving of the possibilities. A word that is almost certain carries no news, and the mind has nearly nothing to do.

**Example.** A word with probability $1/2$: 1 bit. $1/8$: 3 bits. $1/1024$: 10 bits. The probability is 128 times smaller, yet surprisal only goes from 3 to 10.
::endmath::

This is exactly the language-model loss, in bits ([[ngram]]). **Surprisal theory** (Hale 2001, Levy 2008): the effort of understanding a word is proportional to $S$. Effort is measured by how long each word is read, or how long the eye rests on it.

The famous test is the **garden-path sentence**: *The horse raced past the barn **fell***. Readers take *raced* as the main verb, and at *fell* that reading collapses: the sentence means "the horse **that was raced** past the barn fell".

Compute surprisal from a small set of possible sentences: $P(\text{prefix})$ is the total probability of all sentences that start that way, and $S(w_i)=\log_2\frac{P(w_1..w_{i-1})}{P(w_1..w_i)}$.

::code 1::

The same word *fell*: nearly 9 bits when the sentence is ambiguous, 0 bits when *ridden* has given it away. The shock is not in the word but in having to **drop the reading you believed**.

::play surprisal::

**The better the model, the less human?** Among small models, lower perplexity gives surprisal that fits reading times better. But Oh & Schuler (2022) found the opposite in the GPT-Neo and OPT families: larger models fit **worse**, because they remember so much that names no longer surprise them as they surprise people. A follow-up (2023) found the best fit at around **two billion** training tokens.

People also differ in **memory**: the start of a sentence fades. *Lossy-context surprisal* (Futrell et al. 2020) computes surprise from a blurred memory trace, which also explains errors when dependencies get too long. One of the ACL 2026 best papers continues this line: memory encoding that uses resources economically.

## Minimal pairs: asking without asking

To learn whether a model knows grammar, do not ask "is this sentence correct?". Compare the probabilities of two sentences that differ in one place:

$$P(\text{The keys to the cabinet \textbf{are} here})\overset{?}{>}P(\text{The keys to the cabinet \textbf{is} here})$$

::math::
**Meaning.** Does the model give the grammatical sentence a higher probability than the wrong one? The $?$ above $>$ means "this is what we test".

**Why.** A sentence's probability depends on many things: length, rare words, topic. The two sentences differ in **one place**, so everything else cancels and only the rule under test remains.

**Example.** The model gives the *are* sentence $3\cdot10^{-9}$ and the *is* sentence $10^{-9}$. Both are tiny, which is fine: the right one is 3 times higher, so it passes. Repeat on 1,000 pairs and count; 50% is guessing.
::endmath::

**BLiMP** (2019) has 67 sets of 1,000 pairs each: number agreement, negative polarity items (*ever* needs a negation), syntactic "islands" (places a question word cannot be moved out of)… The advantage: it works on base models and does not depend on a prompt.

The biggest trap: an average score hides **why** the model is right. *Cabinet*, sitting in between, is an **attractor**; a model that only looks at the nearest noun is still right whenever that noun has the same number as the subject.

::code 2::

The wrong rule gets about 85% on natural data and **0%** exactly where it matters. That is why Linzen et al. (2016) reported results separately by the number of attractors. When two sentences differ in length, summed log probability also favours the shorter one; keep the pair equally long.

## The meaning of constructions and of aspect

- **Construction grammar**: a sentence pattern carries meaning by itself. *She sneezed the napkin off the table* makes sense although *sneeze* takes no object; the "cause something to move" pattern supplies that meaning.
- **Aspect**: *was running* → *ran* follows; *was building a house* → *built a house* does **not**. This is the **imperfective paradox**.

An ACL 2026 best paper (arXiv 2601.09373) gave open models the second test and concluded that they tend to assume the event was completed. Months later another paper (2608.25005) audited the dataset: 76% of the items in the main group do not explicitly say the event was left unfinished, so a model's "wrong" answer may be reasonable. The general lesson: **audit the test before drawing conclusions about the model** ([[benchmark]]).

## Other minds: knowing what someone else believes

**Theory of mind** means understanding that others have beliefs of their own, which may be false. The classic Sally–Anne test: Sally puts a marble in the basket and leaves; Anne moves it to the box. Where will Sally look when she returns? The right answer is the **basket**, where she *believes* it is, not where it *is*.

::code 3::

Kosinski used 40 tasks, each with eight **control** scenarios like these, all of which had to be right: the June 2023 GPT-4 solved 75%, on a par with six-year-olds. **FANToM** (2023) asks about conversations that people join and leave, probing the same fact in several question formats, and there models do clearly worse than people. Being right in one format and wrong in another is a sign of **pattern matching**, not understanding.

## The model as an experimental subject

You can put a psychology experiment to an LLM unchanged. Take risky choice: 3,000 for sure, or an 80% chance of 4,000? The second has the higher expected value (3,200), yet most people take the sure thing. **Prospect theory** (Kahneman & Tversky) describes this: value is curved, losses hurt more than gains please, and probabilities are distorted.

::code 4::

People avoid risk for gains and seek it for losses, and the reverse at tiny probabilities: they buy both lottery tickets and insurance. A study of 20 LLMs (ACL 2026, arXiv 2602.15173): **reasoning** models stay close to expected value and are little affected by wording; **conversational** models are sensitive to order and framing, and slightly more human-like.

Be cautious about using LLMs **instead of** survey participants: their answers vary less than real people's, shift with the prompt, and the model may have read the very experiment.

::more In what structure do people and machines answer differently?::

**DiscoTrace** ([Srikanth 2026](https://arxiv.org/abs/2604.15140), EMNLP 2026 best paper) turns each answer into a sequence of **discourse acts** (answer directly, give an example, add a condition, correct the question…), built on rhetorical structure (RST) trees. Across nine question-answering communities, each has its own habits, while LLMs write in **nearly one style**, even when given that community's guidelines. LLMs also prefer breadth, answering readings of the question that people choose to skip. The lesson: sounding human sentence by sentence is not the same as organizing an answer like a human.

::end::

## How many words does a child need?

| | Amount of text | Note |
|---|---|---|
| A child | under ~100 million words | with vision and people who respond |
| **BabyLM** (a competition) | 10 or 100 million words | fixed data; who learns most efficiently? |
| An LLM | 1,000–10,000 times a child's | |

- **Poverty of the stimulus** (Chomsky): children hear too little to learn grammar from data alone, so some structure must be innate. LLMs show that a great deal can be learned from data, but with amounts no child gets; BabyLM is therefore the fairer test.
- **Impossible languages** (2024): a small GPT-2 found unnatural artificial languages (shuffled words, rules that count positions) **harder** to learn than English. This contradicts the claim that LLMs learn anything equally well.
- **Uniform information density** (UID): speakers tend to spread surprisal evenly, adding filler words before hard spots. In the same spirit, **frequent words are short** (Zipf).

```quiz
Q: What is a word's surprisal, and what does it predict in people?
A: The negative log probability of the word given the words before it; high-surprisal words are usually read more slowly.
Q: Why do larger models fit human reading times less well?
A: They remember so much that they are not surprised where people are, for example at names.
Q: Why report sentences whose attractor differs in number separately?
A: The "nearest noun" rule still gets a high average but fails on every item in that group.
Q: What controls does a false-belief test need?
A: Near-identical versions where the answer changes, such as the character never leaving or being told; the model must get all of them right.
Q: A model gives "wrong" answers on a linguistic dataset. What should you check first?
A: The dataset itself: does each item really have a single answer, and do native speakers agree?
```
