---
title: Text preprocessing and string distance
---
Before any model, you must answer a question that only looks easy: are these two strings "the same"? This lesson covers normalization, Vietnamese word segmentation and edit distance.

## Unicode normalization: the classic Vietnamese bug

The letter "ế" can be stored as **one** character (precomposed, NFC) or **three**: e + circumflex + acute (decomposed, NFD). They look identical but `==` says no, and tokenizers split them differently.

::code 1::

::play editdist::

**NFKC** is more aggressive: it also merges "compatibility" characters such as `ﬁ`→`fi` and `①`→`1`. Good for search, but it loses information.

## The traditional steps

| Step | What it does | Still used? |
|---|---|---|
| Lowercasing | `Paris`→`paris` | Yes in BM25; not in LLMs |
| Stopword removal | drops "the", "of" | IDF already does this |
| Stemming (Porter) | chops endings by rule: *running*→*run* | English search |
| Lemmatization | dictionary form: *better*→*good* | Linguistic analysis |
| Sentence splitting | the dot in "Dr. Smith" or "3.5" does not end a sentence | Yes, when chunking for RAG |
| Truecasing | restore capitals: *hà nội*→*Hà Nội* | Speech recognition output |
| Word segmentation | "học sinh" (student) is one word | Vietnamese, Chinese, Japanese, Thai |

Vietnamese has no inflection, so stemming is unnecessary, but **word boundaries** are hard: "học sinh học sinh học" = *học sinh / học / sinh học* (students / study / biology).

## Segmentation by longest match

The simplest approach: at each position take the longest dictionary word. It is greedy, so it fails on ambiguous text. Dynamic programming over word probabilities (a unigram model) weighs the alternatives:

::code 2::

Both return *học sinh / học sinh / học*, which is **wrong**. The unigram model picks it because "học sinh" (40) is more frequent than "sinh học" (30); it has no idea which words go next to each other. Getting it right takes context, for example sequence labelling as in [[hmm-crf]]. Change the count of "sinh học" to 60 and run it again. Practical Vietnamese tools: VnCoreNLP, underthesea, PyVi.

## Edit distance (Levenshtein)

The fewest insertions, deletions and substitutions that turn one string into another, by dynamic programming:

$$D_{i,j}=\min\begin{cases}D_{i-1,j}+1&\text{delete}\\D_{i,j-1}+1&\text{insert}\\D_{i-1,j-1}+[a_i\ne b_j]&\text{substitute or keep}\end{cases}$$

::math::
**Meaning.** $D_{i,j}$ is the fewest edits that turn the first $i$ letters of word $a$ into the first $j$ letters of word $b$. $[a_i\ne b_j]$ is 1 if the two letters differ and 0 if they match.

**Why.** The last letter can be handled in only three ways: delete, insert, or replace/keep. Each leads to a **smaller problem already solved**, so we just take the cheapest.

**Example.** "ba" into "bà". We know $D_{1,1}=0$ (b matches b) and $D_{1,2}=D_{2,1}=1$. So $D_{2,2}=\min(1+1,\ 1+1,\ 0+1)=1$: one replacement does it.
::endmath::

::code 3::

The same algorithm over **words** gives **WER**, the speech-recognition metric; over **characters** it gives **CER**.

**Variants:** Damerau (adds swapping two adjacent characters), Hamming (substitutions only, equal length), Jaro–Winkler (person names), LCS (the basis of ROUGE-L), Needleman–Wunsch and Smith–Waterman (weighted alignment).

## Matching by sound: Soundex

Misspelled names usually still **sound the same**. Soundex (1918) keeps the first letter, maps the other consonants to 6 digit groups, drops vowels and cuts the result to 4 characters. Metaphone does this more carefully. The idea "hash so that similar things land together" returns in LSH ([[ann]]).

::code 4::

## Finding near-duplicates: Jaccard, MinHash, SimHash

Deduplication is mandatory when preparing pretraining data. The **Jaccard** similarity of two n-gram sets is $\frac{|A\cap B|}{|A\cup B|}$. With billions of documents you cannot compare every pair, so use **MinHash**: for a random hash function, the probability that two sets share the same minimum hash equals their Jaccard similarity.

::code 5::

## A vocabulary is never complete: Heaps' law

After reading $n$ words, how many distinct words have you met? **Heaps**: $V(n)=Kn^\beta$, with $\beta\approx0.4$–$0.6$ typical for English. A positive exponent means new words **never run out**, so a fixed dictionary always meets unknown words. That is why subwords exist ([[tokenization]]). Heaps follows from Zipf ([[lich-su]]).

**By hand:** $K=40,\beta=0.5$. Reading 1 million words gives $40\cdot1000=40{,}000$ distinct words; 100 million gives $400{,}000$. 100 times the data, 10 times the vocabulary.

::code 6::

```quiz
Q: Why normalize to NFC before processing Vietnamese?
A: The same letter can be encoded as one or several Unicode characters; without normalization, matching, counting and tokenizing all go wrong.
Q: What is the complexity of Levenshtein for strings of length $m$ and $n$?
A: $O(mn)$ time; memory can drop to $O(\min(m,n))$ because only the previous row is needed.
Q: Can WER exceed 100%?
A: Yes. If the system inserts many extra words, errors can outnumber reference words.
Q: What does MinHash estimate, and why is it efficient?
A: Jaccard similarity, using a short fixed-size signature instead of the full n-gram set; combined with LSH, only likely duplicates are compared.
```
