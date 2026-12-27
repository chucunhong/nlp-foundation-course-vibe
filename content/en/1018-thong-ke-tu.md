---
title: Word statistics: collocations, distinctive words, spelling, clustering
---
Before calling an LLM, many questions about a corpus only need **careful counting**: which words belong together, which words set two groups apart, what a typo was meant to be, how many kinds of document there are.

## Collocations: together, or by chance?

"Strong tea" is a collocation; "of the" is just two frequent words. Three measures from counts $c_1,c_2,c_{12}$ among $N$ pairs:

| Measure | Formula | Flaw |
|---|---|---|
| **PMI** | $\log_2\frac{c_{12}N}{c_1c_2}$ | inflates rare pairs |
| **t** | $\frac{c_{12}-E}{\sqrt{c_{12}}}$ with $E=\frac{c_1c_2}N$ | favours frequent pairs |
| **LLR** (Dunning 1993) | $2\sum O\ln\frac OE$ over the 2×2 table | steadier than $\chi^2$ for small counts, but still needs a minimum count |

**By hand** (the classic example from Manning & Schütze): *new* 15,828 times, *companies* 4,675 times, adjacent 8 times in 14,307,668 words. Chance predicts $E=\frac{15828\cdot4675}{14307668}=5.17$; $t=\frac{8-5.17}{\sqrt8}=1.0$, below 2.576, so there is **not enough** evidence for a collocation.

::code 1::

The third row is the lesson: two rare words meeting **once** get the highest PMI in the table, and their LLR of 35 is also far above the 7.88 threshold; only t stays cautious. One occurrence may be a typo or a copied article, so always apply a **minimum count** first. word2vec drops very rare words for the same reason ([[word-embedding]]).

::play colloc::

## Which words set two groups apart?

With raw ratios, rare words always win. **Log-odds with a Dirichlet prior** (Monroe 2008) pulls rare words towards the shared level, then divides by the standard deviation to get a $z$ score:

$$\delta_w=\ln\frac{a_w+\alpha_w}{n_a+\alpha_0-a_w-\alpha_w}-\ln\frac{b_w+\alpha_w}{n_b+\alpha_0-b_w-\alpha_w},\qquad z_w=\frac{\delta_w}{\sqrt{\frac1{a_w+\alpha_w}+\frac1{b_w+\alpha_w}}}$$

::code 2::

"sublime" occurs only in the praising group yet scores almost nothing: one occurrence says little. **$\chi^2$** and **mutual information** are also used for **feature selection** in classifiers ([[phan-loai]]).

**Sentiment and emotion lexicons.** Words scored in advance: positive/negative (MPQA, VADER), 8 basic emotions (NRC EmoLex), or three continuous axes, **valence–arousal–dominance** (pleasant–unpleasant, excited–calm, in control–controlled). LIWC counts psychological word categories. Cheap and explainable, blind to negation and sarcasm. **Connotation**: "thrifty" and "stingy" share a literal meaning but not a shade.

## Spelling correction: the noisy channel

Someone meant $w$ but the channel distorted it into $x$. Choose $\hat w=\arg\max_wP(x\mid w)\,P(w)$: how likely the typo is, times how common the word is. $P(x\mid w)$ comes from a **confusion matrix** (which letters get typed as which), $P(w)$ from a language model.

::code 3::

"acress" has as many as six plausible candidates; only **context** ("a stellar and versatile acress") selects *actress*. That is why you need $P(w\mid\text{context})$. The same noisy-channel formula gave us statistical machine translation ([[dich-may]]) and speech recognition.

## Clustering: splitting a corpus into groups

- **K-means**: assign to the nearest centre, recompute centres, repeat. You must choose $k$. **HDBSCAN** finds dense regions, needs no $k$, and allows "belongs to no group".
- **Hierarchical**: repeatedly merge the two closest clusters into a tree. *Single link* tends to form long chains, *complete link* gives compact clusters, **Ward** merges so that variance grows least.
- **Brown clustering** (1992): merges **words** by their neighbours into a binary tree; a word's code `0110…` was a standard NER feature before word2vec.

**Measuring clusters:** with true labels use **purity**, **NMI**, **ARI**; without them, the *silhouette*. Purity has a trap: one cluster per item scores 100%.

::code 4::

## Style: who wrote it, how hard is it, which language

- **Authorship attribution**: function words ("the", "upon", "while") and character n-grams reveal habits better than content words. The landmark: Mosteller & Wallace (1964) on the disputed *Federalist* papers. **Burrows' Delta**: the mean difference in $z$ scores of the most common words.
- **Readability**: Flesch $=206.8-1.015\frac{\text{words}}{\text{sentences}}-84.6\frac{\text{syllables}}{\text{words}}$. The coefficients were fitted to English; do not apply them directly to Vietnamese, where almost every written unit is one syllable.
- **Language identification**: character n-gram profiles (Cavnar & Trenkle 1994) → fastText. Hard for short text, closely related languages and mixed sentences.

```quiz
Q: Why is PMI a poor way to rank collocations when rare words are present?
A: Two rare words that meet exactly once get a huge PMI. Apply a minimum count first, then rank.
Q: What does the Dirichlet prior do in log-odds?
A: It pulls words with few counts towards the shared level, so rare words do not score high by accident.
Q: What are the two factors of the noisy channel in spelling correction?
A: P(x|w), the chance of mistyping w as x; and P(w), how common w is, ideally given the context.
Q: Does purity 1 prove good clustering?
A: No; one cluster per item also has purity 1. NMI penalizes splitting too finely.
```
