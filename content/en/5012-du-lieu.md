---
title: A map of training data: from Common Crawl to RL environments
---
Two models with the same architecture and size but different data behave very differently. [[pretrain]] covers the **steps** of data preparation; this lesson covers the **datasets** with names, and the three decisions behind them: what to filter, how to deduplicate, how much to mix.

## Pretraining sets through the years

| Dataset | Year | Size | What was new |
|---|---|---|---|
| BooksCorpus, WebText | 2015, 2019 | 7 thousand books; 40 GB | pages linked on Reddit with ≥ 3 karma = already picked by someone |
| **CCNet** | 2019 | many languages | keep pages that *look like Wikipedia* to an n-gram model |
| **C4** (T5) | 2019 | ~156 billion tokens | hand rules: lines ending in punctuation, no pages with banned words |
| **The Pile** | 2020 | 825 GiB | 22 curated sources combined, open |
| **RefinedWeb** (Falcon) | 2023 | 600 billion tokens released | *web only* is good enough if filtered well |
| RedPajama v1, v2 | 2023 | v2: over 100 trillion raw tokens | reproduces the LLaMA recipe; v2 ships **quality signals** so you can filter yourself |
| **Dolma** (OLMo) | 2024 | 3 trillion tokens | both data and processing code are open |
| **FineWeb**, FineWeb-Edu | 2024 | 15 and 1.3 trillion | every rule tested with small models; Edu filters for educational value |
| **DCLM** | 2024 | 240-trillion-token pool | turns data selection into a **competition**: fix the model, change the data |
| Nemotron-CC | 2024 | 6.3 trillion | gentler filtering, rewrites weak pages |
| The Stack v1, v2 | 2022, 2024 | v1: 3.1 TB, 30 programming languages; v2: 619 | source code, with attention to licences |
| **Common Pile** | 2025 | 8 TB | only public-domain or openly licensed text |
| CulturaX, FineWeb2 | 2023, 2025 | 167; over 1,000 languages | multilingual, Vietnamese included ([[da-ngu]]) |

**Common Crawl** stands behind most of this table: a non-profit that has collected billions of pages per crawl since 2007. The datasets differ mainly in how they **filter the same pool**.

## Filter with rules or with a model?

- **Rules** (C4, Gopher, RefinedWeb, FineWeb, Dolma): easy to explain, keep diversity, let many poor pages through.
- **Models** (GPT-3, LLaMA, DCLM): train a classifier for "looks like good data" versus "looks like random web". Benchmark scores rise clearly, but "good" means **similar to the examples you gave**.

::code 1::

Spam vanishes at once, but so does the everyday conversational voice. Strong filters such as FineWeb-Edu and DCLM remove about 90% of the data; Nemotron-CC argues that this leaves **too little text** for a 15-trillion-token run.

## Deduplicating billions of documents: LSH

MinHash gives each document a signature of $n$ numbers ([[tien-xu-ly]]), but comparing all pairs is still too much. **LSH** splits the signature into $b$ bands of $r$ numbers; two documents are compared only if they **match on a whole band**. For Jaccard similarity $s$:

$$P(\text{compared})=1-(1-s^r)^b,\qquad \text{threshold } s^*\approx(1/b)^{1/r}$$

::math::
**Meaning.** $s$ is the similarity of two documents, which is also the chance that one number of their signatures matches. Each band has $r$ numbers and there are $b$ bands. **One** fully matching band is enough for the pair to be compared.

**Why.** One band matches fully: $s^r$. No band does: $(1-s^r)^b$. Take 1 minus that. The power $r$ rejects dissimilar pairs, the power $b$ gives very similar ones many chances: the result is a steep step.

**Example.** $b=20,r=5$. 80% similar: compared with probability $1-(1-0.328)^{20}=99.96\%$. 30% similar: only 4.7%. The step sits near $(1/20)^{1/5}=0.55$.
::endmath::

::code 2::

The setting $b=20,r=450$ (Lee et al. 2021) only catches pairs that are over 99% alike. That paper found one 61-word sentence repeated over **60,000 times** in C4. Deduplication makes models copy less verbatim, and reduces overlap between training and test sets.

::play lsh::

## Mixing: how many times may a small source repeat?

Sampling by size lets the web swallow everything; sampling uniformly makes the model reread small sources dozens of times and memorize them. Two compromises: a power $p\propto n^\alpha$ with $0<\alpha<1$, or **UniMax**: split evenly, but **cap the epochs** of each source.

::code 3::

The number after `x` is the number of epochs. "Uniform" makes the model read the Vietnamese part 50 times. To really optimize: train many **tiny** models on different mixtures and fit a predictor (**RegMix**: 512 models of 1 million parameters), or use DoReMi. The shared weakness: a mixture that is good for a small model need not be good for a large one.

::more Outside English, filter hard or keep more?::

[Aynetdinov 2026](https://arxiv.org/abs/2604.28075) tested German on 500 million web pages: filtering hard for the best part and **repeating it for several epochs** beat a single pass over a large, lightly filtered set, and still won after 7 epochs. It is worth trying for Vietnamese, but so far it has only been shown for German.

::end::

## Data after pretraining

| Kind | Typical sets | Notes |
|---|---|---|
| Tasks phrased as instructions | **FLAN** (2021, over 60 tasks), T0 | the start of instruction tuning |
| Generated by a model | Self-Instruct, Alpaca (52 thousand), OpenHermes | cheap; inherits the teacher's errors and terms of use |
| Written by people | **OpenAssistant** (161,443 messages, 35 languages), Dolly | expensive, uneven quality |
| Real conversations | ShareGPT, **WildChat**, LMSYS-Chat-1M (1 million each for the last two) | matches real needs; privacy concerns |
| Few but good | LIMA (1,000 examples) | [[can-chinh]] |
| Preferences | HH-RLHF; **UltraFeedback** (graded by GPT-4); HelpSteer2 (10 thousand pairs) | for reward models and DPO |
| Reasoning | OpenThoughts3 (1.2 million, teacher QwQ-32B) | a higher-scoring teacher is not always a better one |
| Complete recipes | **Tülu 3**, Olmo 3 | data, code and recipe are open |
| **RL environments** | SWE-smith (50 thousand tasks, 128 repositories), SWE-rebench (over 21 thousand) | an example is no longer *text* but a **task + a checker** ([[rl-agent]]) |

The last row is the biggest recent change. Building runnable environments is costly, so SWE-ZERO (2026) teaches the basics with 300 thousand work traces that **need no execution**, then sharpens with only 13 thousand traces that were really executed.

## Three risks of web data

- **Sources are closing.** An audit of 14,000 domains: in the single year 2023–2024, over 28% of the tokens from C4's most important sources became fully off limits to crawlers.
- **Poisoning.** Carlini et al. (2023) showed they could have poisoned 0.01% of LAION-400M for **60 dollars**, by buying expired domains the dataset still pointed to. The fix: store hashes of the content.
- **Model-written text** has mixed into the web since 2022: hard to filter, and it tends to reduce diversity.

```quiz
Q: Where do C4, FineWeb and DCLM mainly differ?
A: In filtering and deduplication; most of them draw on the same Common Crawl pool.
Q: What is the risk of filtering with a classifier?
A: "Good" becomes "similar to the chosen examples": other voices disappear, and removing about 90% of the data can leave too little text for a long run.
Q: In LSH, what does raising r do, and raising b?
A: Raising r demands more similarity before a comparison (higher threshold); raising b gives more chances to match (lower threshold).
Q: Which flaw of uniform mixing does UniMax avoid?
A: Small sources repeating for too many epochs; UniMax caps the epochs and passes the rest to larger sources.
Q: How does RL data for agents differ from SFT data?
A: Each example is a task with an environment and a checker, not a model answer.
```
