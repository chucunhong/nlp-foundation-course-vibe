---
title: Tokenization: BPE, WordPiece, Unigram, bytes
---
A model never sees letters, only **integers**. The tokenizer decides how text is cut into those integers, and it causes many puzzling LLM behaviours: poor letter counting, shaky arithmetic, higher cost for Vietnamese.

## Three granularities and their trade-offs

- **Words**: a huge vocabulary, and unseen words are hopeless (`[UNK]`).
- **Characters/bytes**: no unseen words, but sequences are 4–5 times longer.
- **Subwords**: frequent words stay whole, rare ones are split. Almost every LLM does this.

## BPE: merge the most frequent pair

Start from characters. Repeat: count all adjacent pairs, merge the most frequent into a new symbol, record the merge rule.

The classic example with word counts `low`×5, `lower`×2, `newest`×6, `widest`×3:

1. The pair `e s` occurs 6+3 = 9 times. Merge into `es`.
2. `es t` also occurs 9 times. Merge into `est`.
3. `l o` occurs 5+2 = 7 times. Merge into `lo`, then `low`.

The unseen word `lowest` now splits into `low` + `est`, morphologically right even though it was never seen.

::play bpe::

::code 1::

**Byte-level BPE** (GPT-2 onwards) starts from the 256 bytes instead of characters, so it encodes anything, emoji included, with no `[UNK]`. The letter "ế" is 3 UTF-8 bytes; if the vocabulary holds little Vietnamese, one letter can cost 2–3 tokens.

## WordPiece: merge the pair that most deserves it

BERT uses a different criterion: $\text{score}(a,b)=\frac{f(ab)}{f(a)\,f(b)}$. It favours pairs that occur together more than chance would suggest (like PMI), not merely often. To encode, it matches the longest piece from the left; word-internal pieces carry the prefix `##`.

## Unigram: start big, then prune

SentencePiece Unigram (T5, XLNet, many multilingual models) works in reverse: start with a very large set of pieces, each with a probability, and repeatedly drop those that hurt the likelihood least. To encode, find the split with the highest product of probabilities using Viterbi. Because splits have probabilities you can **sample** different ones as data augmentation (subword regularization). BPE-dropout gives BPE a similar ability.

::code 2::

## Comparison

| | How it learns | How it encodes | Used in |
|---|---|---|---|
| BPE | merge the most frequent pair | replay the merges | GPT, LLaMA, Qwen, DeepSeek |
| WordPiece | merge the highest-scoring pair | longest match | BERT |
| Unigram | prune from a large set | Viterbi | T5, ALBERT, XLNet |
| Byte/character | nothing to learn | 1 byte = 1 token | ByT5, CANINE |

**SentencePiece** is a library, not an algorithm: it treats the space as a character `▁`, so no pre-splitting is needed, and it supports both BPE and Unigram.

## Getting rid of the tokenizer?

- **BLT** (Byte Latent Transformer): groups bytes into patches whose length depends on entropy; hard-to-predict regions are cut finer.
- **H-Net**: learns the segmentation boundaries jointly with the model, hierarchically.
- **MegaByte, SpaceByte, MambaByte**: other ways to make bytes practical.
- **SuperBPE**: allows merges across spaces, so fewer tokens.

::more Trimming the vocabulary of small models::

A small multilingual model can spend **most** of its parameters on the embedding table: a vocabulary of 250,000 × 384 dimensions is 96 million numbers. If you only need Vietnamese, drop the rows that never occur ([Abdaoui et al. 2020](https://arxiv.org/abs/2010.05609)): count tokens on your corpus, keep those seen plus special and byte tokens, renumber, and copy exactly those rows. No retraining; for text made only of kept tokens the encoder's output is **identical**.

::code 3::

For a model that **generates** text, removing tokens also changes the softmax distribution (the removed tokens' probability is spread over the rest), so measure again. And keep the byte tokens, or any unfamiliar character will break it.

**How can a tokenizer become tens of times faster?** Once GPUs are fast enough, tokenizing on the CPU can become the bottleneck. [tokenizers v1](https://huggingface.co/blog/tokenizers-v1) produces exactly the same ids, but finds the split points with parallel bit operations (SIMD) instead of a regex; merges inside one preallocated buffer instead of creating new strings; **remembers words it has already seen**; and gives each thread its own memory, so none waits for a lock. Remembering words works because of Zipf's law: a few thousand words make up most of any text.

::end::

## Practical consequences

- "How many r's in strawberry?" is hard because the model sees a few tokens, not letters.
- `9.11` vs `9.9`, long numbers: how digits are split affects arithmetic. LLaMA 1–2 split every digit; GPT-4 and LLaMA 3 group up to 3.
- Low-resource languages use more tokens: higher cost and a shorter effective context.

> **Pitfall:** the space is part of the token. `"Paris"` and `" Paris"` are different tokens; a prompt that ends with a trailing space often gives worse results.

**Glitch tokens**: the tokenizer was trained on one corpus and the model on another. A token that is in the vocabulary but almost absent from the training data, such as ` SolidGoldMagikarp` in GPT-2/3, keeps a nearly random embedding and makes the model talk nonsense. To find them, look for rows of the embedding matrix with unusual norms, or ask the model to repeat every token.

```quiz
Q: How do the merge criteria of BPE and WordPiece differ?
A: BPE merges the most frequent pair. WordPiece merges the pair with the highest $f(ab)/(f(a)f(b))$, i.e. occurring together more than chance.
Q: Why does byte-level BPE need no `[UNK]`?
A: All text is a byte sequence, and all 256 bytes are in the vocabulary.
Q: Why can Unigram sample different segmentations?
A: Every piece has a probability, so every split has one; you can sample instead of always taking the best.
Q: What algorithm is SentencePiece?
A: None: it is a library that runs BPE or Unigram and treats the space as an ordinary character.
```
