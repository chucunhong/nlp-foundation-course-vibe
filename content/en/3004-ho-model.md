---
title: Three Transformer families: BERT, GPT, T5 and their descendants
---
The same block with a different **mask** and a different **training exercise** gives three families with very different characters.

## Overview

| | Encoder (BERT) | Decoder (GPT) | Encoder–decoder (T5) |
|---|---|---|---|
| Who sees whom | all tokens see each other | only the past | bidirectional encoder, causal decoder + cross |
| Exercise | fill in masked words (MLM) | predict the next word (CLM) | restore deleted spans |
| Good at | understanding, search, classification | generation, chat, anything via prompts | translation, summarization |
| Learning signal | only ~15% of tokens | 100% of tokens | the deleted spans |

::play mask::

## BERT (2018)

Select 15% of tokens: 80% of those become `[MASK]`, 10% a random word, 10% stay unchanged. Why not mask them all? Because `[MASK]` never appears in real use; the other 20% force good representations for every token. BERT also had next-sentence prediction (NSP), later shown to be unnecessary.

::code 1::

**Descendants:**

| Name | What is new |
|---|---|
| RoBERTa | no NSP, more data, dynamic masking |
| ALBERT | shares parameters across layers |
| DistilBERT, TinyBERT, MiniLM | distilled to be small |
| ELECTRA | predicts which tokens were **replaced**, learns from 100% of tokens |
| DeBERTa | separates content and position |
| SpanBERT, Longformer, BigBird | span masking; sparse attention for long text |
| XLM-R, mBERT; **PhoBERT**, ViDeBERTa | multilingual; Vietnamese |
| **ModernBERT** (2024), NeoBERT, mmBERT | BERT with RoPE, SwiGLU, FlashAttention, 8k context |

## GPT (2018 → now)

Predict the next word at every position at once. Timeline:

- **GPT-1** (117M, 2018): pretrain, then fine-tune.
- **GPT-2** (1.5B, 2019): does tasks without fine-tuning, just from a prompt.
- **GPT-3** (175B, 2020): **in-context learning**: a few examples are enough.
- **InstructGPT/ChatGPT** (2022): SFT + RLHF ([[can-chinh]]).
- **LLaMA** (2023): the open recipe (RMSNorm, SwiGLU, RoPE) almost everyone followed.
- **o1, DeepSeek-R1** (2024–2025): long reasoning learned with RL ([[rl-suy-luan]]).

**Why did decoder-only win?** It learns from every token; one format fits all tasks; the KV cache is reusable across chat turns; and in-context learning emerges.

## T5, BART and relatives

**T5** (2019): turn every task into text in, text out. **BART**: corrupt a sentence in several ways, then restore it. **UL2**: a mixture of denoising styles. **Flan-T5**: instruction-tuned. **Whisper** uses this frame for speech; **T5Gemma** (2025) attaches an encoder to Gemma.

In between: **prefix LM** (the prompt is bidirectional, the answer causal), **XLNet** (permuted order), **FIM** (fill in the middle, for code: `<PRE> before <SUF> after <MID>`).

> **Interesting:** in late 2026 the encoder–decoder returned in a new form: DeepSeek-V4.1-Flash is a "causal encoder–decoder" whose first half produces KV shared by every layer of the second half ([[attention-hieu-qua]]).

## Which one to choose?

- Embeddings, reranking, high-volume classification: encoder. Small, fast, bidirectional.
- Generation, dialogue, agents: decoder-only.
- Sequence transformation with a fixed input (speech, translation): encoder–decoder is still excellent.

```quiz
Q: Why does BERT leave unchanged or randomly replace 20% of the selected tokens?
A: So the model does not only learn good representations for `[MASK]`, which never appears in real use.
Q: Why does ELECTRA learn more efficiently than BERT?
A: It classifies every token as original or replaced, so every token gives a signal instead of 15%.
Q: Give two reasons decoder-only became the LLM default.
A: It learns from 100% of tokens, and one uniform format covers all tasks with a reusable KV cache (also: in-context learning).
Q: What is FIM for?
A: Letting a causal model fill in the middle of a text by reordering it: before, after, then the middle.
```
