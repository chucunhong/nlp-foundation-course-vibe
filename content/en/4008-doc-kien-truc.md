---
title: Reading an LLM architecture and classifying models
---
Several new models appear every week. Instead of memorizing them, learn **seven questions**. Answer all seven and you understand any model in the [Model catalog](#/model).

## The seven questions

| # | Question | Common answers |
|---|---|---|
| 1 | Who sees whom? | encoder, decoder, encoder–decoder |
| 2 | What mixes tokens? | GQA, MLA, sparse (DSA/CSA), linear (KDA/Mamba), hybrid |
| 3 | What is the FFN? | dense or MoE (how many experts, how many chosen) |
| 4 | How is position handled? | RoPE, p-RoPE, NoPE in global layers |
| 5 | How are layers connected? | pre-norm residual, mHC, AttnRes, looped ([[residual-loop]]) |
| 6 | How does it generate? | autoregressive, MTP/drafts, diffusion |
| 7 | What happened after pretraining? | base, instruct, reasoning |

## Reading a model name

`Qwen3-30B-A3B-Instruct-AWQ`: generation 3, 30 billion parameters in total, **A3B** = 3 billion active per token (MoE), instruction-tuned, quantized with AWQ ([[luong-tu]]).

## Reading `config.json`

::code 1::

::play kvmem::

## The schools of late 2026

| School | Representatives | What it bets on |
|---|---|---|
| **MoE + sparse attention** | DeepSeek V4, GLM-5.x, MiniMax M3/M4, Hunyuan Hy4 | keep access to every token, make it cheap |
| **Linear + attention hybrids** | Qwen3.5 → Qwen4, Kimi K3, Ling 3 | most layers have a fixed-size state |
| **Mamba hybrids** | Nemotron 3, Granite 4 | mostly SSM layers |
| **Dense or MoE with GQA + sliding window** | Gemma 4, Mistral, Laguna, Inkling | simple, easy to deploy |
| **Looped** | GLM-5.4, Ouro, Nanbeige 4.2 | more depth without more parameters |
| **Diffusion** | LLaDA, Mercury | parallel generation |

## Trends you can check in the catalog

- KV cache per token has fallen from hundreds of KiB to around 10 KiB.
- MoE activation ratios have fallen from 28% (Mixtral) to 2–6%.
- 1-million-token contexts are common among large models.
- Drafters (MTP, DFlash) ship with the model.

> **Be careful:** "on par with model X" in an announcement is usually measured by the vendor. Look for independent evaluation, and see [[benchmark]].

```quiz
Q: What does "A3B" in a model name mean?
A: About 3 billion parameters are active per token (an MoE model).
Q: Which config field tells you a model uses GQA?
A: `num_key_value_heads` smaller than `num_attention_heads`.
Q: What are the two main schools for reaching 1-million-token contexts?
A: Sparse attention (DSA/CSA), and hybrids with linear attention/SSMs (KDA, Gated DeltaNet, Mamba).
Q: Why does a 30B-A3B MoE generate at speeds closer to a 3B than a 30B model?
A: Each token reads and computes with only about 3 billion parameters; memory must still hold all 30 billion.
```
