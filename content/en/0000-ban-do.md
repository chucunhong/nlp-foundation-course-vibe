---
title: A map of 75 years of NLP: where everything sits
---
Read this first for the overall frame. Do not memorize the names: each has its own lesson.

## One question throughout

The whole field turns on two things: **representing** text as numbers, and **predicting** from those numbers. Each era replaced the answer when the old one hit its ceiling.

| Era | Representation | Prediction | Ceiling |
|---|---|---|---|
| 1950–1990 Rules | symbols, grammars | hand-written rules | language has too many exceptions |
| 1990–2012 Statistics | word counts, hand-made features | Naive Bayes, HMM, CRF, SVM | rare words; "car" and "automobile" are unrelated symbols |
| 2013–2017 Neural | word vectors | RNN, LSTM, CNN | forgets far context, cannot run in parallel |
| 2017–2019 Transformer | contextual vectors | attention, pretrain + fine-tune | every task needs its own fine-tuning |
| 2020–2023 LLMs | the same, 1000 times larger | prompts, RLHF | compute, factuality, data running out |
| 2024–now Reasoning, agents | plus chains of thought, tools, memory | verifiable RL, thinking longer | reliability, cost, evaluation |

## Three leaps to remember

1. **Counts → vectors** (2013). Similar words sit close together, so learning one helps the others. [[word-embedding]]
2. **Sequential → parallel** (2017). Attention lets all words look at each other in one step, which suits GPUs. [[self-attention]]
3. **One model per task → one model for all** (2020). Learn to predict the next word long enough and untaught tasks emerge. [[pretrain]]

## A tree of techniques

```text
NLP / LLM techniques
├─ Representation   tokenization · TF-IDF · word2vec · contextual embeddings
├─ Architecture     n-gram · RNN/LSTM · Transformer
│   ├─ attention      full → GQA → MLA → sparse (DSA) → linear (KDA)
│   ├─ width          dense → MoE
│   ├─ depth          residual → hyper-connections → loops
│   └─ generation     autoregressive ↔ diffusion
├─ Training         pretraining → SFT → DPO/RLHF → verifiable RL → distillation
├─ Inference        decoding · KV cache · quantization · speculative
├─ Outside links    retrieval → RAG → tools → agents → harnesses
└─ Evaluation       metrics → benchmarks → LLM judges → interpretability → safety
```

## A tree of models

| Split by | Types |
|---|---|
| **Reading direction** | encoder (BERT) · decoder (GPT) · encoder–decoder (T5) |
| **Experts** | dense (Llama 3) · MoE (DeepSeek-V3) |
| **Sequence mixing** | attention · SSM/linear (Mamba) · hybrid (Jamba, Kimi Linear) |
| **Generation** | autoregressive · diffusion (LLaDA) |
| **Input** | text · vision–language · any modality |
| **Training stage** | base · instruct · reasoning |
| **Openness** | closed · open weights · fully open (OLMo) |

A modern model is a **combination**: Kimi Linear = decoder + MoE + linear hybrid + autoregressive + open weights.

## Old ideas do not die

::code 1::

Speculative decoding uses rejection sampling (1951). RAG uses BM25 (1994). GRPO uses REINFORCE (1992). Learning the old foundations is the fastest way to understand new techniques.

## Suggested routes

- **Quick, 2 weeks**: part 0 → [[tokenization]], [[bm25]] → part 3 → [[pretrain]], [[can-chinh]] → [[kv-cache]] → [[rag]], [[rag-eval]].
- **Complete**: in order, one lesson a day plus 10 minutes of review.
- **Architecture research**: parts 3 and 4, then [[doc-kien-truc]].
- **Building products**: parts 7, 8, 9.

```quiz
Q: Which two questions does every era of NLP answer?
A: How to represent text as numbers, and how to predict from that representation.
Q: Why did word counting hit a ceiling?
A: Each word is an isolated symbol: synonyms look unrelated and rare words lack statistics.
Q: Name four axes for classifying an LLM.
A: Reading direction, dense or MoE, sequence mixing (attention, SSM, hybrid), generation (autoregressive, diffusion); also input, training stage and openness.
```
