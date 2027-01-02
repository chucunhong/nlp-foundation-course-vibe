# NLP Foundation

An interactive course on NLP and large language models, from counting words to the models of late 2026, and on to applying and deploying them. Every lesson exists in English and Vietnamese. ([Tiếng Việt](README.vi.md))

<!-- stats -->
**56 core lessons** (about 40 hours), 41 optional lessons, 193 core techniques out of 1,140 catalogued, 444 models.
<!-- /stats -->

**Start:** open `index.html` in a browser and press "English" in the sidebar. There is nothing to install. The first time you run code, the browser downloads Python (about 15 MB); everything else works offline. Progress, edited code and notes are stored in your browser.

**On your phone:** the site works as an installable app that also runs offline.

1. In the GitHub repository, open Settings > Pages and set Source to "GitHub Actions" (once). Every push to `master`, and every daily update, then publishes the site.
2. On the phone, open `https://<user>.github.io/<repository>/`.
3. iPhone: in Safari tap Share, then "Add to Home Screen". Android: in Chrome open the ⋮ menu, then "Install app". On iPhone, install before you start studying, because progress made in Safari does not move to the app.

Run one code snippet while online and Python also works offline afterwards. Progress is kept per device: to move it, use "Download backup" and "Import backup" on the "Notes and saved" page.

**Notes:** select any passage in a lesson, or press "☆ Save" next to a heading, to keep it for later and add a comment. "Notes and saved" in the sidebar lists everything, with search, a "Got it" mark, Markdown export, and a backup file. Clearing browser data erases notes, so download a backup now and then.

## How to study

The field is too large to memorize, so the course has two layers:

1. **Core.** The home page lists one ordered path. Each lesson answers one question, shows only the techniques worth remembering, and hands over to the next lesson. One example sentence runs from part 0 to part 5, and one company assistant from part 7 to part 9.
2. **Read more.** Newer research, variants and specialist topics are folded away under "Read more". Open them when you need them; skipping them never breaks a later core lesson.

For each lesson:

1. Answer the previous lesson's question again, then read "In plain words" and its picture before the formulas.
2. Redo the worked numbers on paper.
3. Open the playground and predict the result before moving a slider.
4. Edit the Python code and run it. Break it on purpose and explain why it broke.
5. Answer the self-check, mark the lesson as learned, and return to **Review**, which brings questions back after 1, 3, 7, 16 and 35 days.

| Page | Use it to |
|---|---|
| Lessons | learn in order |
| Technique map | look up a technique and see what it grew out of |
| Model catalog | look up a model: landmark models first, all models on request |
| Playground | experiment with one idea at a time |
| Review | remember what you learned |
| Abbreviations | look up LLM, GRPO, KV…; in lessons, hover over a dotted abbreviation |
| What is new | see recent papers and posts, sorted by lesson |

## Learning path

If your goal is narrower, take these routes through the core lessons:

| Goal | Parts |
|---|---|
| Understand how an LLM works | 0 → 2 → 3 → 4 |
| Train or fine-tune | 0 → 3 → 5 → 8 |
| Build search, RAG and agents | BM25 (part 1) → 3 → 7 → 8 → 9 |
| Serve models | 3 → 4 → 6 → 9 |

<!-- path -->
#### Part 0. Math and training basics

The shared language of everything that follows: probability, entropy, gradients.

- A map of 75 years of NLP: where everything sits
- Reading mathematical notation: an alphabet for the whole course
- Probability, entropy, cross-entropy, perplexity, KL
- Neural networks and backpropagation
- Optimization: from SGD to AdamW and Muon
- Linear algebra for NLP: vectors, projections, SVD, low rank

<details><summary>Optional: 4 lessons</summary>

- Why large networks generalize: double descent, grokking, NTK, muP
- A history of NLP: overpromises, and the ideas that survived
- Families of generative models: autoregressive, VAE, GAN, energy-based, diffusion
- Bandits: try something new, or use what works?

</details>

#### Part 1. Classical NLP

Tokenizing, counting, conditional probability. Still at work in search and RAG today.

- Text preprocessing and string distance
- Tokenization: BPE, WordPiece, Unigram, bytes
- Bag-of-words, TF-IDF and BM25
- Text classification: Naive Bayes, logistic regression, SVM, TextCNN
- N-gram language models and smoothing
- Word embeddings: PMI, LSA, word2vec, GloVe, fastText

<details><summary>Optional: 13 lessons</summary>

- Sequence labelling: HMM, Viterbi, CRF
- Topic models: pLSA, LDA, NMF, BERTopic
- Syntax: grammars, CKY, dependency parsing
- Statistical machine translation, IBM Model 1 and EM
- Information extraction, semantic roles and word senses
- Question answering, summarization and dialogue: from rules to assistants
- Multilingual NLP, with Vietnamese as the example
- Few labels: transfer, active learning, weak supervision, augmentation
- From morphology to pragmatics: finite-state machines, meaning, knowledge graphs
- Decision trees, random forests and boosting
- Inside a search engine: indexes, probability, links and clicks
- Word statistics: collocations, distinctive words, spelling, clustering
- A map of NLP tasks: inputs, outputs, grading

</details>

#### Part 2. Sequence models

RNNs, LSTMs, and why attention was invented.

- RNNs and backpropagation through time
- LSTM, GRU and the art of gating
- Seq2seq and the birth of attention

#### Part 3. The Transformer in depth

Every matrix product, from a single token to BERT, GPT and T5.

- Self-attention, number by number
- Positional encoding: sinusoidal, learned, ALiBi, RoPE, YaRN, NoPE
- The Transformer block: residuals, normalization, FFN, SwiGLU
- Three Transformer families: BERT, GPT, T5 and their descendants
- Putting it together: a small GPT that trains in your browser

<details><summary>Optional: 1 lessons</summary>

- What Transformers can compute: Chomsky, Dyck, depth and chain of thought

</details>

#### Part 4. Modern architectures

What changed from 2019 to late 2026: GQA, MLA, CSA, KDA, MoE, loops, diffusion.

- Shrinking the KV cache: MQA, GQA, MLA, sliding windows, KV sharing
- Sparse attention: from Longformer to DSA, CSA and HCA
- Linear attention, SSMs, Mamba, DeltaNet and KDA
- Mixture of Experts, Engram and conditional memory
- Multimodality: ViT, CLIP, VLMs, speech and omni models
- Reading an LLM architecture and classifying models

<details><summary>Optional: 5 lessons</summary>

- Beyond residuals: Hyper-Connections, mHC, Attention Residuals and looped Transformers
- Diffusion language models
- Speech: recognition, synthesis and real-time conversation
- LLMs beyond text: code, proofs, tables, time series, recommendation, proteins, robots
- Long memory: from Neural Turing Machines to Infini-attention and prompt compression

</details>

#### Part 5. Training LLMs

Pretraining, fine-tuning, alignment, RL with verifiable rewards, reasoning.

- Pretraining: data and scaling laws
- Parameter-efficient fine-tuning: LoRA, QLoRA and relatives
- Alignment: SFT, RLHF, DPO and their variants
- RL with verifiable rewards and reasoning models: GRPO, DAPO, GSPO
- Knowledge distillation and on-policy distillation

<details><summary>Optional: 7 lessons</summary>

- Distributed training: DP, ZeRO, TP, PP
- Continual learning, knowledge editing, unlearning and test-time learning
- RL for agents: environments, rubrics and credit assignment
- Combining models: weight merging, ensembles, routing, cascades
- Efficient reasoning: thinking just enough, overthinking, latent thought
- Scalable oversight: reward hacking, weak-to-strong, debate
- A map of training data: from Common Crawl to RL environments

</details>

#### Part 6. Generation and inference

How text is generated, why it is slow, and how to make it fast and cheap.

- Decoding: greedy, beam, top-k, top-p, min-p and structured output
- KV cache, prefill, decode and serving schedules
- Quantization: GPTQ, AWQ, GGUF, FP8, TurboQuant and model compression
- Speculative decoding: from draft models to EAGLE, MTP and DFlash

<details><summary>Optional: 1 lessons</summary>

- Hardware for LLMs: the roofline model, memory, interconnect, energy

</details>

#### Part 7. Retrieval, RAG and agents

Connecting LLMs to outside knowledge and tools.

- Neural retrieval: dense, ColBERT, SPLADE, reranking
- Approximate nearest-neighbour search: IVF, PQ, HNSW
- RAG end to end
- Advanced RAG: GraphRAG, Self-RAG, CRAG and agentic RAG
- Prompting, in-context learning and context engineering
- Agents: tools, loops, memory, multi-agent systems

<details><summary>Optional: 3 lessons</summary>

- Harnesses, memory and self-improving agents
- Search craft: chunking, filtering, score fusion, noticing a miss
- Many agents, swarms, and models that call themselves

</details>

#### Part 8. Evaluating and understanding models

Every metric, from BLEU to the RAG Triad, and how not to fool yourself.

- Metrics for classification, tagging and calibration
- Metrics for generated text: BLEU, ROUGE, BERTScore, pass@k
- Retrieval metrics: Recall@k, MRR, MAP, nDCG
- Evaluating RAG: the RAG Triad, RAGAS, RAGChecker, nuggets
- LLMs as judges, and statistics to avoid fooling yourself
- Benchmarks: a map, contamination, and reading leaderboards
- Hallucination, safety, privacy and fairness
- Evaluating agents and long tasks: outcomes, reliability, rubrics, time horizons

<details><summary>Optional: 4 lessons</summary>

- Looking inside: from probing to circuits and SAEs
- Data attribution and the geometry of representations
- Do models process language like people? Surprisal, minimal pairs, other minds
- Read failures before measuring: open coding, decision models, and wrong graders

</details>

#### Part 9. Applications and deployment

Choosing a model, costing, serving, building RAG and agents, operations.

- A map of modern LLM applications: how each is built, how it fails, how to grade it
- Choosing a model: quality, cost, API or self-hosting
- Serving LLMs: vLLM, SGLang, SLOs, queues and scaling
- RAG in practice: from a demo to a system people can use
- Agents in practice: tools, permissions, recovery, evaluation
- Operations: observability, gradual rollout, drift, incidents
- Project: building an assistant from a blank page to live use

<details><summary>Optional: 3 lessons</summary>

- Running locally: GGUF, llama.cpp, Ollama, choosing a quantization
- Practical fine-tuning: from data to deployment
- Agents with many tools that run for hours: what operators have learned

</details>
<!-- /path -->

## Repository structure

| Path | Contents |
|---|---|
| `index.html`, `site/` | the website; `site/data.js` is generated |
| `site/mobile.js`, `sw.js`, `manifest.webmanifest` | phone layout, offline copy and app install |
| `.github/workflows/` | daily update, and publishing to GitHub Pages |
| `content/guide/` | for every lesson, in both languages: the question it answers, the link from the previous lesson, a plain-words explanation, three points to remember, and the lead-in to the next lesson |
| `site/fig-lessons.js`, `site/figures.js` | the bilingual illustrations (SVG drawn in code) and the small drawing kit behind them |
| `content/vi/`, `content/en/` | lessons in Markdown; the English files reuse the Vietnamese files' code through `::code N::` |
| `catalog/techniques/` | one line per technique: name, year, lesson, source, ancestor, idea |
| `catalog/models_classic.txt`, `catalog/models_2026.json` | model catalog |
| `catalog/glossary.txt` | abbreviations and their meaning |
| `catalog/core.txt` | which lessons, techniques and models are core |
| `catalog/radar.json` | papers and posts found by the updater |
| `tools/` | build, check, update and source-list scripts |

## Updating and editing

```
python tools/update.py         # scan arXiv, Hugging Face, OpenRouter and the feeds below
python tools/build.py          # rebuild the site after editing content
python tools/check.py          # run every snippet, check links and translations
python tools/check.py --refs   # compare arXiv ids with paper titles
python tools/sources.py        # regenerate the source lists in this file
node tools/test_site.mjs       # open every page and playground in Chrome
node tools/test_site.mjs fig   # check every illustration for cut-off or overlapping labels
```

`update.py` files new papers and posts under lessons by keyword and lists names the course does not cover yet. It does not write lessons. After you push the repository to GitHub, `.github/workflows/update.yml` runs it every morning.

**Adding new knowledge to the lessons is a manual step**, best done every week or two:

1. `git pull --no-rebase` to get the bot's latest list.
2. Read `catalog/radar.json` or the "What is new" page, check the original sources, then edit both `content/vi` and `content/en`. The maintainer does this with a local Claude Code command, `/cap-nhat`, which is not part of this repository.
3. Run the build and checks above, review `git diff`, commit and push. The checks catch broken code and links, not wrong facts.

If `git push` is rejected, the bot committed first: pull, then push again. If `site/data.js` conflicts, do not edit it by hand. Run `git checkout --ours site/data.js`, then `python tools/build.py`, `git add site/data.js` and `git commit --no-edit`.

You need Python 3.10+ and `numpy` for `check.py`, and Node 22+ with Chrome or Edge for `test_site.mjs`.

## How far to trust it

All code is executed by the checks, and arXiv ids are matched against paper titles. The explanations were written and checked by Claude, not reviewed by experts, and many recent papers were read as abstracts rather than in full. Numbers from vendor blogs are the vendors' own. Code examples and playgrounds are small simulations made to show an idea, not reproductions of results. For anything important, read the original source.

Prices, hardware figures and commands in part 9 were correct in late December 2026.

## Sources

### Books, courses and overviews

Used to decide what the course must cover:

- [Speech and Language Processing, 3rd edition draft](https://web.stanford.edu/~jurafsky/slp3/), Dan Jurafsky and James H. Martin
- [Stanford CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/)
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)
- [Prompt Engineering Guide](https://www.promptingguide.ai/)
- [RAG Techniques](https://github.com/NirDiamant/RAG_Techniques), Nir Diamant
- Surveys: [attention mechanisms](https://arxiv.org/abs/2609.39661), [on-policy distillation](https://arxiv.org/abs/2604.00626)
- Awards: [ACL test of time 2026](https://www.aclweb.org/portal/content/announcement-2026-acl-test-time-paper-award), [ACL best papers since 2001](https://aclweb.org/aclwiki/Best_paper_awards), [ICLR 2026](https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/), [ICML 2026](https://blog.icml.cc/?p=1347), [COLM 2026](https://colm.cc/virtual/2026/awards_detail), [EMNLP 2026](https://2026.emnlp.org/program/awards/), [NeurIPS](https://blog.neurips.cc/)

### Model data

- [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/), Sebastian Raschka: architectures of 2026 open models
- [OpenRouter](https://openrouter.ai/models): release dates and prices
- [Hugging Face](https://huggingface.co/models): parameter counts and configurations
- [nlp.com.ai model list](https://nlp.com.ai/models/): some open models of late 2026
- [InferenceX](https://inferencex.semianalysis.com/): serving benchmarks

### Library documentation

Feature lists were compared with the technique map: [Transformers](https://huggingface.co/docs/transformers/index), [PEFT](https://huggingface.co/docs/peft/index), [TRL](https://huggingface.co/docs/trl/index), [vLLM](https://docs.vllm.ai/), [mergekit](https://github.com/arcee-ai/mergekit), [Ragas](https://docs.ragas.io/en/stable/), [DeepEval](https://deepeval.com/docs/getting-started).

### Feeds scanned by the updater

These are scanned for new posts. Being listed here does not mean every post was read. arXiv, Hugging Face daily papers and OpenRouter are scanned as well.

<!-- feeds -->
- Ai2: <https://allenai.org/rss.xml>
- Anthropic Engineering: <https://www.anthropic.com/engineering>
- BAIR: <https://bair.berkeley.edu/blog/feed.xml>
- Cameron Wolfe: <https://cameronrwolfe.substack.com/feed>
- Eugene Yan: <https://eugeneyan.com/rss/>
- Google Research: <https://research.google/blog/rss/>
- Hamel Husain: <https://hamel.dev/index.xml>
- Hugging Face: <https://huggingface.co/blog/feed.xml>
- Interconnects: <https://www.interconnects.ai/feed>
- Lilian Weng: <https://lilianweng.github.io/index.xml>
- Maarten Grootendorst: <https://newsletter.maartengrootendorst.com/feed>
- Mistral: <https://mistral.ai/rss.xml>
- NVIDIA: <https://developer.nvidia.com/blog/feed/>
- OpenAI: <https://openai.com/news/rss.xml>
- Philipp Schmid: <https://www.philschmid.de/rss>
- Prime Intellect: <https://www.primeintellect.ai/blog>
- PyTorch: <https://pytorch.org/blog/feed/>
- Qdrant: <https://qdrant.tech/articles/index.xml>
- Sebastian Raschka: <https://magazine.sebastianraschka.com/feed>
- Simon Willison: <https://simonwillison.net/atom/entries/>
- Stanford CRFM: <https://crfm.stanford.edu/feed.xml>
- Thinking Machines: <https://thinkingmachines.ai/blog/>
- Together AI: <https://www.together.ai/blog/rss.xml>
- Weaviate: <https://weaviate.io/blog/rss.xml>
- vLLM: <https://vllm.ai/blog/rss.xml>
<!-- /feeds -->

### Everything cited in the course

<!-- sources -->
**133 web pages and 995 papers** are linked from the lessons and the technique map. The lists below are generated from the course content by `python tools/sources.py`.

### Blogs, documentation and reports

<details><summary><b>Anthropic</b> (16)</summary>

- [A postmortem of three recent issues](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)
- [Building strong safety evaluations](https://www.anthropic.com/research/building-strong-safety-evaluations)
- [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- [Code execution with MCP for efficient agents](https://www.anthropic.com/engineering/code-execution-with-mcp)
- [Confidential Inference via trusted VMs](https://www.anthropic.com/research/confidential-inference-trusted-vms)
- [Contextual retrieval in AI systems](https://www.anthropic.com/news/contextual-retrieval)
- [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [Eval awareness in Opus 4.6 on BrowseComp](https://www.anthropic.com/engineering/eval-awareness-browsecomp)
- [Harness design for long-running apps](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- [How we built Claude Code auto mode](https://www.anthropic.com/engineering/claude-code-auto-mode)
- [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
- [Infrastructure noise in agentic coding evals](https://www.anthropic.com/engineering/infrastructure-noise)
- [Introducing advanced tool use for Claude](https://www.anthropic.com/engineering/advanced-tool-use)
- [The components of agent memory](https://www.anthropic.com/engineering/components-of-agent-memory)
- [The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory)

</details>
<details><summary><b>Hugging Face</b> (14)</summary>

- [A failed experiment: Infini-Attention, and why we should keep trying?](https://huggingface.co/blog/infini-attention)
- [BenchMIRT: What are LLM benchmarks actually measuring?](https://huggingface.co/blog/allenai/benchmirt)
- [Can Qwen4 read DeepSeek's n-gram table? A tokeniser bridge, and the two controls that change the conclusion](https://huggingface.co/blog/Vardaan97/qwen4-reads-deepseek-engram)
- [Can Your Agent's Memory Find the Answer? Introducing recall-eval](https://huggingface.co/blog/recall-eval)
- [Harness Adapters for All, Now!](https://huggingface.co/blog/harness-adapters-for-all)
- [How to build and maintain an agentic evaluation](https://huggingface.co/blog/agentic-evals)
- [Keep the Tokens Flowing: Lessons from 16 Open-Source RL Libraries](https://huggingface.co/blog/async-rl-training-landscape)
- [Multi-Agent RL: Teaching LLMs to Coordinate](https://huggingface.co/blog/tngtech/multi-agent-rl-teaching-llms-to-coordinate)
- [Quantization-Aware Healing: a compressed, 4-bit model that outperforms its full-precision original](https://huggingface.co/blog/MultiverseComputingCAI/quantization-aware-healing)
- [SFT Trainer](https://huggingface.co/docs/trl/sft_trainer)
- [SmolSwarm: learning to collaborate through self-distillation](https://huggingface.co/blog/smolswarm)
- [Swarms, Flocks, Gangs: How to build, train, and evaluate multi-agent systems](https://huggingface.co/blog/training-swarms)
- [Token Pooling-Aware Training for Multi-Vector Embedding Models](https://huggingface.co/blog/token-pooling)
- [tokenizers v1: encode, decode and scaling, measured](https://huggingface.co/blog/tokenizers-v1)

</details>
<details><summary><b>Together AI</b> (9)</summary>

- [Accelerate RL rollouts by up to 50% with distribution-aware speculative decoding](https://www.together.ai/blog/distribution-aware-speculative-decoding)
- [Cache-aware prefill–decode disaggregation (CPD) for up to 40% faster long-context LLM serving](https://www.together.ai/blog/cache-aware-disaggregated-inference)
- [Consistency diffusion language models: Up to 14x faster inference without sacrificing quality](https://www.together.ai/blog/consistency-diffusion-language-models)
- [Distilling Kimi-K3.1-Pro into Qwen3.8-27B: Teaching a model a new language](https://www.together.ai/blog/distilling-kimi-into-qwen)
- [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://www.together.ai/blog/flashattention-4)
- [How speech models fail where it matters the most and what to do about it](https://www.together.ai/blog/how-speech-models-fail)
- [Multi-teacher on-policy distillation (MOPD)](https://www.together.ai/blog/multi-teacher-on-policy-distillation)
- [Parcae: Doing more with fewer parameters using stable looped models](https://www.together.ai/blog/parcae)
- [Plan, divide, and conquer: How weak models excel at long context tasks](https://www.together.ai/blog/plan-divide-conquer)

</details>
<details><summary><b>Qdrant</b> (7)</summary>

- [Approximate Sparse Search in Qdrant: Speed Up Retrieval by Cutting Dimensions](https://qdrant.tech/articles/sparse-query-cutting/)
- [BM42: Attention-Based Sparse Embeddings for Hybrid Search](https://qdrant.tech/articles/bm42/)
- [Faster Indexing at Scale with PiPNN](https://qdrant.tech/articles/faster-indexing-at-scale-with-pipnn/)
- [Filterable HNSW Without Recall Loss](https://qdrant.tech/articles/filterable-hnsw/)
- [Filtered Vector Search: What ACORN Fixes, and What Fixes ACORN](https://qdrant.tech/articles/filtered-vector-search-acorn/)
- [Predicting Weak Retrieval Without an LLM](https://qdrant.tech/articles/predicting-weak-retrieval/)
- [miniCOIL: on the Road to Usable Sparse Neural Retrieval](https://qdrant.tech/articles/minicoil/)

</details>
<details><summary><b>Prime Intellect</b> (6)</summary>

- [Learnings from Auditing Public Evaluations](https://www.primeintellect.ai/blog/auditing-public-evaluations)
- [On the Nature of the Swarm](https://www.primeintellect.ai/blog/on-the-nature-of-the-swarm)
- [Systematic Reward Hacking and Prime Sprints](https://www.primeintellect.ai/blog/reward-hacking)
- [Uncovering a universal offline sandbox escape](https://www.primeintellect.ai/blog/universal-offline-sandbox-escape)
- [prime-rl 0.10.0: faster training, our new RL loss IPO, and one unified eval stack](https://www.primeintellect.ai/blog/prime-rl-0-10-verifiers-0-4)
- [verifiers v1: Decomposing Tasksets and Harnesses for Agentic RL & Evaluations](https://www.primeintellect.ai/blog/verifiers-v1)

</details>
<details><summary><b>vLLM</b> (6)</summary>

- [Cov-EPLB: Covariance-Aware Expert Load Balancing for MoE Serving in vLLM](https://vllm.ai/blog/2026-12-12-cov-eplb-expert-load-balancing)
- [Encoder Disaggregation in vLLM: Scaling Multimodal Serving with EPD](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd)
- [Sleep Mode](https://docs.vllm.ai/en/latest/features/sleep_mode/)
- [Suffix Decoding on the GPU: Draft-Model-Free Speculation in vLLM's Model Runner V2](https://vllm.ai/blog/2026-11-30-suffix-decoding-mrv2)
- [vLLM: Disaggregated Prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
- [vLLM: Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization/)

</details>
<details><summary><b>Ai2</b> (5)</summary>

- [Can we trust LLMs to judge whether a research idea is novel?](https://allenai.org/blog/novelty-bench)
- [Introducing DR Tulu 2: An open deep research agent trained in diverse simulated environments](https://allenai.org/blog/dr-tulu2)
- [Molmo 3: Bringing 3D understanding and grounding to an open vision-language model](https://allenai.org/blog/molmo3)
- [MolmoPoint: Better pointing architecture for vision-language models](https://allenai.org/blog/molmopoint)
- [SPECTER3: Embeddings for scientific search and patent retrieval](https://allenai.org/blog/specter3)

</details>
<details><summary><b>GitHub</b> (5)</summary>

- [Data Annotation Best Practices Guide · center-for-threat-informed-defense/tram Wiki](https://github.com/center-for-threat-informed-defense/tram/wiki/Data-Annotation-Best-Practices-Guide)
- [llm-d/llm-d: State of the art inference performance with modern accelerators on Kubernetes](https://github.com/llm-d/llm-d)
- [ml-engineering/training/instabilities/training-loss-patterns.md at master · stas00/ml-engineering](https://github.com/stas00/ml-engineering/blob/master/training/instabilities/training-loss-patterns.md)
- [open-telemetry/semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai)
- [spotify/annoy: Approximate Nearest Neighbors in C++/Python optimized for memory usage and loading/saving to disk](https://github.com/spotify/annoy)

</details>
<details><summary><b>Google Research</b> (5)</summary>

- [Building better AI benchmarks: How many raters are enough?](https://research.google/blog/building-better-ai-benchmarks-how-many-raters-are-enough/)
- [Commitment tuning: Training reasoning models without annotated rationales](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)
- [ConvApparel: Measuring and bridging the realism gap in user simulators](https://research.google/blog/convapparel-measuring-and-bridging-the-realism-gap-in-user-simulators/)
- [New framework for auditing machine unlearning](https://research.google/blog/new-framework-for-auditing-machine-unlearning/)
- [The sleep framework: A new way for LLMs to retain knowledge in continual learning](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/)

</details>
<details><summary><b>BAIR (Berkeley)</b> (4)</summary>

- [Delete the Paper, Beat the Authors: Introducing FrontierCS 2](https://bair.berkeley.edu/blog/2026/12/03/fcs2/)
- [Fantastic ML Discoveries and Where to Find Them](https://bair.berkeley.edu/blog/2026/12/05/fantasticml/)
- [Learning Continually from Inference Compute](https://bair.berkeley.edu/blog/2026/12/21/population-serving/)
- [Scaling Laws for Rosetta Neurons: Universality, Superposition, and Specialization](https://bair.berkeley.edu/blog/2026/12/14/rosetta-neuron-scaling/)

</details>
<details><summary><b>Hamel Husain</b> (3)</summary>

- [AI Evals: Everything You Need to Know](https://hamel.dev/blog/posts/evals-faq/)
- [How To Use Decision Models for Evals](https://hamel.dev/blog/posts/decision-model-evals/)
- [Lies, Damned Lies, and AI Benchmarks](https://hamel.dev/blog/posts/benchmarks/)

</details>
<details><summary><b>Lilian Weng</b> (3)</summary>

- [Harness Engineering for Self-Improvement](https://lilianweng.github.io/posts/2026-07-04-harness/)
- [Meta-Learning: Learning to Learn Fast](https://lilianweng.github.io/posts/2018-11-30-meta-learning/)
- [The Multi-Armed Bandit Problem and Its Solutions](https://lilianweng.github.io/posts/2018-01-23-multi-armed-bandit/)

</details>
<details><summary><b>Mistral AI</b> (3)</summary>

- [Introducing Agentic Search](https://mistral.ai/news/agentic-search/)
- [Keyrings and TextOrca: a diversity-preserving, distortion-free watermark and a stronger detector, served under speculative decoding](https://mistral.ai/news/keyrings-textorca-watermark/)
- [Voxtral Transcribe 3: Under the hood.](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/)

</details>
<details><summary><b>NVIDIA</b> (3)</summary>

- [Co-Designing Sparse Attention for Efficient Long-Context Inference](https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/)
- [H100 GPU](https://www.nvidia.com/en-us/data-center/h100/)
- [H200 GPU](https://www.nvidia.com/en-us/data-center/h200/)

</details>
<details><summary><b>OpenAI</b> (3)</summary>

- [How we detect frontier model misalignment](https://openai.com/index/how-we-detect-frontier-model-misalignment/)
- [Reasoning models struggle to control their chains of thought, and that’s good](https://openai.com/index/reasoning-models-chain-of-thought-controllability/)
- [Towards safety cases for frontier AI training](https://openai.com/index/towards-safety-cases-for-frontier-ai-training/)

</details>
<details><summary><b>Sebastian Raschka</b> (3)</summary>

- [How Claude Watermarks AI-Generated Text](https://magazine.sebastianraschka.com/p/claude-watermarking)
- [Language Models for Text Classification: From Bag-of-Words to Jev](https://magazine.sebastianraschka.com/p/classifier-history-and-jev)
- [Looped Transformers, Qwen4 on the DGX Spark, and the Open-Weight Gap](https://magazine.sebastianraschka.com/p/roundup-looped-transformers-qwen4)

</details>
<details><summary><b>Thinking Machines</b> (3)</summary>

- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
- [Modular Manifolds](https://thinkingmachines.ai/blog/modular-manifolds/)

</details>
<details><summary><b>Weaviate</b> (3)</summary>

- [HFresh: Memory-Efficient Vector Search](https://weaviate.io/blog/hfresh)
- [Migrating embedding models in-place](https://weaviate.io/blog/migrating-embeddings-in-place)
- [PathSeer: Adaptive Filtered Vector Search](https://weaviate.io/blog/pathseer-filtered-vector-search)

</details>
<details><summary><b>Nous Research</b> (2)</summary>

- [Efficient pretraining with token superposition](https://nousresearch.com/token-superposition)
- [Model Neuroscience: Dissecting Behavioral Change With Targeted Contrastive Neuron Attribution](https://nousresearch.com/neuron-steering)

</details>
<details><summary><b>Transformer Circuits</b> (2)</summary>

- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

</details>
<details><summary><b>Cameron Wolfe</b> (1)</summary>

- [Decision Models: Jev, Kev, Mammoth, Nimble, and More](https://cameronrwolfe.substack.com/p/decision-models)

</details>
<details><summary><b>Chip Huyen</b> (1)</summary>

- [Predictive Human Preference: From Model Ranking to Model Routing](https://huyenchip.com/2024/02/28/predictive-human-preference.html)

</details>
<details><summary><b>Distill</b> (1)</summary>

- [Why Momentum Really Works](https://distill.pub/2017/momentum/)

</details>
<details><summary><b>Eugene Yan</b> (1)</summary>

- [Lessons from 12 Evals: Where They Break and What to Measure Instead](https://eugeneyan.com/writing/public-evals/)

</details>
<details><summary><b>Philipp Schmid</b> (1)</summary>

- [How Agents Manage Other Agents: Four Subagents Patterns in 2026](https://www.philschmid.de/subagent-patterns-2026)

</details>
<details><summary><b>Stanford CRFM</b> (1)</summary>

- [Reliable and Efficient Amortized Model-Based Evaluation](https://crfm.stanford.edu/2025/06/04/reliable-and-efficient-evaluation.html)

</details>
<details><summary><b>The Gradient</b> (1)</summary>

- [Do text embeddings perfectly encode text?](https://thegradient.pub/text-embedding-inversion/)

</details>
<details><summary><b>Other sites</b> (21)</summary>

- [2027 State of Agent Engineering](https://www.langchain.com/state-of-agent-engineering)
- [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
- [C2PA: content provenance standard](https://c2pa.org)
- [CUPED](https://exp-platform.com/cuped/)
- [Exponential Backoff and Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)
- [Guidelines for Human-AI Interaction](https://www.microsoft.com/en-us/research/publication/guidelines-for-human-ai-interaction/)
- [InferenceX: chip specifications and comparison](https://inferencex.semianalysis.com/gpu-specs)
- [Inside–outside algorithm](https://en.wikipedia.org/wiki/Inside%E2%80%93outside_algorithm)
- [Introduction to LLM Evaluation Metrics](https://deepeval.com/docs/metrics-introduction)
- [LLM 2026](https://genai.owasp.org/top-10-for-llm-applications-2026/)
- [NVIDIA's official statement on the Vera Rubin spec change (Wccftech)](https://wccftech.com/nvidia-official-statement-on-vera-rubin-spec-change/)
- [ReviewBench: An open benchmark for AI code review](https://github.blog/ai-and-ml/reviewbench-an-open-benchmark-for-ai-code-review/)
- [Task-Completion Time Horizons of Frontier AI Models](https://metr.org/time-horizons/)
- [Top 10 For Agentic Applications 2026](https://genai.owasp.org/top-10-for-agentic-applications-2026/)
- [TruLens: RAG Triad](https://www.trulens.org/getting_started/core_concepts/rag_triad/)
- [US patent 1261167A (Soundex)](https://patents.google.com/patent/US1261167A/en)
- [VinUni công bố xếp hạng: AI của tỷ phú Phạm Nhật Vượng đứng đầu ở 1 chỉ số](https://cafef.vn/vinuni-cong-bo-xep-hang-ai-cua-ty-phu-pham-nhat-vuong-dung-tren-chatgpt-va-gemini-o-1-chi-so-188260706222217467.chn)
- [VinUni ra mắt bộ công cụ đánh giá năng lực AI dành cho tiếng Việt](https://vneconomy.vn/techconnect/vinuni-ra-mat-bo-cong-cu-danh-gia-nang-luc-ai-danh-cho-tieng-viet.htm)
- [What We’ve Learned From A Year of Building with LLMs](https://applied-llms.org/)
- [What is the Model Context Protocol (MCP)?](https://modelcontextprotocol.io)
- [Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl)

</details>

### Papers, by course part

Each paper is listed once, under the first part that uses it.

<details><summary><b>Part 0. Math and training basics</b> (59)</summary>

- [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146)
- [A Generalization of Sampling Without Replacement from a Finite Universe](https://doi.org/10.1080/01621459.1952.10483446)
- [A Mathematical Theory of Communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)
- [A Tutorial on Thompson Sampling](https://arxiv.org/abs/1707.02038)
- [APOLLO: SGD-like Memory, AdamW-level Performance](https://arxiv.org/abs/2412.05270)
- [AdaBelief Optimizer: Adapting Stepsizes by the Belief in Observed Gradients](https://arxiv.org/abs/2010.07468)
- [Adafactor: Adaptive Learning Rates with Sublinear Memory Cost](https://arxiv.org/abs/1804.04235)
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
- [Adaptive Subgradient Methods for Online Learning and Stochastic Optimization](https://jmlr.org/papers/v12/duchi11a.html)
- [An Explanation of In-context Learning as Implicit Bayesian Inference](https://arxiv.org/abs/2111.02080)
- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
- [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167)
- [Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144)
- [Consistency Models](https://arxiv.org/abs/2303.01469)
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
- [Deep Double Descent: Where Bigger Models and More Data Hurt](https://arxiv.org/abs/1912.02292)
- [Deep Networks with Stochastic Depth](https://arxiv.org/abs/1603.09382)
- [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852)
- [Finite-time Analysis of the Multiarmed Bandit Problem](https://doi.org/10.1023/A:1013689704352)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661)
- [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782)
- [Grokfast: Accelerated Grokking by Amplifying Slow Gradients](https://arxiv.org/abs/2405.20233)
- [Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets](https://arxiv.org/abs/2201.02177)
- [How much do language models memorize?](https://arxiv.org/abs/2505.24832)
- [Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization](https://arxiv.org/abs/1603.06560)
- [I.—COMPUTING MACHINERY AND INTELLIGENCE](https://doi.org/10.1093/mind/LIX.236.433)
- [Improving neural networks by preventing co-adaptation of feature detectors](https://arxiv.org/abs/1207.0580)
- [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0)
- [MaskGAN: Better Text Generation via Filling in the______](https://arxiv.org/abs/1801.07736)
- [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)
- [Neural Tangent Kernel: Convergence and Generalization in Neural Networks](https://arxiv.org/abs/1806.07572)
- [On Information and Sufficiency](https://doi.org/10.1214/aoms/1177729694)
- [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602)
- [Prevalence of Neural Collapse during the terminal phase of deep learning training](https://arxiv.org/abs/2008.08186)
- [Prodigy: An Expeditiously Adaptive Parameter-Free Learner](https://arxiv.org/abs/2306.06101)
- [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217)
- [R-Drop: Regularized Dropout for Neural Networks](https://arxiv.org/abs/2106.14448)
- [Reconciling modern machine learning practice and the bias-variance trade-off](https://arxiv.org/abs/1812.11118)
- [Reducing Transformer Depth on Demand with Structured Dropout](https://arxiv.org/abs/1909.11556)
- [Regularization of Neural Networks using DropConnect](https://proceedings.mlr.press/v28/wan13.html)
- [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567)
- [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983)
- [SOAP: Improving and Stabilizing Shampoo using Adam](https://arxiv.org/abs/2409.11321)
- [SeqGAN: Sequence Generative Adversarial Nets with Policy Gradient](https://arxiv.org/abs/1609.05473)
- [Shampoo: Preconditioned Stochastic Tensor Optimization](https://arxiv.org/abs/1802.09568)
- [Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training](https://arxiv.org/abs/2305.14342)
- [Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675)
- [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466)
- [The Approximation of One Matrix by Another of Lower Rank](https://doi.org/10.1007/BF02288367)
- [The Georgetown-IBM experiment demonstrated in January 1954](https://aclanthology.org/www.mt-archive.info/00/AMTA-2004-Hutchins.pdf)
- [The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm](https://arxiv.org/abs/2505.16932)
- [The Road Less Scheduled](https://arxiv.org/abs/2405.15682)
- [The information bottleneck method](https://arxiv.org/abs/physics/0004057)
- [The perceptron: A probabilistic model for information storage and organization in the brain.](https://doi.org/10.1037/h0042519)
- [Transformers learn in-context by gradient descent](https://arxiv.org/abs/2212.07677)
- [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530)
- [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html)
- [Variational Inference with Normalizing Flows](https://arxiv.org/abs/1505.05770)

</details>
<details><summary><b>Part 1. Classical NLP</b> (138)</summary>

- [A Critique and Improvement of an Evaluation Metric for Text Segmentation](https://aclanthology.org/J02-1002/)
- [A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting](https://doi.org/10.1006/jcss.1997.1504)
- [A Neural Probabilistic Language Model](https://jmlr.org/papers/v3/bengio03a.html)
- [A STATISTICAL INTERPRETATION OF TERM SPECIFICITY AND ITS APPLICATION IN RETRIEVAL](https://doi.org/10.1108/eb026526)
- [A Sequential Algorithm for Training Text Classifiers](https://arxiv.org/abs/cmp-lg/9407020)
- [A general method applicable to the search for similarities in the amino acid sequence of two proteins](https://doi.org/10.1016/0022-2836(70)90057-4)
- [A large annotated corpus for learning natural language inference](https://arxiv.org/abs/1508.05326)
- [A robust self-learning method for fully unsupervised cross-lingual mappings of word embeddings](https://arxiv.org/abs/1805.06297)
- [A vector space model for automatic indexing](https://doi.org/10.1145/361219.361220)
- [Abstract Meaning Representation for Sembanking](https://aclanthology.org/W13-2322/)
- [Accurate Methods for the Statistics of Surprise and Coincidence](https://aclanthology.org/J93-1003/)
- [Autoencoding Variational Inference For Topic Models](https://arxiv.org/abs/1703.01488)
- [Automatic Acquisition of Hyponyms from Large Text Corpora](https://aclanthology.org/C92-2082/)
- [Automatic Labeling of Semantic Roles](https://aclanthology.org/J02-3001/)
- [Automatic Word Sense Discrimination](https://aclanthology.org/J98-1004/)
- [Automatic sense disambiguation using machine readable dictionaries](https://doi.org/10.1145/318723.318728)
- [BERTopic: Neural topic modeling with a class-based TF-IDF procedure](https://arxiv.org/abs/2203.05794)
- [BPE-Dropout: Simple and Effective Subword Regularization](https://arxiv.org/abs/1910.13267)
- [Bag of Tricks for Efficient Text Classification](https://arxiv.org/abs/1607.01759)
- [Beyond "To whom it may concern": Tailoring Machine Translation to Audience and Intent](https://arxiv.org/abs/2606.03259)
- [Bidirectional Attention Flow for Machine Comprehension](https://arxiv.org/abs/1611.01603)
- [Bidirectional LSTM-CRF Models for Sequence Tagging](https://arxiv.org/abs/1508.01991)
- [ByT5: Towards a token-free future with pre-trained byte-to-byte models](https://arxiv.org/abs/2105.13626)
- [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871)
- [CANINE: Pre-training an Efficient Tokenization-Free Encoder for Language Representation](https://arxiv.org/abs/2103.06874)
- [CatBoost: unbiased boosting with categorical features](https://arxiv.org/abs/1706.09516)
- [Class-Based n-gram Models of Natural Language](https://aclanthology.org/J92-4003/)
- [Computational Interpretations of the Gricean Maxims in the Generation of Referring Expressions](https://arxiv.org/abs/cmp-lg/9504020)
- [Contextual String Embeddings for Sequence Labeling](https://aclanthology.org/C18-1139/)
- [Convolutional Neural Networks for Sentence Classification](https://arxiv.org/abs/1408.5882)
- [Crowdsourcing a Word-Emotion Association Lexicon](https://arxiv.org/abs/1308.6297)
- [Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds](https://arxiv.org/abs/1906.03671)
- [Deep Biaffine Attention for Neural Dependency Parsing](https://arxiv.org/abs/1611.01734)
- [Deep Pyramid Convolutional Neural Networks for Text Categorization](https://aclanthology.org/P17-1052/)
- [Deep contextualized word representations](https://arxiv.org/abs/1802.05365)
- [Discriminative Training Methods for Hidden Markov Models: Theory and Experiments with Perceptron Algorithms](https://aclanthology.org/W02-1001/)
- [Distant supervision for relation extraction without labeled data](https://aclanthology.org/P09-1113/)
- [Distributed Representations of Sentences and Documents](https://arxiv.org/abs/1405.4053)
- [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546)
- [Don't Give Me the Details, Just the Summary! Topic-Aware Convolutional Neural Networks for Extreme Summarization](https://arxiv.org/abs/1808.08745)
- [Double Trouble: Bilingual Pretraining Leaves Language-Conditioned Effects in Shared-Language Representations](https://arxiv.org/abs/2608.26576)
- [Dual Learning for Machine Translation](https://arxiv.org/abs/1611.00179)
- [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955)
- [EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks](https://arxiv.org/abs/1901.11196)
- [ELIZA—A Computer Program For the Study of Natural Language Communication Between Man and Machine](https://doi.org/10.1145/365153.365168)
- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [Efficient Few-Shot Learning Without Prompts](https://arxiv.org/abs/2209.11055)
- [End-to-end Neural Coreference Resolution](https://arxiv.org/abs/1707.07045)
- [Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606)
- [Error bounds for convolutional codes and an asymptotically optimum decoding algorithm](https://doi.org/10.1109/TIT.1967.1054010)
- [Exploiting Cloze Questions for Few Shot Text Classification and Natural Language Inference](https://arxiv.org/abs/2001.07676)
- [FEVER: a large-scale dataset for Fact Extraction and VERification](https://arxiv.org/abs/1803.05355)
- [GEO: Generative Engine Optimization](https://arxiv.org/abs/2311.09735)
- [GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer](https://arxiv.org/abs/2311.08526)
- [Gated Self-Matching Networks for Reading Comprehension and Question Answering](https://aclanthology.org/P17-1018/)
- [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/)
- [Gold vs.~Translation: Are We Measuring Language, Knowledge, or Locality in Translated Benchmarks?](https://arxiv.org/abs/2610.38788)
- [Google's Multilingual Neural Machine Translation System: Enabling Zero-Shot Translation](https://arxiv.org/abs/1611.04558)
- [Greedy function approximation: A gradient boosting machine.](https://doi.org/10.1214/aos/1013203451)
- [Hierarchical Phrase-Based Translation](https://aclanthology.org/J07-2003/)
- [HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering](https://arxiv.org/abs/1809.09600)
- [Improving Neural Language Models with a Continuous Cache](https://arxiv.org/abs/1612.04426)
- [Improving Neural Machine Translation Models with Monolingual Data](https://arxiv.org/abs/1511.06709)
- [Infini-gram: Scaling Unbounded n-gram Language Models to a Trillion Tokens](https://arxiv.org/abs/2401.17377)
- [Insertion Transformer: Flexible Sequence Generation via Insertion Operations](https://arxiv.org/abs/1902.03249)
- [LaMDA: Language Models for Dialog Applications](https://arxiv.org/abs/2201.08239)
- [Language Models are Multilingual Chain-of-Thought Reasoners](https://arxiv.org/abs/2210.03057)
- [Language-agnostic BERT Sentence Embedding](https://arxiv.org/abs/2007.01852)
- [Latent Dirichlet Allocation](https://jmlr.org/papers/v3/blei03a.html)
- [Learning Passage Impacts for Inverted Indexes](https://arxiv.org/abs/2104.12016)
- [Learning the parts of objects by non-negative matrix factorization](https://doi.org/10.1038/44565)
- [Levenshtein Transformer](https://arxiv.org/abs/1905.11006)
- [LexRank: Graph-based Lexical Centrality as Salience in Text Summarization](https://arxiv.org/abs/1109.2128)
- [Load What You Need: Smaller Versions of Multilingual BERT](https://arxiv.org/abs/2010.05609)
- [MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/abs/2305.07185)
- [MLQA: Evaluating Cross-lingual Extractive Question Answering](https://arxiv.org/abs/1910.07475)
- [MambaByte: Token-free Selective State Space Model](https://arxiv.org/abs/2401.13660)
- [Mask-Predict: Parallel Decoding of Conditional Masked Language Models](https://arxiv.org/abs/1904.09324)
- [Massively Multilingual Sentence Embeddings for Zero-Shot Cross-Lingual Transfer and Beyond](https://arxiv.org/abs/1812.10464)
- [Matching Networks for One Shot Learning](https://arxiv.org/abs/1606.04080)
- [Measuring the Partial-Credit Gap: A Strict Benchmark on Vietnam's 2025 Convex Marking Scheme](https://arxiv.org/abs/2608.18336)
- [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](https://arxiv.org/abs/1703.03400)
- [More Than Words: Compositional Tokenization for Efficient Language Models](https://arxiv.org/abs/2610.05597)
- [Multi-Task Deep Neural Networks for Natural Language Understanding](https://arxiv.org/abs/1901.11504)
- [MultiWOZ -- A Large-Scale Multi-Domain Wizard-of-Oz Dataset for Task-Oriented Dialogue Modelling](https://arxiv.org/abs/1810.00278)
- [Nearest Neighbor Machine Translation](https://arxiv.org/abs/2010.00710)
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- [No Language Left Behind: Scaling Human-Centered Machine Translation](https://arxiv.org/abs/2207.04672)
- [ON THE SPECIFICATION OF TERM VALUES IN AUTOMATIC INDEXING](https://doi.org/10.1108/eb026562)
- [Omnilingual MT: Machine Translation for 1,600 Languages](https://arxiv.org/abs/2603.16309)
- [On First-Order Meta-Learning Algorithms](https://arxiv.org/abs/1803.02999)
- [On the Cross-lingual Transferability of Monolingual Representations](https://arxiv.org/abs/1910.11856)
- [Optimizing Statistical Machine Translation for Text Simplification](https://aclanthology.org/Q16-1029/)
- [Ordered Neurons: Integrating Tree Structures into Recurrent Neural Networks](https://arxiv.org/abs/1810.09536)
- [PEGASUS: Pre-training with Extracted Gap-sentences for Abstractive Summarization](https://arxiv.org/abs/1912.08777)
- [Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization](https://arxiv.org/abs/2508.04796)
- [PhoMT: A High-Quality and Large-Scale Benchmark Dataset for Vietnamese-English Machine Translation](https://arxiv.org/abs/2110.12199)
- [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843)
- [Predicting Pragmatic Reasoning in Language Games](https://doi.org/10.1126/science.1218633)
- [Prototypical Networks for Few-shot Learning](https://arxiv.org/abs/1703.05175)
- [QANet: Combining Local Convolution with Global Self-Attention for Reading Comprehension](https://arxiv.org/abs/1804.09541)
- [Random Forests](https://doi.org/10.1023/A:1010933404324)
- [Reading Wikipedia to Answer Open-Domain Questions](https://arxiv.org/abs/1704.00051)
- [Recurrent Neural Network Grammars](https://arxiv.org/abs/1602.07776)
- [RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space](https://arxiv.org/abs/1902.10197)
- [STACL: Simultaneous Translation with Implicit Anticipation and Controllable Latency using Prefix-to-Prefix Framework](https://arxiv.org/abs/1810.08398)
- [SemEval-2007 Task 10: English Lexical Substitution Task](https://aclanthology.org/S07-1009/)
- [SemEval-2007 Task 15: TempEval Temporal Relation Identification](https://aclanthology.org/S07-1014/)
- [Semantic Role Labeling Via Integer Linear Programming Inference](https://aclanthology.org/C04-1197/)
- [SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing](https://arxiv.org/abs/1808.06226)
- [Snorkel: Rapid Training Data Creation with Weak Supervision](https://arxiv.org/abs/1711.10160)
- [SpaceByte: Towards Deleting Tokenization from Large Language Modeling](https://arxiv.org/abs/2404.14408)
- [Span-based Joint Entity and Relation Extraction with Transformer Pre-training](https://arxiv.org/abs/1909.07755)
- [Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task](https://arxiv.org/abs/1809.08887)
- [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959)
- [SuperBPE: Space Travel for Language Models](https://arxiv.org/abs/2503.13423)
- [Support-vector networks](https://doi.org/10.1007/BF00994018)
- [Teaching Machines to Read and Comprehend](https://arxiv.org/abs/1506.03340)
- [Text Tiling: Segmenting Text into Multi-paragraph Subtopic Passages](https://aclanthology.org/J97-1003/)
- [TextRank: Bringing Order into Text](https://aclanthology.org/W04-3252/)
- [The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants](https://arxiv.org/abs/2308.16884)
- [The Dialect Tax: Dialectal Biases Persist throughout the Language Modeling Pipeline](https://arxiv.org/abs/2608.24952)
- [The Mathematics of Statistical Machine Translation: Parameter Estimation](https://aclanthology.org/J93-2003/)
- [The use of MMR, diversity-based reranking for reordering documents and producing summaries](https://doi.org/10.1145/290941.291025)
- [Top2Vec: Distributed Representations of Topics](https://arxiv.org/abs/2008.09470)
- [TopicGPT: A Prompt-based Topic Modeling Framework](https://arxiv.org/abs/2311.01449)
- [Transformation-Based Error-Driven Learning and Natural Language Processing: A Case Study in Part-of-Speech Tagging](https://aclanthology.org/J95-4004/)
- [Translating Embeddings for Modeling Multi-relational Data](https://papers.nips.cc/paper_files/paper/2013/hash/1cecc7a77928ca8133fa24680a88d2f9-Abstract.html)
- [TyDi QA: A Benchmark for Information-Seeking Question Answering in Typologically Diverse Languages](https://arxiv.org/abs/2003.05002)
- [Unsupervised Data Augmentation for Consistency Training](https://arxiv.org/abs/1904.12848)
- [Unsupervised Multilingual Sentence Boundary Detection](https://aclanthology.org/J06-4003/)
- [VLUE: A New Benchmark and Multi-task Knowledge Transfer Learning for Vietnamese Natural Language Understanding](https://arxiv.org/abs/2403.15882)
- [VN-MTEB: Vietnamese Massive Text Embedding Benchmark](https://arxiv.org/abs/2507.21500)
- [ViT5: Pretrained Text-to-Text Transformer for Vietnamese Language Generation](https://arxiv.org/abs/2205.06457)
- [XCOPA: A Multilingual Dataset for Causal Commonsense Reasoning](https://arxiv.org/abs/2005.00333)
- [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754)
- [XNLI: Evaluating Cross-lingual Sentence Representations](https://arxiv.org/abs/1809.05053)
- [mT5: A massively multilingual pre-trained text-to-text transformer](https://arxiv.org/abs/2010.11934)

</details>
<details><summary><b>Part 2. Sequence models</b> (20)</summary>

- [A Learning Algorithm for Continually Running Fully Recurrent Neural Networks](https://doi.org/10.1162/neco.1989.1.2.270)
- [Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting](https://arxiv.org/abs/1506.04214)
- [Convolutional Sequence to Sequence Learning](https://arxiv.org/abs/1705.03122)
- [Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025)
- [Get To The Point: Summarization with Pointer-Generator Networks](https://arxiv.org/abs/1704.04368)
- [Improved Semantic Representations From Tree-Structured Long Short-Term Memory Networks](https://arxiv.org/abs/1503.00075)
- [Incorporating Copying Mechanism in Sequence-to-Sequence Learning](https://arxiv.org/abs/1603.06393)
- [Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078)
- [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735)
- [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
- [Neural Machine Translation in Linear Time](https://arxiv.org/abs/1610.10099)
- [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063)
- [Pointer Networks](https://arxiv.org/abs/1506.03134)
- [Quasi-Recurrent Neural Networks](https://arxiv.org/abs/1611.01576)
- [Regularizing and Optimizing LSTM Language Models](https://arxiv.org/abs/1708.02182)
- [Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/abs/1506.03099)
- [Self-critical Sequence Training for Image Captioning](https://arxiv.org/abs/1612.00563)
- [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)
- [Zoneout: Regularizing RNNs by Randomly Preserving Hidden Activations](https://arxiv.org/abs/1606.01305)
- [xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517)

</details>
<details><summary><b>Part 3. The Transformer in depth</b> (59)</summary>

- [ALBERT: A Lite BERT for Self-supervised Learning of Language Representations](https://arxiv.org/abs/1909.11942)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension](https://arxiv.org/abs/1910.13461)
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
- [Contextual Position Encoding: Learning to Count What's Important](https://arxiv.org/abs/2405.18719)
- [DeBERTa: Decoding-enhanced BERT with Disentangled Attention](https://arxiv.org/abs/2006.03654)
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [DeepNet: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555)
- [ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators](https://arxiv.org/abs/2003.10555)
- [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)
- [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [Fourier Position Embedding: Enhancing Attention's Periodic Extension for Length Generalization](https://arxiv.org/abs/2412.17739)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)
- [Going deeper with Image Transformers](https://arxiv.org/abs/2103.17239)
- [Hopfield Networks is All You Need](https://arxiv.org/abs/2008.02217)
- [KERPLE: Kernelized Relative Positional Embedding for Length Extrapolation](https://arxiv.org/abs/2205.09921)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Layer Normalization](https://arxiv.org/abs/1607.06450)
- [Learned in Translation: Contextualized Word Vectors](https://arxiv.org/abs/1708.00107)
- [LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753)
- [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://arxiv.org/abs/2002.10957)
- [NeoBERT: A Next-Generation BERT](https://arxiv.org/abs/2502.19587)
- [Neural Networks and the Chomsky Hierarchy](https://arxiv.org/abs/2207.02098)
- [Neural networks and physical systems with emergent collective computational abilities.](https://doi.org/10.1073/pnas.79.8.2554)
- [NoLiMa: Long-Context Evaluation Beyond Literal Matching](https://arxiv.org/abs/2502.05167)
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
- [On the Practical Computational Power of Finite Precision RNNs for Language Recognition](https://arxiv.org/abs/1805.04908)
- [On the Turing Completeness of Modern Neural Network Architectures](https://arxiv.org/abs/1901.03429)
- [PaTH Attention: Position Encoding via Accumulating Householder Transformations](https://arxiv.org/abs/2505.16381)
- [PhoBERT: Pre-trained language models for Vietnamese](https://arxiv.org/abs/2003.00744)
- [Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245)
- [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191)
- [ReZero is All You Need: Fast Convergence at Large Depth](https://arxiv.org/abs/2003.04887)
- [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [Searching for Activation Functions](https://arxiv.org/abs/1710.05941)
- [Self-Attention with Relative Position Representations](https://arxiv.org/abs/1803.02155)
- [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](https://arxiv.org/abs/2412.13663)
- [SpanBERT: Improving Pre-training by Representing and Predicting Spans](https://arxiv.org/abs/1907.10529)
- [The Expressive Power of Transformers with Chain of Thought](https://arxiv.org/abs/2310.07923)
- [The Impact of Positional Encoding on Length Generalization in Transformers](https://arxiv.org/abs/2305.19466)
- [The Parallelism Tradeoff: Limitations of Log-Precision Transformers](https://arxiv.org/abs/2207.00729)
- [Theoretical Limitations of Self-Attention in Neural Sequence Models](https://arxiv.org/abs/1906.06755)
- [Thinking Like Transformers](https://arxiv.org/abs/2106.06981)
- [TinyBERT: Distilling BERT for Natural Language Understanding](https://arxiv.org/abs/1909.10351)
- [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)
- [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860)
- [Transformers are Inherently Succinct](https://arxiv.org/abs/2510.19315)
- [Transformers without Normalization](https://arxiv.org/abs/2503.10622)
- [UL2: Unifying Language Learning Paradigms](https://arxiv.org/abs/2205.05131)
- [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146)
- [Unsupervised Cross-lingual Representation Learning at Scale](https://arxiv.org/abs/1911.02116)
- [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859)
- [XLNet: Generalized Autoregressive Pretraining for Language Understanding](https://arxiv.org/abs/1906.08237)
- [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)
- [mmBERT: A Modern Multilingual Encoder with Annealed Language Learning](https://arxiv.org/abs/2509.06888)

</details>
<details><summary><b>Part 4. Modern architectures</b> (175)</summary>

- [$π_0$: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164)
- [A decoder-only foundation model for time-series forecasting](https://arxiv.org/abs/2310.10688)
- [Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations](https://arxiv.org/abs/2402.17152)
- [Adapting Language Models to Compress Contexts](https://arxiv.org/abs/2305.14788)
- [Adaptive Computation Time for Recurrent Neural Networks](https://arxiv.org/abs/1603.08983)
- [Adaptive Mixtures of Local Experts](https://doi.org/10.1162/neco.1991.3.1.79)
- [AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131)
- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
- [Attamba: Attending To Multi-Token States](https://arxiv.org/abs/2411.17685)
- [Attention Residuals](https://arxiv.org/abs/2603.15031)
- [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)
- [Average-Case Lower Bounds For Sparse-Attention LLMs (Or: Why Open-Source LLMs Are Falling Behind?)](https://arxiv.org/abs/2611.39147)
- [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597)
- [Big Bird: Transformers for Longer Sequences](https://arxiv.org/abs/2007.14062)
- [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573)
- [Block-Recurrent Transformers](https://arxiv.org/abs/2203.07852)
- [CHiME-6 Challenge:Tackling Multispeaker Speech Recognition for Unsegmented Recordings](https://arxiv.org/abs/2004.09249)
- [Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/abs/2405.09818)
- [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815)
- [CodeT: Code Generation with Generated Tests](https://arxiv.org/abs/2207.10397)
- [Competition-Level Code Generation with AlphaCode](https://arxiv.org/abs/2203.07814)
- [Compressive Transformers for Long-Range Sequence Modelling](https://arxiv.org/abs/1911.05507)
- [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372)
- [Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech](https://arxiv.org/abs/2106.06103)
- [Confident Adaptive Language Modeling](https://arxiv.org/abs/2207.07061)
- [Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100)
- [DART: Decoded Attention over Recurrent States for Efficient Long-Context Sequence Modeling](https://arxiv.org/abs/2608.02032)
- [Deep Delta Learning](https://arxiv.org/abs/2601.00417)
- [Deep Equilibrium Models](https://arxiv.org/abs/1909.01377)
- [Deep context: end-to-end contextual speech recognition](https://arxiv.org/abs/1808.02480)
- [DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via Reinforcement Learning for Subgoal Decomposition](https://arxiv.org/abs/2504.21801)
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)
- [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)
- [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)
- [DeepStack: Deeply Stacking Visual Tokens is Surprisingly Simple and Effective for LMMs](https://arxiv.org/abs/2406.04334)
- [Delta Attention Residuals](https://arxiv.org/abs/2605.18855)
- [DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products](https://arxiv.org/abs/2502.10297)
- [Differential Transformer](https://arxiv.org/abs/2410.05258)
- [Diffusion-LM Improves Controllable Text Generation](https://arxiv.org/abs/2205.14217)
- [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834)
- [Distilling to Hybrid Attention Models via KL-Guided Layer Selection](https://arxiv.org/abs/2512.20569)
- [Don't Read Everything: A Curvature-Conditioned Query for Linear Attention](https://arxiv.org/abs/2606.01294)
- [Dream 7B: Diffusion Large Language Models](https://arxiv.org/abs/2508.15487)
- [DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads](https://arxiv.org/abs/2410.10819)
- [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)
- [Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396)
- [Elastic Attention: Test-time Adaptive Sparsity Ratios for Efficient Transformers](https://arxiv.org/abs/2601.17367)
- [End-To-End Memory Networks](https://arxiv.org/abs/1503.08895)
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
- [F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching](https://arxiv.org/abs/2410.06885)
- [Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance](https://arxiv.org/abs/2507.22448)
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)
- [Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding](https://arxiv.org/abs/2505.22618)
- [Fixup Initialization: Residual Learning Without Normalization](https://arxiv.org/abs/1901.09321)
- [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)
- [Forgetting Transformer: Softmax Attention with a Forget Gate](https://arxiv.org/abs/2503.02130)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)
- [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/abs/2505.06708)
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)
- [Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](https://arxiv.org/abs/2605.22791)
- [Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509)
- [Genie: Generative Interactive Environments](https://arxiv.org/abs/2402.15391)
- [Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models](https://arxiv.org/abs/2402.19427)
- [HashAttention: Semantic Sparsity for Faster Inference](https://arxiv.org/abs/2412.14468)
- [HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis](https://arxiv.org/abs/2010.05646)
- [HiPPO: Recurrent Memory with Optimal Polynomial Projections](https://arxiv.org/abs/2008.07669)
- [Hierarchically Gated Recurrent Neural Network for Sequence Modeling](https://arxiv.org/abs/2311.04823)
- [High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438)
- [HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units](https://arxiv.org/abs/2106.07447)
- [Hungry Hungry Hippos: Towards Language Modeling with State Space Models](https://arxiv.org/abs/2212.14052)
- [HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing](https://arxiv.org/abs/2609.26368)
- [HySparse: A Hybrid Sparse Attention Architecture with Oracle Token Selection and KV Cache Sharing](https://arxiv.org/abs/2602.03560)
- [HydraHead: From Head-Level Functional Heterogeneity to Specialized Attention Hybridization](https://arxiv.org/abs/2606.20097)
- [Hyena Hierarchy: Towards Larger Convolutional Language Models](https://arxiv.org/abs/2302.10866)
- [Hymba: A Hybrid-head Architecture for Small Language Models](https://arxiv.org/abs/2411.13676)
- [Hyper-Connections](https://arxiv.org/abs/2409.19606)
- [Improving Transformer Optimization Through Better Initialization](https://proceedings.mlr.press/v119/huang20f.html)
- [IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse](https://arxiv.org/abs/2603.12201)
- [InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory](https://arxiv.org/abs/2402.04617)
- [Introspective Diffusion Language Models](https://arxiv.org/abs/2604.11035)
- [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887)
- [Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search](https://arxiv.org/abs/2508.15884)
- [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)
- [LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression](https://arxiv.org/abs/2403.12968)
- [LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models](https://arxiv.org/abs/2310.05736)
- [Landmark Attention: Random-Access Infinite Context Length for Transformers](https://arxiv.org/abs/2305.16300)
- [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992)
- [LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding](https://arxiv.org/abs/2404.16710)
- [LeanDojo: Theorem Proving with Retrieval-Augmented Language Models](https://arxiv.org/abs/2306.15626)
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [Learning to (Learn at Test Time): RNNs with Expressive Hidden States](https://arxiv.org/abs/2407.04620)
- [Learning to Compress Prompts with Gist Tokens](https://arxiv.org/abs/2304.08467)
- [Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention](https://arxiv.org/abs/2404.07143)
- [LightTransfer: Your Long-Context LLM is Secretly a Hybrid Model with Effortless Adaptation](https://arxiv.org/abs/2410.13846)
- [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174)
- [Linformer: Self-Attention with Linear Complexity](https://arxiv.org/abs/2006.04768)
- [LoLA: Low-Rank Linear Attention With Sparse Caching](https://arxiv.org/abs/2505.23666)
- [LoLCATs: On Low-Rank Linearizing of Large Language Models](https://arxiv.org/abs/2410.10254)
- [Log-Linear Attention](https://arxiv.org/abs/2506.04761)
- [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150)
- [Mamba-3: Improved Sequence Modeling using State Space Principles](https://arxiv.org/abs/2603.15569)
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
- [Memory Networks](https://arxiv.org/abs/1410.3916)
- [Mercury: Ultra-Fast Language Models Based on Diffusion](https://arxiv.org/abs/2506.17298)
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088)
- [Mixture-of-Depths: Dynamically allocating compute in transformer-based language models](https://arxiv.org/abs/2404.02258)
- [Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368)
- [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://arxiv.org/abs/2507.10524)
- [MoBA: Mixture of Block Attention for Long-Context LLMs](https://arxiv.org/abs/2502.13189)
- [MolmoPoint: Better Pointing for VLMs with Grounding Tokens](https://arxiv.org/abs/2603.28069)
- [Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037)
- [Multimodal Chain-of-Thought Reasoning in Language Models](https://arxiv.org/abs/2302.00923)
- [MuonSSM: Orthogonalizing State Space Models for Sequence Modeling](https://arxiv.org/abs/2606.30461)
- [Native Hybrid Attention for Efficient Sequence Modeling](https://arxiv.org/abs/2510.07019)
- [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)
- [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions](https://arxiv.org/abs/1712.05884)
- [Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers](https://arxiv.org/abs/2301.02111)
- [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937)
- [Neural Module Networks](https://arxiv.org/abs/1511.02799)
- [Neural Turing Machines](https://arxiv.org/abs/1410.5401)
- [On the Parameterization and Initialization of Diagonal State Space Models](https://arxiv.org/abs/2206.11893)
- [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246)
- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
- [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484)
- [Priming: Hybrid State Space Models From Pre-trained Transformers](https://arxiv.org/abs/2605.08301)
- [PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling](https://arxiv.org/abs/2406.02069)
- [Qwen3-TTS Technical Report](https://arxiv.org/abs/2601.15621)
- [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)
- [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048)
- [Reasoning with Latent Thoughts: On the Power of Looped Transformers](https://arxiv.org/abs/2502.17416)
- [Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065)
- [Recurrent Memory Transformer](https://arxiv.org/abs/2207.06881)
- [Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981)
- [Reformer: The Efficient Transformer](https://arxiv.org/abs/2001.04451)
- [Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621)
- [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794)
- [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356)
- [SSD-LM: Semi-autoregressive Simplex-based Diffusion Language Model for Text Generation and Modular Control](https://arxiv.org/abs/2210.17432)
- [STILL: Selecting Tokens for Intra-Layer Hybrid Attention to Linearize LLMs](https://arxiv.org/abs/2602.02180)
- [Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling](https://arxiv.org/abs/2406.07522)
- [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741)
- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)
- [SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs](https://arxiv.org/abs/2410.13276)
- [Sequence Transduction with Recurrent Neural Networks](https://arxiv.org/abs/1211.3711)
- [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)
- [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524)
- [Simplified State Space Layers for Sequence Modeling](https://arxiv.org/abs/2208.04933)
- [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329)
- [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469)
- [Softmax Linear Attention: Reclaiming Global Competition](https://arxiv.org/abs/2602.01744)
- [Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints](https://arxiv.org/abs/2212.05055)
- [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006)
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
- [TAPAS: Weakly Supervised Table Parsing via Pre-training](https://arxiv.org/abs/2004.02349)
- [TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second](https://arxiv.org/abs/2207.01848)
- [Talking-Heads Attention](https://arxiv.org/abs/2003.02436)
- [The Cost of Sounding Different: Accent Bias in Audio Language Models](https://arxiv.org/abs/2612.35377)
- [The Evolution of Attention in Large Language Models: Mechanisms, Trade-offs, and Emerging Trends](https://arxiv.org/abs/2609.39661)
- [The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models](https://arxiv.org/abs/2601.15165)
- [The Spike, the Sparse and the Sink: Anatomy of Massive Activations and Attention Sinks](https://arxiv.org/abs/2603.05498)
- [TidalDecode: Fast and Accurate LLM Decoding with Position Persistent Sparse Attention](https://arxiv.org/abs/2410.05076)
- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)
- [TransMLA: Multi-Head Latent Attention Is All You Need](https://arxiv.org/abs/2502.07864)
- [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)
- [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060)
- [Universal Transformers](https://arxiv.org/abs/1807.03819)
- [Vision-Language-Action Models: A Life-Cycle Survey of Design, Training and Deployment](https://arxiv.org/abs/2611.18372)
- [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)
- [WaveNet: A Generative Model for Raw Audio](https://arxiv.org/abs/1609.03499)
- [Zamba: A Compact 7B SSM Hybrid Model](https://arxiv.org/abs/2405.16712)
- [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)
- [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477)

</details>
<details><summary><b>Part 5. Training LLMs</b> (191)</summary>

- [A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036)
- [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732)
- [A Survey of On-Policy Distillation for Large Language Models](https://arxiv.org/abs/2604.00626)
- [A Survey on Latent Reasoning](https://arxiv.org/abs/2507.06203)
- [AI Control: Improving Safety Despite Intentional Subversion](https://arxiv.org/abs/2312.06942)
- [AI Sandbagging: Language Models can Strategically Underperform on Evaluations](https://arxiv.org/abs/2406.07358)
- [AI safety via debate](https://arxiv.org/abs/1805.00899)
- [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512)
- [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004)
- [Asynchronous Methods for Deep Reinforcement Learning](https://arxiv.org/abs/1602.01783)
- [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)
- [BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models](https://arxiv.org/abs/2106.10199)
- [CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data](https://arxiv.org/abs/1911.00359)
- [Cartridges: Lightweight and general-purpose long context representations via self-study](https://arxiv.org/abs/2506.06266)
- [Chain of Draft: Thinking Faster by Writing Less](https://arxiv.org/abs/2502.18600)
- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)
- [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102)
- [Compacter: Efficient Low-Rank Hypercomplex Adapter Layers](https://arxiv.org/abs/2106.04647)
- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)
- [Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine Translation](https://arxiv.org/abs/2401.08417)
- [Counterfactual Constraint-Conditioned On-Policy Distillation for Multi-Constraint Instruction Following](https://arxiv.org/abs/2609.27421)
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)
- [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794)
- [DeLoRA: Decoupling Angles and Strength in Low-rank Adaptation](https://arxiv.org/abs/2503.18225)
- [Debating with More Persuasive LLMs Leads to More Truthful Answers](https://arxiv.org/abs/2402.06782)
- [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)
- [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)
- [DiLoCo: Distributed Low-Communication Training of Language Models](https://arxiv.org/abs/2311.08105)
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)
- [DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108)
- [Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes](https://arxiv.org/abs/2305.02301)
- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [Do Latent Tokens Think? A Causal and Adversarial Analysis of Chain-of-Continuous-Thought](https://arxiv.org/abs/2512.21711)
- [Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs](https://arxiv.org/abs/2412.21187)
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353)
- [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2305.10429)
- [Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research](https://arxiv.org/abs/2402.00159)
- [ECHO: Terminal Agents Learn World Models for Free](https://arxiv.org/abs/2605.24517)
- [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089)
- [Efficient Pre-Training with Token Superposition](https://arxiv.org/abs/2605.06546)
- [Efficient Training of Language Models to Fill in the Middle](https://arxiv.org/abs/2207.14255)
- [Emergent Abilities of Large Language Models](https://arxiv.org/abs/2206.07682)
- [Evolution Strategies as a Scalable Alternative to Reinforcement Learning](https://arxiv.org/abs/1703.03864)
- [Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning](https://arxiv.org/abs/2509.24372)
- [Evolutionary Optimization of Model Merging Recipes](https://arxiv.org/abs/2403.13187)
- [Exploring Sparsity for Parameter Efficient Fine Tuning Using Wavelets for Vision](https://arxiv.org/abs/2505.12532)
- [FedPara: Low-Rank Hadamard Product for Communication-Efficient Federated Learning](https://arxiv.org/abs/2108.06098)
- [Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning](https://arxiv.org/abs/2205.05638)
- [FineWeb2: One Pipeline to Scale Them All -- Adapting Pre-Training Data Processing to Every Language](https://arxiv.org/abs/2506.20920)
- [Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652)
- [From SWE-ZERO to SWE-HERO: Execution-free to Execution-based Fine-tuning for Software Engineering Agents](https://arxiv.org/abs/2604.01496)
- [FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance](https://arxiv.org/abs/2305.05176)
- [Functionality-Oriented LLM Merging on the Fisher--Rao Manifold](https://arxiv.org/abs/2603.04972)
- [GPT Understands, Too](https://arxiv.org/abs/2103.10385)
- [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965)
- [GVPO: Group Variance Policy Optimization for Large Language Model Post-Training](https://arxiv.org/abs/2504.19599)
- [GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection](https://arxiv.org/abs/2403.03507)
- [Git Re-Basin: Merging Models modulo Permutation Symmetries](https://arxiv.org/abs/2209.04836)
- [GraLoRA: Granular Low-Rank Adaptation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2505.20355)
- [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)
- [HelpSteer2: Open-source dataset for training top-performing reward models](https://arxiv.org/abs/2406.08673)
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
- [How Can We Synthesize High-Quality Pretraining Data? A Systematic Study of Prompt Design, Generator Model, and Source Data](https://arxiv.org/abs/2604.13977)
- [IsoCompute Playbook: Optimally Scaling Sampling Compute for LLM RL](https://arxiv.org/abs/2603.12151)
- [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306)
- [L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning](https://arxiv.org/abs/2503.04697)
- [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206)
- [LISA: Layerwise Importance Sampling for Memory-Efficient Large Language Model Fine-Tuning](https://arxiv.org/abs/2403.17919)
- [LLM-Blender: Ensembling Large Language Models with Pairwise Ranking and Generative Fusion](https://arxiv.org/abs/2306.02561)
- [Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting](https://arxiv.org/abs/2305.04388)
- [Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch](https://arxiv.org/abs/2311.03099)
- [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916)
- [Learning to Reason in 13 Parameters](https://arxiv.org/abs/2602.04118)
- [Let's Sample Step by Step: Adaptive-Consistency for Efficient Reasoning and Coding with LLMs](https://arxiv.org/abs/2305.11860)
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)
- [LoRA-XS: Low-Rank Adaptation with Extremely Small Number of Parameters](https://arxiv.org/abs/2405.17604)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models](https://arxiv.org/abs/2310.08659)
- [Low-Rank Interconnected Adaptation across Layers](https://arxiv.org/abs/2407.09946)
- [MEMENTO: Teaching LLMs to Manage Their Own Context](https://arxiv.org/abs/2604.09852)
- [Mass-Editing Memory in a Transformer](https://arxiv.org/abs/2210.07229)
- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)
- [Merging Models with Fisher-Weighted Averaging](https://arxiv.org/abs/2111.09832)
- [Message Passing Enables Efficient Reasoning](https://arxiv.org/abs/2607.01077)
- [MiLoRA: Harnessing Minor Singular Components for Parameter-Efficient LLM Finetuning](https://arxiv.org/abs/2406.09044)
- [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)
- [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)
- [Mixed Precision Training](https://arxiv.org/abs/1710.03740)
- [Mixture-of-Agents Enhances Large Language Model Capabilities](https://arxiv.org/abs/2406.04692)
- [Model Stock: All we need is just a few fine-tuned models](https://arxiv.org/abs/2403.19522)
- [Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time](https://arxiv.org/abs/2203.05482)
- [Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation](https://arxiv.org/abs/2503.11926)
- [NEFTune: Noisy Embeddings Improve Instruction Finetuning](https://arxiv.org/abs/2310.05914)
- [Navigating Text-To-Image Customization: From LyCORIS Fine-Tuning to Model Evaluation](https://arxiv.org/abs/2309.14859)
- [Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning](https://arxiv.org/abs/2404.05868)
- [Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset](https://arxiv.org/abs/2412.02595)
- [Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models](https://arxiv.org/abs/2512.13607)
- [Neologism Learning for Controllability and Self-Verbalization](https://arxiv.org/abs/2510.08506)
- [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691)
- [On the Position Bias of On-Policy Distillation](https://arxiv.org/abs/2606.22600)
- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)
- [OpenAssistant Conversations -- Democratizing Large Language Model Alignment](https://arxiv.org/abs/2304.07327)
- [OpenThoughts: Data Recipes for Reasoning Models](https://arxiv.org/abs/2506.04178)
- [OptiMer: Optimal Distribution Vector Merging Is Better than Data Mixing for Continual Pre-Training](https://arxiv.org/abs/2603.28858)
- [Orthogonal Subspace Learning for Language Model Continual Learning](https://arxiv.org/abs/2310.14152)
- [Overcoming Forgetting in LLM Fine-Tuning with Evolution Strategies](https://arxiv.org/abs/2605.30148)
- [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796)
- [Parameter-Efficient Fine-Tuning via Circular Convolution](https://arxiv.org/abs/2407.19342)
- [Parameter-Efficient Fine-Tuning with Discrete Fourier Transform](https://arxiv.org/abs/2405.03003)
- [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751)
- [PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models](https://arxiv.org/abs/2404.02948)
- [PipeDream: Fast and Efficient Pipeline Parallel DNN Training](https://arxiv.org/abs/1806.03377)
- [Policy and World Modeling Co-Training for Language Agents](https://arxiv.org/abs/2606.02388)
- [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190)
- [Prover-Verifier Games improve legibility of LLM outputs](https://arxiv.org/abs/2407.13692)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking](https://arxiv.org/abs/2403.09629)
- [RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback](https://arxiv.org/abs/2309.00267)
- [RRHF: Rank Responses to Align Language Models with Human Feedback without tears](https://arxiv.org/abs/2304.05302)
- [RandLoRA: Full-rank parameter-efficient fine-tuning of large models](https://arxiv.org/abs/2502.00987)
- [ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models](https://arxiv.org/abs/2310.10505)
- [RedPajama: an Open Dataset for Training Large Language Models](https://arxiv.org/abs/2411.12372)
- [RegMix: Data Mixture as Regression for Language Model Pre-training](https://arxiv.org/abs/2407.01492)
- [Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802)
- [Repetition over Diversity: High-Signal Data Filtering for Sample-Efficient German Language Modeling](https://arxiv.org/abs/2604.28075)
- [Rethinking Entropy Interventions in RLVR: An Entropy Change Perspective](https://arxiv.org/abs/2510.10150)
- [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)
- [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665)
- [Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains](https://arxiv.org/abs/2507.17746)
- [SLiC-HF: Sequence Likelihood Calibration with Human Feedback](https://arxiv.org/abs/2305.10425)
- [STaR: Bootstrapping Reasoning With Reasoning](https://arxiv.org/abs/2203.14465)
- [SWE-smith: Scaling Data for Software Engineering Agents](https://arxiv.org/abs/2504.21798)
- [Safety Cases: How to Justify the Safety of Advanced AI Systems](https://arxiv.org/abs/2403.10462)
- [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)
- [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)
- [Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897)
- [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560)
- [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651)
- [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020)
- [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)
- [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734)
- [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474)
- [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696)
- [Sparse High Rank Adapters](https://arxiv.org/abs/2406.13175)
- [Step-DPO: Step-wise Preference Optimization for Long-chain Reasoning of LLMs](https://arxiv.org/abs/2406.18629)
- [Super-Tuning: From Activation-Aware Pruning to Sparse Fine-Tuning](https://arxiv.org/abs/2607.09287)
- [TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/abs/2306.01708)
- [TOFU: A Task of Fictitious Unlearning for LLMs](https://arxiv.org/abs/2401.06121)
- [Text-to-LoRA: Instant Transformer Adaption](https://arxiv.org/abs/2506.06105)
- [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644)
- [The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786)
- [The Common Pile v0.1: An 8TB Dataset of Public Domain and Openly Licensed Text](https://arxiv.org/abs/2506.05209)
- [The Curse of Recursion: Training on Generated Data Makes Models Forget](https://arxiv.org/abs/2305.17493)
- [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557)
- [The Landscape of Agentic Reinforcement Learning for LLMs: A Survey](https://arxiv.org/abs/2509.02547)
- [The Obfuscation Atlas: Mapping Where Honesty Emerges in RLVR with Deception Probes](https://arxiv.org/abs/2602.15515)
- [The Pile: An 800GB Dataset of Diverse Text for Language Modeling](https://arxiv.org/abs/2101.00027)
- [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691)
- [The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data, and Web Data Only](https://arxiv.org/abs/2306.01116)
- [The Stack: 3 TB of permissively licensed source code](https://arxiv.org/abs/2211.15533)
- [The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning](https://arxiv.org/abs/2403.03218)
- [Think before you speak: Training Language Models With Pause Tokens](https://arxiv.org/abs/2310.02226)
- [Three Types of Cost-Aware LLM Routing](https://arxiv.org/abs/2612.07500)
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)
- [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769)
- [Training Software Engineering Agents and Verifiers with SWE-Gym](https://arxiv.org/abs/2412.21139)
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)
- [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601)
- [Tulu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124)
- [Tuning LayerNorm in Attention: Towards Efficient Multi-Modal LLM Finetuning](https://arxiv.org/abs/2312.11420)
- [UltraFeedback: Boosting Language Models with Scaled AI Feedback](https://arxiv.org/abs/2310.01377)
- [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)
- [UniMax: Fairer and more Effective Language Sampling for Large-Scale Multilingual Pretraining](https://arxiv.org/abs/2304.09151)
- [V-STaR: Training Verifiers for Self-Taught Reasoners](https://arxiv.org/abs/2402.06457)
- [VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks](https://arxiv.org/abs/2504.05118)
- [VB-LoRA: Extreme Parameter Efficient Fine-Tuning with Vector Banks](https://arxiv.org/abs/2405.15179)
- [VinePPO: Refining Credit Assignment in RL Training of LLMs](https://arxiv.org/abs/2410.01679)
- [Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision](https://arxiv.org/abs/2312.09390)
- [Why LLM Routing Is Hard](https://arxiv.org/abs/2612.26120)
- [WildChat: 1M ChatGPT Interaction Logs in the Wild](https://arxiv.org/abs/2405.01470)
- [X-LoRA: Mixture of Low-Rank Adapter Experts, a Flexible Framework for Large Language Models with Applications in Protein Mechanics and Molecular Design](https://arxiv.org/abs/2402.07148)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393)

</details>
<details><summary><b>Part 6. Generation and inference</b> (62)</summary>

- [A Contrastive Framework for Neural Text Generation](https://arxiv.org/abs/2202.06417)
- [A Simple and Effective Pruning Approach for Large Language Models](https://arxiv.org/abs/2306.11695)
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
- [Accelerating Constrained Decoding with Token Space Compression](https://arxiv.org/abs/2605.29986)
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
- [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://arxiv.org/abs/2402.02057)
- [CTRL: A Conditional Transformer Language Model for Controllable Generation](https://arxiv.org/abs/1909.05858)
- [Callo: Serving Cache-Miss Requests with Speculative Decoding on Invalidated KV under Prefill-Decode Disaggregation](https://arxiv.org/abs/2611.18459)
- [Contrastive Decoding: Open-ended Text Generation as Optimization](https://arxiv.org/abs/2210.15097)
- [DFlare: Scaling Up Draft Capacity for Block Diffusion Speculative Decoding](https://arxiv.org/abs/2606.02091)
- [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)
- [Diverse Beam Search: Decoding Diverse Solutions from Neural Sequence Models](https://arxiv.org/abs/1610.02424)
- [DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models](https://arxiv.org/abs/2309.03883)
- [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840)
- [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)
- [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [Extreme Compression of Large Language Models via Additive Quantization](https://arxiv.org/abs/2401.06118)
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- [H$_2$O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models](https://arxiv.org/abs/2306.14048)
- [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833)
- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)
- [LLM-Pruner: On the Structural Pruning of Large Language Models](https://arxiv.org/abs/2305.11627)
- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)
- [Leyline: KV Cache Directives for Agentic Inference](https://arxiv.org/abs/2606.01065)
- [Locally Typical Sampling](https://arxiv.org/abs/2202.00666)
- [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)
- [Mirostat: A Neural Text Decoding Algorithm that Directly Controls Perplexity](https://arxiv.org/abs/2007.14966)
- [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079)
- [Movement Pruning: Adaptive Sparsity by Fine-Tuning](https://arxiv.org/abs/2005.07683)
- [Neural Text Generation with Unlikelihood Training](https://arxiv.org/abs/1908.04319)
- [OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models](https://arxiv.org/abs/2308.13137)
- [Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs](https://arxiv.org/abs/2309.05516)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Pushing the Limits of Large Language Model Quantization via the Linearity Theorem](https://arxiv.org/abs/2411.17525)
- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](https://arxiv.org/abs/2402.04396)
- [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://arxiv.org/abs/2404.00456)
- [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785)
- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)
- [Sequential Monte Carlo Steering of Large Language Models using Probabilistic Programs](https://arxiv.org/abs/2306.03081)
- [Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding](https://arxiv.org/abs/2402.12374)
- [ShortGPT: Layers in Large Language Models are More Redundant Than You Expect](https://arxiv.org/abs/2403.03853)
- [SliceGPT: Compress Large Language Models by Deleting Rows and Columns](https://arxiv.org/abs/2401.15024)
- [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)
- [SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression](https://arxiv.org/abs/2306.03078)
- [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774)
- [SpinQuant: LLM quantization with learned rotations](https://arxiv.org/abs/2405.16406)
- [SqueezeLLM: Dense-and-Sparse Quantization](https://arxiv.org/abs/2306.07629)
- [Stay on topic with Classifier-Free Guidance](https://arxiv.org/abs/2306.17806)
- [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](https://arxiv.org/abs/2411.04975)
- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310)
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)
- [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764)
- [The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks](https://arxiv.org/abs/1803.03635)
- [Top-$nσ$: Not All Logits Are You Need](https://arxiv.org/abs/2411.07641)
- [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874)
- [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082)
- [VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2409.17066)
- [XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/abs/2411.15100)

</details>
<details><summary><b>Part 7. Retrieval, RAG and agents</b> (124)</summary>

- [A Deep Relevance Matching Model for Ad-hoc Retrieval](https://arxiv.org/abs/1711.08611)
- [A Survey of Multimodal Retrieval-Augmented Generation](https://arxiv.org/abs/2504.08748)
- [ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data](https://arxiv.org/abs/2403.04871)
- [ART: Automatic multi-step reasoning and tool-use for large language models](https://arxiv.org/abs/2303.09014)
- [Accelerating Large-Scale Inference with Anisotropic Vector Quantization](https://arxiv.org/abs/1908.10396)
- [Active Prompting with Chain-of-Thought for Large Language Models](https://arxiv.org/abs/2302.12246)
- [Active Retrieval Augmented Generation](https://arxiv.org/abs/2305.06983)
- [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity](https://arxiv.org/abs/2403.14403)
- [Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval](https://arxiv.org/abs/2007.00808)
- [Atlas: Few-shot Learning with Retrieval Augmented Language Models](https://arxiv.org/abs/2208.03299)
- [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](https://arxiv.org/abs/2308.08155)
- [AutoPrompt: Eliciting Knowledge from Language Models with Automatically Generated Prompts](https://arxiv.org/abs/2010.15980)
- [Automated Design of Agentic Systems](https://arxiv.org/abs/2408.08435)
- [Automatic Chain of Thought Prompting in Large Language Models](https://arxiv.org/abs/2210.03493)
- [Batch Prompting: Efficient Inference with Large Language Model APIs](https://arxiv.org/abs/2301.08721)
- [Better RAG using Relevant Information Gain](https://arxiv.org/abs/2407.12101)
- [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734)
- [Calibrate Before Use: Improving Few-Shot Performance of Language Models](https://arxiv.org/abs/2102.09690)
- [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832)
- [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://arxiv.org/abs/2112.01488)
- [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449)
- [Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884)
- [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714)
- [Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954)
- [Decomposed Prompting: A Modular Approach for Solving Complex Tasks](https://arxiv.org/abs/2210.02406)
- [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)
- [Dense X Retrieval: What Retrieval Granularity Should We Use?](https://arxiv.org/abs/2312.06648)
- [Document Expansion by Query Prediction](https://arxiv.org/abs/1904.08375)
- [Document Ranking with a Pretrained Sequence-to-Sequence Model](https://arxiv.org/abs/2003.06713)
- [Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks](https://arxiv.org/abs/2412.15605)
- [Efficient Inverted Indexes for Approximate Retrieval over Learned Sparse Representations](https://arxiv.org/abs/2404.18812)
- [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320)
- [Efficiently Teaching an Effective Dense Retriever with Balanced Topic Aware Sampling](https://arxiv.org/abs/2104.06967)
- [End-to-End Neural Ad-hoc Ranking with Kernel Pooling](https://arxiv.org/abs/1706.06613)
- [Evaluating Very Long-Term Conversational Memory of LLM Agents](https://arxiv.org/abs/2402.17753)
- [Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030)
- [Fast Approximate Nearest Neighbor Search With The Navigating Spreading-out Graph](https://arxiv.org/abs/1707.00143)
- [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130)
- [From Louvain to Leiden: guaranteeing well-connected communities](https://arxiv.org/abs/1810.08473)
- [From Sparse to Dense: GPT-4 Summarization with Chain of Density Prompting](https://arxiv.org/abs/2309.04269)
- [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457)
- [Generalization through Memorization: Nearest Neighbor Language Models](https://arxiv.org/abs/1911.00172)
- [Generated Knowledge Prompting for Commonsense Reasoning](https://arxiv.org/abs/2110.08387)
- [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)
- [Guiding Large Language Models via Directional Stimulus Prompting](https://arxiv.org/abs/2302.11520)
- [Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents](https://arxiv.org/abs/2608.15008)
- [HarnessForge: Joint Harness and Policy Evolution for Adaptive Agent Systems](https://arxiv.org/abs/2606.01779)
- [Hierarchical Self-Improvement: A Framework for Task-Specific Evolvable Agent Harnesses](https://arxiv.org/abs/2608.08466)
- [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831)
- [HyLaT: Efficient Multi-Agent Communication via Hybrid Latent-Text Protocol](https://arxiv.org/abs/2605.25421)
- [Improving Text Embeddings with Large Language Models](https://arxiv.org/abs/2401.00368)
- [Improving language models by retrieving from trillions of tokens](https://arxiv.org/abs/2112.04426)
- [In-Place Feedback: Reliable Refinement for Multi-Turn Expert-LLM Collaboration](https://arxiv.org/abs/2510.00777)
- [Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](https://arxiv.org/abs/2212.10509)
- [Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents](https://arxiv.org/abs/2304.09542)
- [LLM$\times$MapReduce: Simplified Long-Sequence Processing using Large Language Models](https://arxiv.org/abs/2410.09342)
- [LLMs Get Lost In Multi-Turn Conversation](https://arxiv.org/abs/2505.06120)
- [Language Agent Tree Search Unifies Reasoning Acting and Planning in Language Models](https://arxiv.org/abs/2310.04406)
- [Large Language Models Are Human-Level Prompt Engineers](https://arxiv.org/abs/2211.01910)
- [Large Language Models Can Be Easily Distracted by Irrelevant Context](https://arxiv.org/abs/2302.00093)
- [Large Language Models as Analogical Reasoners](https://arxiv.org/abs/2310.01714)
- [Large Language Models as Optimizers](https://arxiv.org/abs/2309.03409)
- [Larger language models do in-context learning differently](https://arxiv.org/abs/2303.03846)
- [Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models](https://arxiv.org/abs/2409.04701)
- [Least-to-Most Prompting Enables Complex Reasoning in Large Language Models](https://arxiv.org/abs/2205.10625)
- [Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering](https://arxiv.org/abs/2007.01282)
- [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779)
- [LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](https://arxiv.org/abs/2410.10813)
- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)
- [M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation](https://arxiv.org/abs/2402.03216)
- [MUVERA: Multi-Vector Retrieval via Fixed Dimensional Encodings](https://arxiv.org/abs/2405.19504)
- [Many-Shot In-Context Learning](https://arxiv.org/abs/2404.11018)
- [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147)
- [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413)
- [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)
- [MemoRAG: Boosting Long Context Processing with Global Memory-Enhanced Retrieval Augmentation](https://arxiv.org/abs/2409.05591)
- [Meta Prompting for AI Systems](https://arxiv.org/abs/2311.11482)
- [On the Theoretical Limitations of Embedding-Based Retrieval](https://arxiv.org/abs/2508.21038)
- [One Embedder, Any Task: Instruction-Finetuned Text Embeddings](https://arxiv.org/abs/2212.09741)
- [PAL: Program-aided Language Models](https://arxiv.org/abs/2211.10435)
- [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)
- [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496)
- [Product Quantization for Nearest Neighbor Search](https://doi.org/10.1109/TPAMI.2010.57)
- [Promptagator: Few-shot Dense Retrieval From 8 Examples](https://arxiv.org/abs/2209.11755)
- [Promptbreeder: Self-Referential Self-Improvement Via Prompt Evolution](https://arxiv.org/abs/2309.16797)
- [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176)
- [RAG-Fusion: a New Take on Retrieval-Augmented Generation](https://arxiv.org/abs/2402.03367)
- [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059)
- [REALM: Retrieval-Augmented Language Model Pre-Training](https://arxiv.org/abs/2002.08909)
- [REPLUG: Retrieval-Augmented Black-Box Language Models](https://arxiv.org/abs/2301.12652)
- [RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search](https://arxiv.org/abs/2405.12497)
- [Re-Reading Improves Reasoning in Large Language Models](https://arxiv.org/abs/2309.06275)
- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models](https://arxiv.org/abs/2305.18323)
- [Reciprocal rank fusion outperforms condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114)
- [Recursive Language Models](https://arxiv.org/abs/2512.24601)
- [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)
- [Rephrase and Respond: Let Large Language Models Ask Better Questions for Themselves](https://arxiv.org/abs/2311.04205)
- [Rethinking the Evaluation of Efficiency Methods for Multi-Agent Systems](https://arxiv.org/abs/2609.05933)
- [Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?](https://arxiv.org/abs/2202.12837)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [SPANN: Highly-efficient Billion-scale Approximate Nearest Neighbor Search](https://arxiv.org/abs/2111.08566)
- [SPECTER: Document-level Representation Learning using Citation-informed Transformers](https://arxiv.org/abs/2004.07180)
- [SPFresh: Incremental In-Place Update for Billion-Scale Vector Search](https://arxiv.org/abs/2410.14452)
- [SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking](https://arxiv.org/abs/2107.05720)
- [SWE-MeM: Learning Adaptive Memory Management for Long-Horizon Coding Agents](https://arxiv.org/abs/2606.28434)
- [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793)
- [SatLM: Satisfiability-Aided Language Models Using Declarative Prompting](https://arxiv.org/abs/2305.09656)
- [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516)
- [Self-Discover: Large Language Models Self-Compose Reasoning Structures](https://arxiv.org/abs/2402.03620)
- [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)
- [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084)
- [Show Your Work: Scratchpads for Intermediate Computation with Language Models](https://arxiv.org/abs/2112.00114)
- [SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://arxiv.org/abs/2104.08821)
- [Skeleton-of-Thought: Prompting LLMs for Efficient Parallel Generation](https://arxiv.org/abs/2307.15337)
- [Skip-Thought Vectors](https://arxiv.org/abs/1506.06726)
- [Text Embeddings by Weakly-Supervised Contrastive Pre-training](https://arxiv.org/abs/2212.03533)
- [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)
- [Universal Sentence Encoder](https://arxiv.org/abs/1803.11175)
- [Unsupervised Dense Information Retrieval with Contrastive Learning](https://arxiv.org/abs/2112.09118)
- [Verbalized Sampling: How to Mitigate Mode Collapse and Unlock LLM Diversity](https://arxiv.org/abs/2510.01171)
- [Voyager: An Open-Ended Embodied Agent with Large Language Models](https://arxiv.org/abs/2305.16291)
- [WebGPT: Browser-assisted question-answering with human feedback](https://arxiv.org/abs/2112.09332)
- [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956)

</details>
<details><summary><b>Part 8. Evaluating and understanding models</b> (142)</summary>

- [$τ$-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045)
- [$τ^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment](https://arxiv.org/abs/2506.07982)
- [A Call for Clarity in Reporting BLEU Scores](https://arxiv.org/abs/1804.08771)
- [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511)
- [A Probabilistic Earley Parser as a Psycholinguistic Model](https://aclanthology.org/N01-1021/)
- [A Structural Probe for Finding Syntax in Word Representations](https://aclanthology.org/N19-1419/)
- [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874)
- [A Watermark for Large Language Models](https://arxiv.org/abs/2301.10226)
- [ARC-AGI-2: A New Challenge for Frontier AI Reasoning Systems](https://arxiv.org/abs/2505.11831)
- [ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems](https://arxiv.org/abs/2311.09476)
- [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640)
- [Alignment faking in large language models](https://arxiv.org/abs/2412.14093)
- [An Enigma of Artificial Reason: Investigating the Production-Evaluation Gap in Large Reasoning Models](https://arxiv.org/abs/2606.01462)
- [Analyzing Dataset Annotation Quality Management in the Wild](https://arxiv.org/abs/2307.08153)
- [Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies](https://arxiv.org/abs/1611.01368)
- [Attention is not Explanation](https://arxiv.org/abs/1902.10186)
- [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365)
- [BBQ: A Hand-Built Bias Benchmark for Question Answering](https://arxiv.org/abs/2110.08193)
- [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663)
- [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675)
- [BLEURT: Learning Robust Metrics for Text Generation](https://arxiv.org/abs/2004.04696)
- [BLiMP: The Benchmark of Linguistic Minimal Pairs for English](https://arxiv.org/abs/1912.00582)
- [BRIGHT: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval](https://arxiv.org/abs/2407.12883)
- [Benchmarking Large Language Models in Retrieval-Augmented Generation](https://arxiv.org/abs/2309.01431)
- [Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty](https://arxiv.org/abs/2507.16806)
- [Beyond the Imitation Game: Quantifying and extrapolating the capabilities of language models](https://arxiv.org/abs/2206.04615)
- [Bleu: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/)
- [CIDEr: Consensus-based Image Description Evaluation](https://arxiv.org/abs/1411.5726)
- [COMET: A Neural Framework for MT Evaluation](https://arxiv.org/abs/2009.09025)
- [CRAG -- Comprehensive RAG Benchmark](https://arxiv.org/abs/2406.04744)
- [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132)
- [CogBench: a large language model walks into a psychology lab](https://arxiv.org/abs/2402.18225)
- [Conformal Certification of Reasoning Trace Prefixes](https://arxiv.org/abs/2605.30085)
- [Constitutional Classifiers: Defending against Universal Jailbreaks across Thousands of Hours of Red Teaming](https://arxiv.org/abs/2501.18837)
- [Cumulated gain-based evaluation of IR techniques](https://doi.org/10.1145/582415.582418)
- [Data Shapley: Equitable Valuation of Data for Machine Learning](https://arxiv.org/abs/1904.02868)
- [Datamodels: Predicting Predictions from Training Data](https://arxiv.org/abs/2202.00622)
- [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133)
- [Defeating Prompt Injections by Design](https://arxiv.org/abs/2503.18813)
- [DiscoTrace: Representing and Comparing Answering Strategies of Humans and LLMs in Information-Seeking Question Answering](https://arxiv.org/abs/2604.15140)
- [EVA-Bench: A New End-to-end Framework for Evaluating Voice Agents](https://arxiv.org/abs/2605.13841)
- [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112)
- [Enabling Large Language Models to Generate Text with Citations](https://arxiv.org/abs/2305.14627)
- [Estimating Training Data Influence by Tracing Gradient Descent](https://arxiv.org/abs/2002.08484)
- [Expectation-based syntactic comprehension](https://doi.org/10.1016/j.cognition.2007.05.006)
- [Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805)
- [Extracting memorized pieces of (copyrighted) books from open-weight language models](https://arxiv.org/abs/2505.12546)
- [FANToM: A Benchmark for Stress-testing Machine Theory of Mind in Interactions](https://arxiv.org/abs/2310.15421)
- [FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://arxiv.org/abs/2305.14251)
- [Fact, Fetch, and Reason: A Unified Evaluation of Retrieval-Augmented Generation](https://arxiv.org/abs/2409.12941)
- [From Debate to Decision: Conformal Social Choice for Safe Multi-Agent Deliberation](https://arxiv.org/abs/2604.07667)
- [From Token Probabilities to Semantic Constraints: Towards Declarative Probabilistic Evaluation of Language Models](https://arxiv.org/abs/2609.13520)
- [Function Vectors in Large Language Models](https://arxiv.org/abs/2310.15213)
- [G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634)
- [GDPval: Evaluating AI Model Performance on Real-World Economically Valuable Tasks](https://arxiv.org/abs/2510.04374)
- [GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding](https://arxiv.org/abs/1804.07461)
- [GPQA: A Graduate-Level Google-Proof Q&A Benchmark](https://arxiv.org/abs/2311.12022)
- [Great, Now Write an Article About That: The Crescendo Multi-Turn LLM Jailbreak Attack](https://arxiv.org/abs/2404.01833)
- [HealthBench: Evaluating Large Language Models Towards Improved Human Health](https://arxiv.org/abs/2505.08775)
- [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110)
- [How does clickthrough data reflect retrieval quality?](https://doi.org/10.1145/1458082.1458092)
- [How to Run Statistics over LLM Judges and Trust the Results: Calibrated Inference for Small-Sample AI Evaluation with evalstats](https://arxiv.org/abs/2609.35815)
- [Humanity's Last Exam](https://arxiv.org/abs/2501.14249)
- [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)
- [Initial Nugget Evaluation Results for the TREC 2024 RAG Track with the AutoNuggetizer Framework](https://arxiv.org/abs/2411.09607)
- [Instruction-Following Evaluation for Large Language Models](https://arxiv.org/abs/2311.07911)
- [InterPol: De-anonymizing LM Arena via Interpolated Preference Learning](https://arxiv.org/abs/2603.15220)
- [Is BERT Really Robust? A Strong Baseline for Natural Language Attack on Text Classification and Entailment](https://arxiv.org/abs/1907.11932)
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
- [Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders](https://arxiv.org/abs/2407.14435)
- [Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators](https://arxiv.org/abs/2404.04475)
- [LiveBench: A Challenging, Contamination-Limited LLM Benchmark](https://arxiv.org/abs/2406.19314)
- [Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations](https://arxiv.org/abs/2312.06674)
- [Localizing Model Behavior with Path Patching](https://arxiv.org/abs/2304.05969)
- [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262)
- [Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs](https://arxiv.org/abs/1802.10026)
- [MAUVE: Measuring the Gap Between Neural Text and Human Text using Divergence Frontiers](https://arxiv.org/abs/2102.01454)
- [METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments](https://aclanthology.org/W05-0909/)
- [MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering](https://arxiv.org/abs/2410.07095)
- [MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316)
- [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499)
- [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300)
- [Men Also Like Shopping: Reducing Gender Bias Amplification using Corpus-level Constraints](https://arxiv.org/abs/1707.09457)
- [Mind the (DH) Gap! A Contrast in Risky Choices Between Reasoning and Conversational LLMs](https://arxiv.org/abs/2602.15173)
- [Mission: Impossible Language Models](https://arxiv.org/abs/2401.06416)
- [MoverScore: Text Generation Evaluating with Contextualized Embeddings and Earth Mover Distance](https://arxiv.org/abs/1909.02622)
- [MultiBLiMP 1.0: A Massively Multilingual Benchmark of Linguistic Minimal Pairs](https://arxiv.org/abs/2504.02768)
- [Not All Language Model Features Are One-Dimensionally Linear](https://arxiv.org/abs/2405.14860)
- [Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection](https://arxiv.org/abs/2302.12173)
- [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972)
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
- [PaperBench: Evaluating AI's Ability to Replicate AI Research](https://arxiv.org/abs/2504.01848)
- [Persona Vectors: Monitoring and Controlling Character Traits in Language Models](https://arxiv.org/abs/2507.21509)
- [Poincaré Embeddings for Learning Hierarchical Representations](https://arxiv.org/abs/1705.08039)
- [Prometheus: Inducing Fine-grained Evaluation Capability in Language Models](https://arxiv.org/abs/2310.08491)
- [Quantifying Attention Flow in Transformers](https://arxiv.org/abs/2005.00928)
- [RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation](https://arxiv.org/abs/2408.08067)
- [RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models](https://arxiv.org/abs/2401.00396)
- [RE-Bench: Evaluating frontier AI R&D capabilities of language model agents against human experts](https://arxiv.org/abs/2411.15114)
- [ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/)
- [RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)
- [Ragas: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217)
- [RealToxicityPrompts: Evaluating Neural Toxic Degeneration in Language Models](https://arxiv.org/abs/2009.11462)
- [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
- [Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models](https://arxiv.org/abs/2404.18796)
- [Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405)
- [Retrofitting Word Vectors to Semantic Lexicons](https://arxiv.org/abs/1411.4166)
- [Robust Distortion-free Watermarks for Language Models](https://arxiv.org/abs/2307.15593)
- [Rosetta Neurons: Mining the Common Units in a Model Zoo](https://arxiv.org/abs/2306.09346)
- [SPICE: Semantic Propositional Image Caption Evaluation](https://arxiv.org/abs/1607.08822)
- [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250)
- [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770)
- [SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models](https://arxiv.org/abs/2303.08896)
- [Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation](https://arxiv.org/abs/2302.09664)
- [Semantics derived automatically from language corpora contain human-like biases](https://arxiv.org/abs/1608.07187)
- [Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414)
- [SkillHarm: Lifecycle-Aware Skill-Based Attacks via Automated Construction](https://arxiv.org/abs/2606.02540)
- [Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training](https://arxiv.org/abs/2401.05566)
- [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600)
- [Stealing Part of a Production Language Model](https://arxiv.org/abs/2403.06634)
- [Studying Large Language Model Generalization with Influence Functions](https://arxiv.org/abs/2308.03296)
- [SuperGLUE: A Stickier Benchmark for General-Purpose Language Understanding Systems](https://arxiv.org/abs/1905.00537)
- [TRAK: Attributing Model Behavior at Scale](https://arxiv.org/abs/2303.14186)
- [Tampered ML: Evaluating LLM Judgment of Machine Learning Research](https://arxiv.org/abs/2610.32114)
- [Text Embeddings Reveal (Almost) As Much As Text](https://arxiv.org/abs/2310.06816)
- [The Imperfective Paradox in Large Language Models](https://arxiv.org/abs/2601.09373)
- [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879)
- [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987)
- [TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks](https://arxiv.org/abs/2412.14161)
- [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548)
- [Toy Models of Superposition](https://arxiv.org/abs/2209.10652)
- [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)
- [UMBRELA: UMbrela is the (Open-Source Reproduction of the) Bing RELevance Assessor](https://arxiv.org/abs/2406.06519)
- [Understanding Black-box Predictions via Influence Functions](https://arxiv.org/abs/1703.04730)
- [Universal and Transferable Adversarial Attacks on Aligned Language Models](https://arxiv.org/abs/2307.15043)
- [What AI Benchmarks Actually Measure: Adapting Convergent and Discriminant Validity to Interrogate Fifty-Six AI Benchmarks](https://arxiv.org/abs/2609.08812)
- [Whitening Sentence Representations for Better Semantics and Faster Retrieval](https://arxiv.org/abs/2103.15316)
- [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664)
- [XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models](https://arxiv.org/abs/2308.01263)
- [XYBench: Can LLMs Respond Pragmatically to Queries with Misconceptions?](https://arxiv.org/abs/2609.06842)
- [chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/)
- [tinyBenchmarks: evaluating LLMs with fewer examples](https://arxiv.org/abs/2402.14992)

</details>
<details><summary><b>Part 9. Applications and deployment</b> (25)</summary>

- [$τ$-Voice: Benchmarking Full-Duplex Voice Agents on Real-World Domains](https://arxiv.org/abs/2603.13686)
- [A Proof for the Queuing Formula: L = λ W](https://doi.org/10.1287/opre.9.3.383)
- [Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models](https://arxiv.org/abs/2510.04618)
- [Agentic RAG Evaluation: Budget Allocation Across Questions, Trajectories, and Reads](https://arxiv.org/abs/2610.05034)
- [Are LLMs Reliable Code Reviewers? Systematic Overcorrection in Requirement Conformance Judgement](https://arxiv.org/abs/2603.00539)
- [Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs](https://arxiv.org/abs/2305.03111)
- [DRACO: a Cross-Domain Benchmark for Deep Research Accuracy, Completeness, and Objectivity](https://arxiv.org/abs/2602.11685)
- [DeepResearch Bench: A Comprehensive Benchmark for Deep Research Agents](https://arxiv.org/abs/2506.11763)
- [Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://arxiv.org/abs/2405.05904)
- [Fairness in Serving Large Language Models](https://arxiv.org/abs/2401.00588)
- [How to Correctly Report LLM-as-a-Judge Evaluations](https://arxiv.org/abs/2511.21140)
- [Know Me, Respond to Me: Benchmarking LLMs for Dynamic User Profiling and Personalized Responses at Scale](https://arxiv.org/abs/2504.14225)
- [LaMP: When Large Language Models Meet Personalization](https://arxiv.org/abs/2304.11406)
- [OmniDocBench: Benchmarking Diverse PDF Document Parsing with Comprehensive Annotations](https://arxiv.org/abs/2412.07626)
- [Prediction-Powered Inference](https://arxiv.org/abs/2301.09633)
- [QMSum: A New Benchmark for Query-based Multi-domain Meeting Summarization](https://arxiv.org/abs/2104.05938)
- [ResearchRubrics: A Benchmark of Prompts and Rubrics For Evaluating Deep Research Agents](https://arxiv.org/abs/2511.07685)
- [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285)
- [SWE-PRBench: Benchmarking AI Code Review Quality Against Pull Request Feedback](https://arxiv.org/abs/2603.26130)
- [Semantic Evaluation for Text-to-SQL with Distilled Test Suites](https://arxiv.org/abs/2010.02840)
- [Sequential Tests of Statistical Hypotheses](https://doi.org/10.1214/aoms/1177731118)
- [ServerlessLLM: Low-Latency Serverless Inference for Large Language Models](https://arxiv.org/abs/2401.14351)
- [Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows](https://arxiv.org/abs/2411.07763)
- [Splitwise: Efficient generative LLM inference using phase splitting](https://arxiv.org/abs/2311.18677)
- [TutorBench: A Benchmark To Assess Tutoring Capabilities Of Large Language Models](https://arxiv.org/abs/2510.02663)

</details>
<!-- /sources -->
