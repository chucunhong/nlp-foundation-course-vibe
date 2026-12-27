---
title: Running locally: GGUF, llama.cpp, Ollama, choosing a quantization
---
Which model can your machine run, and how fast? You can answer before downloading, with two divisions.

## Two divisions

1. **Does it fit?** File size + KV cache + about 1–2 GB must be below VRAM (or unified memory).
2. **Is it fast?** Maximum speed ≈ memory bandwidth ÷ bytes read per token.

::code 1::

Real speed is typically 50–80% of this ceiling. The MoE rows show why "35B-A3B" sized models are popular on personal machines in 2026: they take the space of 35B but run almost at the speed of a 3B model.

::play fit::

## Reading a GGUF file name

`Qwen3-8B-Q4_K_M.gguf`: Q4 = about 4 bits; K = block quantization with per-block scales; M = medium (sensitive layers keep more bits). `IQ` types use an **importance matrix** and are worthwhile at 2–3 bits.

| Level | When |
|---|---|
| Q8, Q6 | enough memory, want to stay close to the original |
| **Q4_K_M, Q5_K_M** | a sensible default |
| 3 bits or fewer | only to reach a much larger model; re-measure quality |

A common rule: a **larger model at Q4** usually beats a smaller one at Q8 of the same file size. Check it on your own task.

## Commands

```text
# Ollama: đơn giản nhất / simplest
ollama run qwen3:8b

# llama.cpp: kiểm soát đầy đủ / full control; cổng 8080, API kiểu OpenAI và Anthropic
llama-server -hf Qwen/Qwen3-8B-GGUF:Q4_K_M -c 16384 -ngl all -np 2 -ctk q8_0 -ctv q8_0
```

- `-c` is the **total** context length. The default may take the model's full limit and run out of memory; some tools instead default to something **too short** and silently drop the start of the conversation. Always set it yourself.
- `-ngl` is the number of layers on the GPU. Short on VRAM, you can leave a few on the CPU, but speed drops sharply because the slowest part dominates.
- `-ctk/-ctv` compress the KV cache. `-np` is the number of parallel requests.
- **MoE without enough VRAM**: keep attention on the GPU and push expert weights to RAM (`--n-cpu-moe`). It works because each token reads only a few experts.

::code 2::

Leaving only 10% of the layers off the GPU costs about half the speed.

::more A model larger than RAM: reading experts from SSD?::

It works, but estimate first. Take an MoE with 24B active parameters at 4 bits: each token must read about $24\times0.5=12$ GB. An SSD at 7 GB/s needs $12/7\approx1.7$ seconds per token. If RAM holds the popular experts and hits 80% of the time, only 2.4 GB remain: about 0.34 seconds, or nearly 3 tokens per second. Two conclusions: speed depends on the **hit rate** more than on the SSD, and long prompts are very slow because they touch almost every expert. Good for overnight jobs, not for chatting. (This is division on paper; latency and arithmetic are not included.)

::end::

## Beyond llama.cpp

| Where | Tool | Notes |
|---|---|---|
| Apple-silicon Macs | **MLX** | uses unified CPU–GPU memory, can fine-tune LoRA on the machine |
| Browser | **WebGPU**: WebLLM, Transformers.js | data never leaves the device; the first visit downloads from a few hundred MB to a few GB |
| Phones, embedded devices | ExecuTorch, LiteRT, Core ML | NPUs need static graphs, usually 4-bit |
| Many hardware types, small models | **ONNX Runtime** | good for embeddings, classification, reranking |

Converting between formats is **not** free of side effects: GGUF, MLX and ONNX quantize differently, so measure quality again after each conversion.

## Common problems

- **Wrong chat template**: the model rambles or never stops. Use the template shipped with the file.
- **File source**: download from the author or a reputable quantizer; prefer GGUF/safetensors and avoid pickle files, which can execute code.
- **Exposed ports**: the server has no password by default. Do not bind `0.0.0.0` on a public network.
- "Uncensored" variants have edited weights: ability and safety change unpredictably.

```quiz
Q: How do you estimate the maximum speed on a personal machine?
A: Memory bandwidth divided by the bytes of weights read per token.
Q: Why does a 35B MoE with 3B active run fast on a laptop?
A: Each token reads only about 3B parameters; the rest just takes up space.
Q: Why does leaving 10% of layers on the CPU cost so much speed?
A: Layers run one after another; the part in memory that is 10 times slower takes most of the time.
Q: What does Q4_K_M mean?
A: About 4 bits, K-style block quantization, medium size: sensitive layers keep more bits.
```
