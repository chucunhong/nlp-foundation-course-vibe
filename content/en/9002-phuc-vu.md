---
title: Serving LLMs: vLLM, SGLang, SLOs, queues and scaling
---
Running a model is one thing; serving 500 people at once so that everyone finds it fast is another. This lesson joins the techniques of part 6 into a system.

## Four numbers to watch

| Metric | Meaning | What users feel |
|---|---|---|
| **TTFT** | time to first token | "is it working?" |
| **TPOT / ITL** | gap between tokens | smooth or stuttering text |
| **Throughput** | tokens/second for the machine | money |
| **Goodput** | requests/second **that meet the SLO** | the number that matters |

Always report **percentiles** (p50, p95, p99), not averages. An example SLO: "95% of requests have TTFT under 1 second and TPOT under 50 ms". Fast human reading is about 5–10 tokens/second, so 50 ms is plenty for text but not for agents.

## Little's law

$$L=\lambda W$$

Requests inside = arrival rate × time spent inside. 5 requests/second lasting 8 seconds each: 40 concurrent. $L$ gives you the KV cache you need, and the GPU count.

## Why "run it at 95% capacity" is a mistake

::code 1::

Throughput climbs to its ceiling and stays there, while waiting time **explodes** before that. Goodput peaks and then falls. So operate below the knee, and under overload **reject early** (return 429) rather than make everyone wait.

::play queue::

## Prefill interrupts decode

One 16,000-token request arriving mid-stream freezes everyone's text. Two remedies:

::code 2::

Look at chunk 16,384: its p99 looks **better** than 4,096, yet the longest freeze is close to a second. Freezes that are long but rare fall outside the 99th percentile, so check the maximum too.

- **Chunked prefill**: small chunks keep text smooth but delay the first token. This is the main dial (`--max-num-batched-tokens`).
- **Disaggregated prefill and decode** on separate machines, moving the KV cache over a fast network. The gain: TTFT and ITL can be tuned independently. The vLLM docs say plainly that this [**does not improve throughput**](https://docs.vllm.ai/en/latest/features/disagg_prefill/), while [llm-d](https://github.com/llm-d/llm-d) cites gains of 10–70% against its specific baselines. These need not conflict: the benefit comes from choosing a separate configuration for each phase, and from the SLO. Measure on your own load.

## Running vLLM

```text
uv pip install vllm
# --max-model-len: ngắn hơn = nhiều câu đồng thời hơn / shorter = more concurrency
vllm serve Qwen/Qwen3-8B \
    --max-model-len 32768 \
    --max-num-seqs 128 \
    --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser hermes \
    --reasoning-parser qwen3
curl localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "Hello"}]}'
vllm bench serve --model Qwen/Qwen3-8B --dataset-name random --request-rate 5 --num-prompts 500
```

Notes from the vLLM docs in late 2026 (check them against your version):

- On CUDA, [leave `gpu_memory_utilization` unset](https://docs.vllm.ai/en/latest/configuration/optimization/): the engine measures the memory that is really free and defaults to 1.0. Older advice to set 0.9 now only costs you KV cache.
- **Preemption** warnings mean the KV cache ran out and requests are evicted and recomputed. Lower `--max-num-seqs` or add GPUs.
- Benchmarking twice in a row with the same `--seed` hits the cache and gives **falsely good** numbers.
- Model larger than one GPU: `--tensor-parallel-size`. Enable speculative decoding with `--speculative-config` at low load; it helps little at high load.

**Picking an engine:** vLLM (broadest), SGLang (strong at prefix sharing and structured output), TensorRT-LLM (deep NVIDIA tuning), llama.cpp ([[chay-cuc-bo]]). Measure on your load; rankings change with every release.

## Many machines: the load balancer must know the cache

Round robin destroys the prefix cache: the next turn of a conversation lands on another machine and must be prefilled again.

::code 3::

A router aware of both cache and load (llm-d on Kubernetes, the SGLang router) gets both. **Autoscaling**: use queue length and KV-cache usage, not GPU% (it is always near 100%). Loading a model takes minutes, so keep warm spares.

::more Splitting off the encoder too: E/P/D::

Multimodal models have an extra stage that turns images, video and audio into embeddings. Its demand does not follow prefill or decode, so it can be [separated into its own pool](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd). Two things need care: moving embeddings over the network, and sending only **metadata** (image grid size, token count) to the next stage so that it does not download and slice the image again. A bonus: an image asked about several times is encoded once.

::end::

::more Separate cold and warm requests::

Splitting prefill from decode is not enough: an entirely new prompt of 100,000 tokens occupies a prefill machine for seconds, and someone continuing a chat (almost all of it cached) has to queue behind it. **CPD** ([Together AI, 2026](https://www.together.ai/blog/cache-aware-disaggregated-inference)) adds a separate group of machines for prompts with **few cache hits**, so the fast lane stays open. They report 35–40% more load at the same latency limit. The general queueing idea: do not put 5-second jobs and 50-millisecond jobs in one line.

::end::

## Checklist before opening the doors

- Limits on input/output length and waiting time; cancel generation when the user disconnects.
- Per-customer limits, interactive traffic ahead of background jobs.
- Load tests with the **real length distribution**, including peaks.
- Quality checks after quantization and after every engine upgrade.
- Pin the model, engine and chat template versions together.

```quiz
Q: How does goodput differ from throughput?
A: It counts only requests that meet the latency SLO; under overload throughput stays high while goodput collapses.
Q: 4 requests/second, 10 seconds each: how many are concurrent?
A: 40, by Little's law.
Q: Why do small prefill chunks smooth the text but slow TTFT?
A: Each step spends little time on prefill so decoding is not frozen, but a prompt needs more steps to finish.
Q: Why not autoscale on GPU utilization?
A: It sits near 100% even when there is room to batch more; queue length and KV-cache usage reflect real load.
```
