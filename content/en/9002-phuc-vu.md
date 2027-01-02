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

::math::
**Meaning.** $L$ is the number of requests inside the machine, $\lambda$ how many arrive per second, $W$ how long each stays.

**Why.** Follow one request from entry to exit: it takes $W$ seconds. Meanwhile $\lambda W$ new ones have arrived and are still inside. The law holds for any stable system, whether arrivals are regular or in bursts.

**Example.** A café gets 2 customers a minute and each stays 15 minutes: it needs $2\cdot15=30$ seats. To need fewer seats, customers must stay shorter or come less often. An LLM server is the same.
::endmath::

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
# --max-model-len: shorter = more concurrency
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

## When load jumps: the cold start

Adding a machine sounds like pressing a button. In reality the new machine must be provisioned, load hundreds of gigabytes of weights and start the engine. Meanwhile the queue keeps growing:

$$T_{\text{cold}}=\frac{\text{size of weights}}{\text{bandwidth}}+T_{\text{other}},\qquad \text{queue}=(\lambda-\mu)\,T_{\text{cold}}$$

::math::
**Meaning.** $T_{\text{cold}}$ is the time from asking for a machine until it can answer. $T_{\text{other}}$ covers provisioning and start-up. $\lambda$ is the number of requests arriving per second and $\mu$ the number the running machines can serve per second.

**Why.** Each second $\lambda$ requests come in and only $\mu$ go out, so the queue grows by $\lambda-\mu$; multiply by the seconds until the new machine is ready. For large models, loading the weights usually takes most of the time, and it is inversely proportional to bandwidth: **where the weights are stored** decides nearly everything.

**Example.** A model with 70 billion parameters at 2 bytes each: 140 GB. Over a 1 GB/s network that takes 140 seconds, plus 60 seconds for the rest: 200 seconds. Load rises to 15 requests/s while the machine handles 10: $5\cdot200=1{,}000$ requests are waiting. With the weights already on a 7 GB/s disk: 80 seconds and 400 requests.
::endmath::

::code 4::

(Bandwidths and the "other" part are assumed numbers for comparison; measure your own machines.) Look at the last column: clearing the queue takes about as long again. Cures, from cheap to expensive:

1. **Keep weights close to the GPU**: a local disk or RAM instead of a remote download. [ServerlessLLM](https://arxiv.org/abs/2401.14351) builds a whole system around this idea.
2. **Sleep instead of shutting down**: vLLM's [sleep mode](https://docs.vllm.ai/en/latest/features/sleep_mode/) moves the weights to RAM and frees over 90% of GPU memory for other work; waking up does not reload everything. Useful when several rarely used models share a GPU.
3. **Keep warm spares** that cover the growth during $T_{\text{cold}}$, and ask for more machines when the queue **starts** to grow, not when you are already overloaded.
4. **Have a fallback while waiting**: switch to a smaller model or another provider, or say "busy" early instead of letting users wait forever.

::play coldstart::

::more One customer sends a hundred requests: sharing fairly::

Two customers share a system. A runs a background job and sends 100 requests at once. B is just chatting, one request every few seconds. With first come, first served, B queues behind A's whole pile. A limit on requests per minute is not ideal either: when the machine is idle, A is still blocked for nothing.

The **virtual token counter** (VTC, [Sheng 2024](https://arxiv.org/abs/2401.00588)) works differently: record how many tokens each customer has used, and always pick a request from the customer who has **used the least**. It counts tokens, not requests, because one request of 100,000 tokens weighs more than a hundred short ones.

::code 5::

B now hardly waits, A is only a little slower, and the machine is never idle. The "lift the counter" line handles a trick: a customer who was away all day may not save up "unused share" and then take over the machine.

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
Q: 200 GB of weights, a 5 GB/s disk, 40 seconds for the rest. Load exceeds capacity by 3 requests/s. How many are waiting when the new machine is ready?
A: $200/5+40=80$ seconds, so $3\cdot80=240$ requests.
Q: Why not autoscale on GPU utilization?
A: It sits near 100% even when there is room to batch more; queue length and KV-cache usage reflect real load.
```
