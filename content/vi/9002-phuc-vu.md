---
id: phuc-vu
title: Phục vụ LLM: vLLM, SGLang, SLO, hàng đợi và mở rộng
part: 9
level: 2
minutes: 45
prereq: kv-cache phan-cung
---
Chạy được model là một chuyện; phục vụ 500 người cùng lúc mà ai cũng thấy nhanh là chuyện khác. Bài này nối các kỹ thuật ở phần 6 thành một hệ thống.

## Bốn con số phải theo dõi

| Số đo | Nghĩa | Người dùng cảm thấy |
|---|---|---|
| **TTFT** | thời gian đến token đầu | "nó có chạy không?" |
| **TPOT / ITL** | khoảng cách giữa các token | chữ chảy mượt hay giật |
| **Thông lượng** | token/giây toàn máy | tiền |
| **Goodput** | số câu/giây **đạt SLO** | mới là con số thật |

Luôn báo **phân vị** (p50, p95, p99), không báo trung bình. SLO ví dụ: "95% câu có TTFT dưới 1 giây và TPOT dưới 50 ms". Đọc nhanh của người khoảng 5–10 token/giây, nên dưới 50 ms là dư cho chữ, chưa dư cho agent.

## Định luật Little

$$L=\lambda W$$

Số câu đang trong máy = tốc độ đến × thời gian ở lại. 5 câu/giây, mỗi câu 8 giây: 40 câu đồng thời. Từ $L$ suy ra lượng KV cache cần, và số GPU.

## Vì sao "chạy 95% công suất" là sai lầm

```python
import numpy as np
def serve(rate, n=300, slots=64, chunk=512, long=0., seed=0):
    """Continuous batching. One step decodes one token for every running request and prefills up to `chunk` prompt tokens."""
    r = np.random.default_rng(seed); arrive = np.cumsum(r.exponential(1 / rate, n)); t = 0.; nxt = 0; queue, run = [], []
    prompt = np.where(r.random(n) < long, 16000, r.integers(200, 1800, n)); out = r.integers(50, 350, n); first, last, gaps = np.zeros(n), np.zeros(n), []
    left, todo = prompt.astype(float), out.copy()
    while nxt < n or queue or run:
        while nxt < n and arrive[nxt] <= t: queue.append(nxt); nxt += 1
        if not queue and not run: t = arrive[nxt]; continue
        budget, ready = chunk, []
        while queue and budget > 0 and len(run) + len(ready) < slots:
            i = queue[0]; use = min(budget, left[i]); left[i] -= use; budget -= use
            if left[i] <= 0: ready.append(queue.pop(0))
        dt = .008 + .00015 * len(run) + .00005 * (chunk - budget); t += dt; gaps += [dt] * len(run)          # assumed hardware timings
        for i in run: todo[i] -= 1
        for i in ready: first[i] = last[i] = t
        for i in run:
            if todo[i] <= 0: last[i] = t
        run = [i for i in run if todo[i] > 0] + ready
    ttft, tpot = first - arrive, (last - first) / out; ok = (ttft < 1) & (tpot < .05)
    return np.array([np.percentile(ttft, 50), np.percentile(ttft, 95), 1e3 * np.percentile(gaps, 99), 1e3 * max(gaps), n / last.max(), ok.mean()])
print("arrivals/s   TTFT p50   TTFT p95   served/s   within SLO   goodput/s")
for lam in (2, 5, 8, 10, 12, 16):
    a, b, _, _, thr, ok = np.mean([serve(lam, seed=s) for s in range(3)], 0); print(f"{lam:9d}   {a:7.2f}s   {b:7.2f}s   {thr:7.1f}   {ok:9.0%}   {thr * ok:8.1f}")
```

Thông lượng vẫn tăng đến trần rồi đứng yên, còn thời gian chờ thì **bùng nổ** trước đó. Goodput đạt đỉnh rồi rơi. Vì vậy: vận hành dưới điểm gãy, và khi quá tải thì **từ chối sớm** (trả 429) tốt hơn để mọi người cùng chờ.

::play queue::

## Prefill chen ngang decode

Một câu 16.000 token vào giữa chừng làm chữ của mọi người khựng lại. Hai cách:

```python
print("10% of prompts are 16k tokens; 3 arrivals/s")
for c in (256, 1024, 4096, 16384): a, b, g, w, *_ = np.mean([serve(3, chunk=c, long=.1, seed=s) for s in range(3)], 0); print(f"  chunk {c:5d}: gap between tokens p99 {g:4.0f} ms, longest {w:4.0f} ms   TTFT p50 {a:.2f}s   p95 {b:.2f}s")
```

Nhìn khúc 16.384: p99 trông **đẹp hơn** khúc 4.096, nhưng khoảng khựng dài nhất gần một giây. Cú khựng dài mà hiếm lọt ra ngoài phân vị 99, nên hãy xem cả giá trị lớn nhất.

- **Prefill chia khúc**: khúc nhỏ thì chữ mượt, nhưng token đầu đến muộn hơn. Đây là núm chỉnh chính (`--max-num-batched-tokens`).
- **Tách prefill và decode** sang máy khác nhau, chuyển KV cache qua mạng nhanh. Được: chỉnh TTFT và ITL độc lập. Tài liệu vLLM ghi thẳng: cách này [**không tăng thông lượng**](https://docs.vllm.ai/en/latest/features/disagg_prefill/); trong khi [llm-d](https://github.com/llm-d/llm-d) dẫn các ca tăng 10–70%, so với cấu hình cụ thể của họ. Hai điều không hẳn mâu thuẫn: lợi ích đến từ việc chọn cấu hình riêng cho từng pha và từ SLO. Hãy đo trên tải của bạn.

## Chạy vLLM

```text
uv pip install vllm
vllm serve Qwen/Qwen3-8B \
    --max-model-len 32768 \           # ngắn hơn = nhiều câu đồng thời hơn / shorter = more concurrency
    --max-num-seqs 128 \
    --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser hermes \
    --reasoning-parser qwen3
curl localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "Xin chào"}]}'
vllm bench serve --model Qwen/Qwen3-8B --dataset-name random --request-rate 5 --num-prompts 500
```

Ghi chú theo tài liệu vLLM cuối 2026 (kiểm lại theo bản bạn cài):

- Trên CUDA, [để trống `gpu_memory_utilization`](https://docs.vllm.ai/en/latest/configuration/optimization/): engine đo bộ nhớ trống thật và mặc định 1.0. Hướng dẫn cũ khuyên đặt 0,9 nay chỉ làm mất KV cache.
- Thấy cảnh báo **preemption**: KV cache thiếu, câu bị đuổi ra và tính lại. Giảm `--max-num-seqs` hoặc thêm GPU.
- Chạy benchmark hai lần liên tiếp cùng `--seed` sẽ trúng cache và cho số **đẹp giả**.
- Model quá một GPU: `--tensor-parallel-size`. Bật speculative decoding bằng `--speculative-config` khi tải thấp; tải cao thì lợi ít.

**Chọn engine:** vLLM (rộng nhất), SGLang (mạnh ở dùng chung prefix và đầu ra có cấu trúc), TensorRT-LLM (tối ưu sâu cho NVIDIA), llama.cpp ([[chay-cuc-bo]]). Đo trên tải của bạn; thứ hạng đổi theo từng bản phát hành.

## Nhiều máy: chia tải phải biết cache

Chia vòng tròn phá prefix cache: lượt sau của cùng cuộc trò chuyện rơi vào máy khác và phải prefill lại.

```python
def route(policy, replicas=4, sessions=300, turns=6000, capacity=80, seed=0):
    r = np.random.default_rng(seed); cache = [dict() for _ in range(replicas)]; length = np.full(sessions, 1500); work = np.zeros(replicas); hit = tot = 0
    for t in range(turns):
        s = int(r.zipf(1.3)) % sessions; L = length[s]
        if policy == "round robin": k = t % replicas
        elif policy == "session hash": k = s % replicas
        else: k = max(range(replicas), key=lambda j: cache[j].get(s, 0) - .5 * (work[j] - work.min()))       # cached tokens minus a load penalty
        c = cache[k].pop(s, 0); hit += c; tot += L; work[k] += L - c; cache[k][s] = L; length[s] = 1500 if L > 20000 else L + 600
        if L > 20000: [q.pop(s, None) for q in cache]
        if len(cache[k]) > capacity: cache[k].pop(next(iter(cache[k])))                                      # evict least recently used
    return hit / tot, work.max() / work.mean()
for p in ("round robin", "session hash", "cache + load aware"): h, im = route(p); print(f"{p:19s} prompt tokens served from cache {h:4.0%}   busiest replica {im:.2f}x the average")
```

Bộ định tuyến hiểu cache và tải (llm-d trên Kubernetes, SGLang router) lấy được cả hai. **Tự co giãn**: dựa trên số câu chờ và KV cache, không dựa trên %GPU (luôn gần 100%). Nạp model mất hàng phút, nên giữ sẵn máy nóng.

::more Tách thêm bộ mã hóa: E/P/D::

Model đa phương thức có thêm một tầng: biến ảnh, video, âm thanh thành embedding. Nhu cầu của tầng này không đi cùng prefill hay decode, nên có thể [tách thành cụm máy riêng](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd). Hai điều phải lo: chuyển embedding qua mạng, và chỉ gửi **siêu dữ liệu** (kích thước lưới ảnh, số token) cho tầng sau để nó không phải tải và cắt ảnh lần nữa. Lợi thêm: cùng một ảnh hỏi nhiều lần thì chỉ mã hóa một lần.

::end::

::more Tách yêu cầu nguội và ấm::

Tách prefill khỏi decode vẫn chưa đủ: một prompt 100.000 token hoàn toàn mới chiếm máy prefill vài giây, còn người đang chat tiếp (gần hết đã có trong cache) phải xếp hàng sau nó. **CPD** ([Together AI, 2026](https://www.together.ai/blog/cache-aware-disaggregated-inference)) thêm một nhóm máy riêng cho prompt **ít trúng cache**, để đường nhanh luôn thông. Họ báo cáo chịu tải thêm 35–40% ở cùng giới hạn độ trễ. Ý chung của xếp hàng: đừng cho việc 5 giây và việc 50 mili giây đứng chung một hàng.

::end::

## Danh sách trước khi mở cửa

- Giới hạn độ dài vào/ra và thời gian chờ; hủy sinh khi người dùng ngắt kết nối.
- Giới hạn theo khách hàng, ưu tiên tương tác hơn chạy nền.
- Thử tải với **phân bố độ dài thật**, có đỉnh.
- Kiểm chất lượng sau khi lượng tử hóa và sau mỗi lần nâng engine.
- Khóa phiên bản model, engine, và chat template cùng nhau.

```quiz
Q: Goodput khác thông lượng thế nào?
A: Chỉ đếm các câu đạt SLO độ trễ; khi quá tải thông lượng vẫn cao còn goodput sụp.
Q: 4 câu/giây, mỗi câu ở lại 10 giây: bao nhiêu câu đồng thời?
A: 40, theo định luật Little.
Q: Vì sao khúc prefill nhỏ làm chữ mượt hơn nhưng TTFT chậm hơn?
A: Mỗi bước dành ít thời gian cho prefill nên decode không bị khựng, đổi lại prompt cần nhiều bước mới xong.
Q: Vì sao không tự co giãn theo % sử dụng GPU?
A: Con số đó gần 100% ngay cả khi còn dư sức gộp lô; hàng đợi và mức KV cache phản ánh tải thật.
```
