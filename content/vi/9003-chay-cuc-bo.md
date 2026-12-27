---
id: chay-cuc-bo
title: Chạy trên máy cá nhân: GGUF, llama.cpp, Ollama, chọn mức nén
part: 9
level: 1
minutes: 25
prereq: luong-tu phan-cung
---
Máy của bạn chạy được model nào, nhanh bao nhiêu? Trả lời được trước khi tải, chỉ bằng hai phép chia.

## Hai phép chia

1. **Vừa không?** Dung lượng tệp + KV cache + khoảng 1–2 GB phải nhỏ hơn VRAM (hoặc RAM chung).
2. **Nhanh không?** Tốc độ tối đa ≈ băng thông bộ nhớ ÷ số byte phải đọc mỗi token.

```python
QUANT = {"Q8_0": 8.5, "Q6_K": 6.6, "Q5_K_M": 5.7, "Q4_K_M": 4.9, "IQ2_M": 2.9}                         # approximate average bits per weight
MACHINES = {"laptop, dual-channel DDR5": (32, 90), "RTX 4090": (24, 1008), "Mac with 64 GB, 400 GB/s": (48, 400)}
def plan(params_b, active_b, kv_gb=2.):
    for name, (mem, bw) in MACHINES.items():
        fit = [(q, params_b * b / 8, active_b * b / 8) for q, b in QUANT.items() if params_b * b / 8 + kv_gb + 1 < mem]
        print(f"  {name:28s}", f"{fit[0][0]:7s} {fit[0][1]:5.1f} GB, at most {bw / fit[0][2]:4.0f} tokens/s" if fit else "does not fit, even at 2 bits")
for title, n, a in (("dense 8B", 8, 8), ("dense 32B", 32, 32), ("MoE 35B with 3B active", 35, 3), ("dense 70B", 70, 70)): print(title); plan(n, a)
```

Số thật thường đạt 50–80% trần này. Dòng MoE cho thấy vì sao năm 2026 model cỡ "35B-A3B" được ưa chuộng trên máy cá nhân: chiếm chỗ như 35B, nhưng tốc độ gần như model 3B.

::play fit::

## Đọc tên tệp GGUF

`Qwen3-8B-Q4_K_M.gguf`: Q4 = khoảng 4 bit; K = lượng tử theo khối có thang riêng; M = cỡ vừa (lớp nhạy cảm giữ nhiều bit hơn). `IQ` dùng **ma trận tầm quan trọng**, đáng dùng ở 2–3 bit.

| Mức | Khi nào |
|---|---|
| Q8, Q6 | đủ bộ nhớ, muốn gần bản gốc |
| **Q4_K_M, Q5_K_M** | mặc định hợp lý |
| 3 bit trở xuống | chỉ khi cần model to hơn hẳn; đo lại chất lượng |

Quy tắc hay dùng: model **lớn hơn ở Q4** thường tốt hơn model nhỏ hơn ở Q8, cùng dung lượng. Kiểm trên việc của bạn.

## Lệnh

```text
# Ollama: đơn giản nhất / simplest
ollama run qwen3:8b

# llama.cpp: kiểm soát đầy đủ / full control; cổng 8080, API kiểu OpenAI và Anthropic
llama-server -hf Qwen/Qwen3-8B-GGUF:Q4_K_M -c 16384 -ngl all -np 2 -ctk q8_0 -ctv q8_0
```

- `-c` **tổng** độ dài ngữ cảnh. Để mặc định có khi lấy cả giới hạn của model và hết bộ nhớ; có công cụ lại đặt mặc định **quá ngắn** rồi lặng lẽ cắt đầu hội thoại. Luôn đặt tay.
- `-ngl` số lớp đưa lên GPU. Thiếu VRAM thì để vài lớp ở CPU, nhưng tốc độ rơi mạnh vì phần chậm nhất quyết định.
- `-ctk/-ctv` nén KV cache. `-np` số câu song song.
- **MoE thiếu VRAM**: giữ attention trên GPU, đẩy trọng số chuyên gia sang RAM (`--n-cpu-moe`). Hiệu quả vì mỗi token chỉ đọc vài chuyên gia.

```python
def split(gpu_share, bw_gpu, bw_cpu, gb): return 1 / (gb * gpu_share / bw_gpu + gb * (1 - gpu_share) / bw_cpu)
print("20 GB dense model, GPU at 1000 GB/s and system RAM at 90 GB/s")
for s in (1., .9, .75, .5, 0.): print(f"  {s:4.0%} on the GPU: {split(s, 1000, 90, 20):5.1f} tokens/s")
```

Chỉ 10% số lớp nằm ngoài GPU là mất khoảng nửa tốc độ.

::more Model to hơn cả RAM: đọc chuyên gia từ SSD?::

Được, nhưng hãy ước lượng trước. Ví dụ MoE có 24B tham số hoạt động, 4 bit: mỗi token cần đọc khoảng $24\times0{,}5=12$ GB. SSD đọc 7 GB/giây thì mất $12/7\approx1{,}7$ giây mỗi token. Nếu RAM giữ sẵn các chuyên gia hay dùng và trúng 80%, chỉ còn đọc 2,4 GB: khoảng 0,34 giây, tức gần 3 token/giây. Hai kết luận: tốc độ phụ thuộc **tỉ lệ trúng** nhiều hơn phụ thuộc SSD, và prompt dài sẽ rất chậm vì gọi tới gần như mọi chuyên gia. Hợp với việc chạy nền qua đêm, không hợp để trò chuyện. (Đây là phép chia trên giấy, chưa tính độ trễ và phép tính.)

::end::

## Ngoài llama.cpp

| Nơi chạy | Công cụ | Ghi chú |
|---|---|---|
| Mac chip Apple | **MLX** | dùng bộ nhớ chung CPU–GPU, tinh chỉnh LoRA ngay trên máy |
| Trình duyệt | **WebGPU**: WebLLM, Transformers.js | dữ liệu không rời máy; lần đầu phải tải vài trăm MB đến vài GB |
| Điện thoại, thiết bị nhúng | ExecuTorch, LiteRT, Core ML | NPU cần đồ thị tĩnh, thường 4 bit |
| Nhiều phần cứng, model nhỏ | **ONNX Runtime** | hợp cho embedding, phân loại, rerank |

Định dạng **không** đổi qua lại miễn phí: GGUF, MLX, ONNX lượng tử hóa khác nhau, nên đo lại chất lượng sau mỗi lần đổi.

## Lỗi hay gặp

- **Sai chat template**: model trả lời lan man hoặc không dừng. Dùng template đi kèm tệp.
- **Nguồn tệp**: tải từ tác giả hoặc người lượng tử hóa uy tín; ưu tiên GGUF/safetensors, tránh tệp pickle vì có thể chạy mã lạ.
- **Mở cổng ra mạng**: máy chủ mặc định không có mật khẩu. Đừng để `0.0.0.0` trên mạng công cộng.
- Bản "uncensored" bị sửa trọng số: năng lực và độ an toàn thay đổi khó lường.

```quiz
Q: Ước lượng tốc độ tối đa trên máy cá nhân thế nào?
A: Băng thông bộ nhớ chia cho số byte trọng số phải đọc mỗi token.
Q: Vì sao MoE 35B có 3B hoạt động chạy nhanh trên laptop?
A: Mỗi token chỉ đọc khoảng 3B tham số; phần còn lại chỉ chiếm chỗ.
Q: Vì sao để 10% lớp ở CPU lại mất tốc độ nhiều đến vậy?
A: Các lớp chạy lần lượt; phần nằm ở bộ nhớ chậm hơn 10 lần chiếm phần lớn thời gian.
Q: Q4_K_M nghĩa là gì?
A: Khoảng 4 bit, lượng tử theo khối kiểu K, cỡ vừa: lớp nhạy cảm giữ nhiều bit hơn.
```
