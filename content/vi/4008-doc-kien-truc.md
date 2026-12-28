---
id: doc-kien-truc
title: Đọc một kiến trúc LLM và phân loại model
part: 4
level: 2
minutes: 35
prereq: sparse-attention tuyen-tinh moe
---
Mỗi tuần có vài model mới. Thay vì học thuộc, hãy học **bảy câu hỏi**. Trả lời được bảy câu là hiểu được bất kỳ model nào trong [Danh mục model](#/model).

## Bảy câu hỏi

| # | Câu hỏi | Các đáp án thường gặp |
|---|---|---|
| 1 | Ai thấy ai? | encoder, decoder, encoder–decoder |
| 2 | Trộn token bằng gì? | GQA, MLA, thưa (DSA/CSA), tuyến tính (KDA/Mamba), lai |
| 3 | FFN là gì? | đặc hay MoE (bao nhiêu chuyên gia, chọn mấy) |
| 4 | Vị trí thế nào? | RoPE, p-RoPE, NoPE ở lớp toàn cục |
| 5 | Các lớp nối nhau thế nào? | pre-norm residual, mHC, AttnRes, lặp ([[residual-loop]]) |
| 6 | Sinh chữ ra sao? | tự hồi quy, MTP/bản nháp, khuếch tán |
| 7 | Huấn luyện sau pretrain? | base, instruct, reasoning |

## Đọc tên model

`Qwen3-30B-A3B-Instruct-AWQ`: thế hệ 3, tổng 30 tỷ tham số, **A3B** = kích hoạt 3 tỷ mỗi token (MoE), đã tinh chỉnh theo chỉ dẫn, lượng tử hóa AWQ ([[luong-tu]]).

## Đọc `config.json`

```python
def describe(c):
    L, d, h = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"]
    hk, dh = c.get("num_key_value_heads", h), c.get("head_dim", d // h)
    attn = d * dh * (h + 2 * hk) + dh * h * d
    ffn = 3 * d * c["intermediate_size"]; total = active = 0
    for l in range(L):
        E = c.get("num_experts", 0) if l >= c.get("first_dense", 0) else 0
        one = 3 * d * c.get("moe_intermediate_size", 0)
        total += attn + (E * one if E else ffn); active += attn + (c["num_experts_per_tok"] * one if E else ffn)
    emb = c["vocab_size"] * d * (1 if c.get("tie_word_embeddings") else 2)
    kv = 2 * L * hk * dh * 2 / 1024
    kind = "MHA" if hk == h else "MQA" if hk == 1 else f"GQA {h}:{hk}"
    print(f"{c['name']:14s} {kind:10s} total {(total + emb) / 1e9:6.1f}B  active {(active + emb) / 1e9:5.1f}B  KV cache {kv:5.0f} KiB/token (bf16)")
    return total + emb

llama = describe(dict(name="Llama-3.1-8B", num_hidden_layers=32, hidden_size=4096, num_attention_heads=32, num_key_value_heads=8,
              intermediate_size=14336, vocab_size=128256))
describe(dict(name="Qwen3-30B-A3B", num_hidden_layers=48, hidden_size=2048, num_attention_heads=32, num_key_value_heads=4, head_dim=128,
              intermediate_size=6144, moe_intermediate_size=768, num_experts=128, num_experts_per_tok=8, vocab_size=151936))
assert abs(llama / 1e9 - 8.03) < .02
```

::play kvmem::

## Bản đồ các trường phái cuối 2026

| Trường phái | Đại diện | Cược vào điều gì |
|---|---|---|
| **MoE + attention thưa** | DeepSeek V4, GLM-5.x, MiniMax M3/M4, Hunyuan Hy4 | giữ truy cập từng token, làm cho nó rẻ |
| **Lai tuyến tính + attention** | Qwen3.5 → Qwen4, Kimi K3, Ling 3 | phần lớn lớp có trạng thái cố định |
| **Lai Mamba** | Nemotron 3, Granite 4 | SSM chiếm đa số |
| **Đặc hoặc MoE với GQA + cửa sổ trượt** | Gemma 4, Mistral, Laguna, Inkling | đơn giản, dễ triển khai |
| **Lặp** | GLM-5.4, Ouro, Nanbeige 4.2 | thêm độ sâu không thêm tham số |
| **Khuếch tán** | LLaDA, Mercury | sinh song song |

## Các xu hướng có thể kiểm chứng trong danh mục

- KV cache mỗi token giảm từ hàng trăm KiB xuống khoảng 10 KiB.
- Tỉ lệ kích hoạt của MoE giảm từ 28% (Mixtral) xuống 2–6%.
- Ngữ cảnh 1 triệu token thành phổ biến ở model lớn.
- Bản nháp (MTP, DFlash) phát hành kèm model.

> **Cẩn trọng:** "ngang model X" trong thông cáo thường là do hãng tự đo. Tìm đánh giá độc lập, và xem [[benchmark]].

```quiz
Q: "A3B" trong tên model nghĩa là gì?
A: Khoảng 3 tỷ tham số được kích hoạt cho mỗi token (model MoE).
Q: Nhìn vào trường nào của config để biết model dùng GQA?
A: `num_key_value_heads` nhỏ hơn `num_attention_heads`.
Q: Hai trường phái lớn để có ngữ cảnh 1 triệu token là gì?
A: Attention thưa (DSA/CSA) và lai với attention tuyến tính/SSM (KDA, Gated DeltaNet, Mamba).
Q: Vì sao tốc độ sinh của MoE 30B-A3B gần với model 3B hơn 30B?
A: Mỗi token chỉ đọc và tính trên khoảng 3 tỷ tham số; nhưng bộ nhớ vẫn phải chứa đủ 30 tỷ.
```
