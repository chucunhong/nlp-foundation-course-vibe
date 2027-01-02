---
id: attention-hieu-qua
title: Thu gọn KV cache: MQA, GQA, MLA, cửa sổ trượt, chia sẻ KV
part: 4
level: 2
minutes: 45
prereq: khoi-transformer
---
Khi sinh chữ, mô hình lưu K và V của mọi token cũ (**KV cache**, chi tiết ở [[kv-cache]]). Với ngữ cảnh dài, bộ nhớ này chứ không phải trọng số mới là thứ làm GPU hết chỗ. Phần lớn đổi mới attention từ 2019 đến 2026 nhằm thu nhỏ nó.

$$\text{KV cache}=2\cdot L\cdot n\cdot h_{kv}\cdot d_{head}\cdot\text{byte}$$

::math::
**Nghĩa.** Phép nhân các kích thước: 2 (K và V) × số lớp $L$ × số token $n$ × số đầu KV $h_{kv}$ × chiều mỗi đầu × số byte mỗi con số.

**Vì sao.** Mọi token cũ, ở mọi lớp, đều phải giữ K và V vì token mới sẽ nhìn lại chúng. Vì là tích nên giảm thừa số nào đi mấy lần thì bộ nhớ giảm đúng bấy nhiêu lần: đó là bản đồ của mọi cách tiết kiệm trong bài.

**Ví dụ.** $L=32$, $h_{kv}=8$, $d_{head}=128$, 2 byte: $2\cdot32\cdot8\cdot128\cdot2=131.072$ byte mỗi token. Hội thoại 8.000 token: khoảng 1 GB cho **một** người dùng.
::endmath::

**Tính tay:** LLaMA-2 70B nếu dùng 64 đầu KV: $L=80$, $d_{head}=128$, 2 byte: $2\cdot80\cdot64\cdot128\cdot2=2{,}6$ MB **mỗi token**. Ngữ cảnh 100k token cần 262 GB. Bản thật dùng 8 đầu KV nên còn 1/8.

::play kvmem::

## Hướng 1: ít đầu KV hơn

- **MHA**: mỗi đầu query có K, V riêng.
- **MQA** (Shazeer 2019): mọi đầu query dùng chung **một** cặp K, V. Rất gọn, có thể giảm chất lượng.
- **GQA** (2023): chia query thành nhóm, mỗi nhóm chung một cặp. Lựa chọn phổ biến nhất: LLaMA 3, Qwen3, Gemma.

```python
import numpy as np
rng = np.random.default_rng(0)
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def gqa(X, h, h_kv, d_head=16):
    """h_kv = h gives MHA, h_kv = 1 gives MQA, anything between is GQA."""
    n, d = X.shape; W = lambda a, b: rng.normal(0, a ** -.5, (a, b))
    q = (X @ W(d, h * d_head)).reshape(n, h, d_head).swapaxes(0, 1)
    k, v = ((X @ W(d, h_kv * d_head)).reshape(n, h_kv, d_head).swapaxes(0, 1) for _ in range(2))
    cache = k.size + v.size
    k, v = (np.repeat(a, h // h_kv, axis=0) for a in (k, v))          # share within a group; costs no cache
    s = np.where(np.tril(np.ones((n, n), bool)), q @ k.swapaxes(1, 2) / d_head ** .5, -np.inf)
    return (softmax(s) @ v).swapaxes(0, 1).reshape(n, -1) @ W(h * d_head, d), cache

X = rng.normal(size=(100, 128))
for name, hk in [("MHA", 8), ("GQA", 2), ("MQA", 1)]:
    Y, c = gqa(X, 8, hk); print(f"{name}: output {Y.shape}, cached numbers per token {c // 100}")
```

## Hướng 2: nén K, V vào không gian tiềm ẩn (MLA)

**MLA** (DeepSeek-V2, 2024): không lưu K, V mà lưu vector nén $c_t=h_tW^{DKV}\in\mathbb R^{d_c}$ với $d_c\ll h\,d_{head}$. Khi cần thì bung ra: $k=c\,W^{UK}$, $v=c\,W^{UV}$. DeepSeek-V3: 128 đầu × 128 chiều × 2 = 32.768 số, nén còn 512 + 64 = 576.

**Rắc rối RoPE:** phép xoay phụ thuộc vị trí nằm giữa query và $W^{UK}$, nên không gộp trước hai ma trận được. MLA tách riêng một khóa nhỏ mang RoPE (**decoupled RoPE**, 64 chiều), phần còn lại không mang vị trí.

```python
n, d, h, dh, dc = 6, 64, 4, 16, 12
H = rng.normal(size=(n, d)); W = lambda a, b: rng.normal(0, a ** -.5, (a, b))
WQ, DKV, UK, UV = W(d, h*dh), W(d, dc), W(dc, h*dh), W(dc, h*dh)
q, c = H @ WQ, H @ DKV                                                # only c (n, 12) goes in the cache
split = lambda a: a.reshape(-1, h, dh).swapaxes(0, 1)
naive = split(q) @ split(c @ UK).swapaxes(1, 2)                       # unpack keys, then multiply
UKh = UK.reshape(dc, h, dh).transpose(1, 2, 0)                        # absorb W^UK into the query instead
absorbed = (split(q) @ UKh) @ c.T
assert np.allclose(naive, absorbed)
print("same scores without ever materializing keys; cache per token:", dc, "instead of", 2 * h * dh)
```

Đây là mẹo hay: gộp $W^{UK}$ vào phía query thì **không bao giờ cần bung khóa ra**.

## Hướng 3: chỉ nhớ gần (sliding window)

**SWA**: mỗi token chỉ nhìn $w$ token gần nhất; cache dừng ở $w$. Thông tin xa vẫn đi được qua nhiều lớp ($L$ lớp nhìn xa $L\cdot w$). Thực tế xen kẽ lớp cục bộ với lớp toàn cục: Gemma 3 dùng 5:1, nhiều model 2026 dùng 3:1.

## Hướng 4: chia sẻ KV giữa các lớp

**Cross-layer attention** (2024): vài lớp liền nhau dùng chung K, V. Gemma 4 E2B/E4B: lớp sau dùng lại KV của lớp trước cùng loại.

**Causal encoder–decoder** (DeepSeek-V4.1-Flash, 2026) đẩy ý này tới cùng: 20 lớp encoder nhân quả rồi 20 lớp decoder. KV toàn cục của decoder được chiếu **một lần** từ đầu ra cuối của encoder rồi mọi lớp decoder dùng chung; cả mạng chỉ 4 lớp tạo KV toàn cục. Cộng với KV lượng tử hóa FP4, [báo cáo của hãng](https://arxiv.org/abs/2609.19969) nêu 890 byte mỗi token, khoảng 1/4 của V4-Flash. Lợi ích thứ hai: đọc prompt chỉ cần chạy encoder, nên kích hoạt 8 tỷ tham số mỗi token thay vì 16 tỷ khi sinh.

## Tinh chỉnh khác quanh attention

| Tên | Ý chính |
|---|---|
| **Gated attention** (Qwen3-Next) | nhân đầu ra với cổng sigmoid; bớt hiện tượng dồn chú ý vào token đầu |
| Attention sink | thêm ô "không nhìn ai" vào softmax để tổng trọng số có thể nhỏ hơn 1 |
| Differential Transformer | lấy hiệu hai bản đồ attention để khử nhiễu |
| QK-Norm | chuẩn hóa $q,k$ |
| TPA | biểu diễn Q, K, V bằng tích tensor |
| Exclusive self-attention (XSA) | loại thành phần trùng hướng với chính token đó khỏi đầu ra |

> **Attention sink là gì?** Softmax buộc tổng bằng 1. Khi không có gì đáng nhìn, đầu attention dồn vào token đầu tiên như một thùng rác. StreamingLLM phát hiện: xóa các token đầu khỏi cache là mô hình hỏng. Hiện tượng đi kèm là **massive activations**: vài kênh của vài token có giá trị cực lớn. [Sun 2026](https://arxiv.org/abs/2603.05498) cho thấy hai thứ này hay đi cùng nhau chủ yếu do cách đặt chuẩn hóa pre-norm, chứ không bắt buộc.

```quiz
Q: GQA với $h_{kv}=h$ và $h_{kv}=1$ là gì?
A: $h_{kv}=h$ là MHA thường; $h_{kv}=1$ là MQA.
Q: MLA lưu gì trong cache?
A: Vector tiềm ẩn $c_t$ cùng một khóa nhỏ mang RoPE, thay vì K và V đầy đủ.
Q: Vì sao MLA cần tách RoPE riêng?
A: Phép xoay phụ thuộc vị trí chen giữa query và $W^{UK}$ nên không thể gộp trước; tách phần mang vị trí ra thì phần lớn vẫn gộp được.
Q: Sliding window 4096 với 32 lớp có làm mô hình mù với token cách 10.000 vị trí không?
A: Không hoàn toàn: thông tin truyền qua nhiều lớp, tầm với lý thuyết là $32\cdot4096$. Nhưng nó yếu đi, nên người ta xen vài lớp toàn cục.
```
