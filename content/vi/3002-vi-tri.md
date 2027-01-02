---
id: vi-tri
title: Mã hóa vị trí: sin, học được, ALiBi, RoPE, YaRN, NoPE
part: 3
level: 2
minutes: 45
prereq: self-attention
---
Attention không phân biệt "chó cắn người" với "người cắn chó". Phải bơm thông tin thứ tự vào. Cách bơm quyết định mô hình đọc được chuỗi dài tới đâu.

## Dòng tiến hóa

1. **Sin/cos tuyệt đối** (2017): cộng vào embedding $PE_{p,2i}=\sin(p/10000^{2i/d})$, $PE_{p,2i+1}=\cos(\cdot)$. Như nhiều kim đồng hồ quay ở tốc độ khác nhau.
2. **Học được** (GPT-2, BERT): một bảng vector cho từng vị trí. Vị trí 1025 không tồn tại nếu bảng có 1024 hàng.
3. **Tương đối** (Shaw 2018, Transformer-XL, T5): cộng độ lệch phụ thuộc khoảng cách $i-j$ vào điểm attention. T5 gom khoảng cách vào các ngăn.
4. **ALiBi** (2021): trừ thẳng $m_h|i-j|$, càng xa càng bị phạt, mỗi đầu một độ dốc.
5. **RoPE** (2021): xoay $q$ và $k$. Mặc định của phần lớn LLM.
6. **NoPE**: không dùng gì; causal mask tự rò rỉ thông tin thứ tự. Nhiều model 2025–2026 dùng NoPE ở lớp toàn cục và RoPE ở lớp cục bộ.
7. **Bias tương đối học được, bản mới** (Inkling, 2026): cộng vào điểm attention một giá trị phụ thuộc khoảng cách **và** nội dung của query. Ý của T5 (2019) quay lại, có thêm ngữ cảnh. Nhiều model 2026 cũng chỉ xoay **một phần** số chiều (partial RoPE; MiniMax-M3 xoay 64 trong 128).

## RoPE: xoay thay vì cộng

Chia vector thành các cặp $(x_{2i},x_{2i+1})$, coi mỗi cặp là điểm trên mặt phẳng, xoay góc $p\,\theta_i$ với $\theta_i=10000^{-2i/d}$:

$$\begin{pmatrix}x'_{2i}\\x'_{2i+1}\end{pmatrix}=\begin{pmatrix}\cos p\theta_i&-\sin p\theta_i\\\sin p\theta_i&\cos p\theta_i\end{pmatrix}\begin{pmatrix}x_{2i}\\x_{2i+1}\end{pmatrix}$$

::math::
**Nghĩa.** Ma trận $\cos,\sin$ này là phép **quay** một điểm trên mặt phẳng. Token ở vị trí $p$ bị quay góc $p\,\theta_i$. Mỗi cặp số $i$ có tốc độ quay riêng, như kim giây, kim phút, kim giờ.

**Vì sao.** Attention chỉ nhìn **góc giữa** hai vector. Quay cả hai thêm cùng một góc thì góc giữa chúng không đổi, nên kết quả chỉ còn phụ thuộc khoảng cách giữa hai token. Nhiều tốc độ quay để phân biệt được cả khoảng cách gần lẫn xa.

**Ví dụ.** Cho mỗi vị trí quay $90°$. Điểm $(1,0)$ ở vị trí 1 thành $(0,1)$, ở vị trí 2 thành $(-1,0)$: lệch nhau $90°$. Hai token ở vị trí 5 và 6 cũng lệch nhau đúng $90°$.
::endmath::

**Phép màu:** xoay $q$ góc $m\theta$ và $k$ góc $n\theta$ thì tích vô hướng chỉ phụ thuộc $(m-n)\theta$. Mã hóa tuyệt đối cho từng token, nhưng attention thấy vị trí **tương đối**. Không thêm tham số, không đổi độ dài vector.

**Tính tay:** $d=2,\theta=1$ rad. $q=k=(1,0)$ ở vị trí 3 và 1: $q'=(\cos3,\sin3)$, $k'=(\cos1,\sin1)$, tích $=\cos(3-1)=\cos2=-0.416$. Ở vị trí 103 và 101 vẫn là $\cos2$.

::play rope::

```python
import numpy as np
def rope(x, pos, base=10000.0):
    """x: (..., n, d) with even d; pos: (n,)"""
    d = x.shape[-1]; theta = base ** (-np.arange(0, d, 2) / d)
    a = np.asarray(pos)[:, None] * theta; c, s = np.cos(a), np.sin(a)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    out[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
    return out

rng = np.random.default_rng(0); q, k = rng.normal(size=(2, 1, 64))
dot = lambda m, n: float((rope(q, [m]) @ rope(k, [n]).T)[0, 0])
print("positions (5, 2):", round(dot(5, 2), 6), " (1005, 1002):", round(dot(1005, 1002), 6), " (5, 3):", round(dot(5, 3), 6))
assert np.isclose(dot(5, 2), dot(1005, 1002)) and np.isclose(np.linalg.norm(rope(q, [7])), np.linalg.norm(q))
```

> **Bẫy triển khai:** có hai cách ghép cặp: kề nhau (0,1),(2,3) và nửa đầu với nửa sau (0,d/2). Trọng số huấn luyện theo cách này mà chạy theo cách kia sẽ ra chữ vô nghĩa. Chuyển đổi giữa hai cách chỉ là hoán vị các chiều.

## Kéo dài ngữ cảnh

Model huấn luyện 8k token, muốn dùng 128k. Các góc xoay ở vị trí 100.000 chưa từng gặp.

| Cách | Ý tưởng |
|---|---|
| Position Interpolation | nén vị trí: $p\to p/s$. Đơn giản nhưng làm mờ khoảng cách gần |
| NTK-aware | tăng base để chỉ nén tần số thấp |
| **YaRN** | giữ tần số cao, nội suy tần số thấp, chỉnh nhiệt độ attention |
| LongRoPE | tìm hệ số riêng cho từng chiều |
| base lớn ngay từ đầu | LLaMA 3 dùng base 500.000 |

```python
d, L, s = 64, 8192, 16
theta = 10000 ** (-np.arange(0, d, 2) / d)
turns = L * theta / (2 * np.pi)                                   # full rotations inside the training window
lo, hi = 1, 32                                                    # YaRN: beta_slow, beta_fast
keep = np.clip((np.log(turns) - np.log(lo)) / (np.log(hi) - np.log(lo)), 0, 1)
yarn = theta * (keep + (1 - keep) / s)
print("dim  turns   scale(PI)  scale(YaRN)")
for i in range(0, d // 2, 4): print(f"{i:3d} {turns[i]:8.1f}   {1/s:.4f}     {yarn[i]/theta[i]:.4f}")
```

Chiều quay nhanh (nhiều vòng) mã hóa quan hệ gần, nên giữ nguyên (hệ số 1). Chiều quay chậm mã hóa vị trí thô, nên nén 16 lần.

## Các biến thể đáng biết

- **p-RoPE / RoPE một phần**: chỉ xoay một phần số chiều; phần còn lại so khớp nội dung không phụ thuộc khoảng cách (GPT-NeoX, Gemma 4, DeepSeek-V4).
- **M-RoPE, 2D-RoPE**: chia chiều cho thời gian, cao, rộng; dùng cho ảnh và video (Qwen-VL).
- **xPos**: thêm hệ số suy giảm để ngoại suy tốt hơn.
- **CoPE, FoPE, PaTH, GRAPE**: vị trí phụ thuộc nội dung, hoặc phép xoay học được.

## Dài trên giấy và dài thật

Cửa sổ 1 triệu token không bảo đảm dùng được cả triệu. **Lost in the middle**: thông tin ở giữa hay bị bỏ qua. Đo bằng needle-in-a-haystack, và khắt khe hơn là RULER, LongBench, HELMET ([[benchmark]]). Bẫy của bài thử kim: câu hỏi thường trùng chữ với cây kim, nên chỉ cần dò từ. [NoLiMa](https://arxiv.org/abs/2502.05167) bỏ sự trùng chữ đó, và ở 32K token, 11 trong 13 model tụt xuống dưới một nửa điểm của chính chúng khi văn bản ngắn.

```quiz
Q: Vì sao RoPE cho vị trí tương đối dù xoay theo vị trí tuyệt đối?
A: Tích vô hướng của hai vector sau khi xoay góc $m\theta$ và $n\theta$ chỉ phụ thuộc hiệu $(m-n)\theta$.
Q: RoPE áp dụng lên Q, K hay V?
A: Chỉ Q và K. V mang nội dung, không cần xoay (trừ các thiết kế dùng chung K và V như CSA của DeepSeek-V4).
Q: YaRN khác Position Interpolation ở đâu?
A: PI nén mọi tần số như nhau; YaRN giữ tần số cao để không mờ quan hệ gần, chỉ nén tần số thấp, và chỉnh nhiệt độ.
Q: Vì sao NoPE vẫn có thể biết thứ tự?
A: Causal mask làm mỗi vị trí thấy số lượng token khác nhau, nên mô hình suy ra được vị trí.
```
