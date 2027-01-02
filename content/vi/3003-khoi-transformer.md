---
id: khoi-transformer
title: Khối Transformer: residual, chuẩn hóa, FFN, SwiGLU
part: 3
level: 2
minutes: 45
prereq: self-attention vi-tri
---
Một khối Transformer có hai việc: **giao tiếp** (attention, giữa các token) và **suy nghĩ** (FFN, riêng từng token). Quanh chúng là residual và chuẩn hóa để chồng được hàng trăm lớp.

## Sơ đồ một khối hiện đại

```text
x ──┬─────────────────────┐
    └► RMSNorm ► Attention ┴►(+)──┬──────────────────┐
                                  └► RMSNorm ► SwiGLU ┴►(+)──► x'
```

$$x\leftarrow x+\text{Attn}(\text{Norm}(x)),\qquad x\leftarrow x+\text{FFN}(\text{Norm}(x))$$

::math::
**Nghĩa.** $x$ là vector của một token. Mỗi bước: chuẩn hóa bản sao, đưa qua lớp, rồi **cộng kết quả vào** $x$. Trước là attention (nhìn token khác), sau là FFN (tự suy nghĩ).

**Vì sao.** Cộng thay vì thay thế nên thông tin cũ không bao giờ bị mất, và gradient luôn có một đường đi thẳng. Chuẩn hóa trước để lớp nào cũng nhận đầu vào cùng cỡ.

**Ví dụ.** Giả sử mỗi lớp chỉ truyền tín hiệu với hệ số 0,1. Mười hai lớp nối tiếp không có phép cộng: $0{,}1^{12}=10^{-12}$, tắt hẳn. Có phép cộng, hệ số là $1+0{,}1$: $1{,}1^{12}\approx3{,}1$, vẫn sống.
::endmath::

::play block::

## Residual: dòng chính

Hãy hình dung một **dòng sông** $d$ chiều chảy từ embedding tới đầu ra. Mỗi lớp đọc từ dòng, tính, rồi **cộng thêm** vào dòng. Không lớp nào ghi đè. Nhờ phép cộng:

- Gradient có đường đi thẳng về lớp đầu.
- Khởi tạo gần 0 thì khối gần như là hàm đồng nhất: mạng sâu bắt đầu như mạng nông.
- Các lớp "nhắn tin" cho nhau qua dòng này; đây là khung nhìn của ngành giải thích mô hình ([[giai-thich]]).

## Chuẩn hóa: ở đâu và loại nào

**LayerNorm**: với mỗi token, trừ trung bình, chia độ lệch chuẩn trên $d$ chiều, rồi co giãn bằng $\gamma,\beta$ học được. Không dùng BatchNorm vì độ dài câu khác nhau và lúc sinh chữ batch có thể là 1.

**RMSNorm** bỏ phần trừ trung bình: $x/\sqrt{\text{mean}(x^2)}\cdot\gamma$. Rẻ hơn, chất lượng tương đương.

| Vị trí | Công thức | Đặc điểm |
|---|---|---|
| Post-norm (2017) | $\text{Norm}(x+f(x))$ | khó huấn luyện khi sâu, cần warmup |
| **Pre-norm** (GPT-2 trở đi) | $x+f(\text{Norm}(x))$ | ổn định; dòng chính không bị chuẩn hóa |
| Sandwich (Gemma 2) | $x+\text{Norm}(f(\text{Norm}(x)))$ | chặn đầu ra lớn |
| Reordered post-norm (OLMo 2) | $x+\text{Norm}(f(x))$ | |
| **QK-Norm** | chuẩn hóa $q,k$ trước khi nhân | chặn điểm attention bùng nổ |
| DeepNorm, ReZero, LayerScale, DyT | điều chỉnh hệ số residual hoặc thay norm bằng tanh | |

## FFN: nơi chứa kiến thức

$$\text{FFN}(x)=W_2\,\phi(W_1x),\qquad \text{SwiGLU}(x)=W_2\big(\text{SiLU}(W_gx)\odot W_1x\big)$$

::math::
**Nghĩa.** $W_1$ hỏi hàng nghìn câu "đầu vào có giống mẫu này không?"; $\phi$ giữ lại mẫu khớp; $W_2$ ghi ra nội dung tương ứng. SwiGLU có thêm nhánh $W_g$ làm cổng, quyết định mở mỗi mẫu bao nhiêu.

**Vì sao.** Nếu bỏ $\phi$ thì $W_2W_1$ chỉ là một ma trận: hai lớp không hơn một. Chỗ "gãy" của $\phi$ mới cho model học được quan hệ kiểu nếu–thì.

**Ví dụ.** Với ReLU: độ khớp $(2,-1)$ thành $(2,0)$, mẫu thứ hai tắt. Với SwiGLU: nội dung là 2; cổng 3 cho $\text{SiLU}(3)=2{,}86$, ra 5,7; cổng $-3$ cho $-0{,}14$, ra $-0{,}28$, gần như đóng.
::endmath::

FFN gốc nở ra $4d$ rồi co lại. **SwiGLU** thêm một nhánh cổng; để giữ số tham số, dùng $\frac23\cdot4d\approx2.67d$.

Có thể xem FFN như bộ nhớ key–value (Geva 2021): mỗi hàng của $W_1$ là một mẫu cần nhận ra, mỗi cột của $W_2$ là nội dung ghi vào dòng chính khi mẫu đó khớp. FFN chiếm khoảng 2/3 tham số, và chính là chỗ được thay bằng [[moe]].

```python
import numpy as np
rng = np.random.default_rng(0)
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
def rmsnorm(x, g=1.0): return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6) * g
def layernorm(x): return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)
silu = lambda z: z / (1 + np.exp(-z))

class Block:
    def __init__(self, d, h, scale=1.0):
        self.h, m = h, int(8 * d / 3)
        self.qkv = rng.normal(0, d ** -.5, (3, d, d)); self.o = rng.normal(0, scale * d ** -.5, (d, d))
        self.g, self.up = rng.normal(0, d ** -.5, (2, d, m)); self.down = rng.normal(0, scale * m ** -.5, (m, d))
    def attn(self, x):
        n, d = x.shape; q, k, v = ((x @ W).reshape(n, self.h, -1).swapaxes(0, 1) for W in self.qkv)
        s = q @ k.swapaxes(1, 2) / (d // self.h) ** .5
        s = np.where(np.tril(np.ones((n, n), bool)), s, -np.inf)
        return (softmax(s) @ v).swapaxes(0, 1).reshape(n, d) @ self.o
    def ffn(self, x): return (silu(x @ self.g) * (x @ self.up)) @ self.down
    def pre(self, x): x = x + self.attn(rmsnorm(x)); return x + self.ffn(rmsnorm(x))
    def bare(self, x): return self.ffn(self.attn(x))                         # no residual, no norm

d, L = 64, 32
x0 = rng.normal(size=(10, d))
for name, scale in [("bare", 1), ("pre", 1), ("pre", (2 * L) ** -.5)]:
    x = x0
    for _ in range(L): x = getattr(Block(d, 4, scale), name)(x)
    print(f"{name:5s} output scale {scale:.2f}: rms after {L} layers = {np.sqrt((x ** 2).mean()):.3g}")
```

Không residual, không norm: tín hiệu chết. Pre-norm giữ được tín hiệu, và chia hệ số $1/\sqrt{2L}$ giữ nó gần như không phình.

## Đếm tham số

Mỗi khối: attention $4d^2$, FFN $\approx8d^2$, tổng $\approx12d^2$. GPT-2 small: $d=768$, 12 lớp: $12\cdot12\cdot768^2\approx85$ triệu, cộng embedding $50257\cdot768\approx39$ triệu, ra 124 triệu.

```python
def count(d, layers, vocab, ctx, ffn=4):
    block = 4 * d * d + 4 * d + 2 * ffn * d * d + (ffn + 1) * d + 4 * d         # weights + biases + two LayerNorms
    return vocab * d + ctx * d + layers * block + 2 * d                        # output head shares the embedding
print(f"GPT-2 small: {count(768, 12, 50257, 1024):,}")
assert count(768, 12, 50257, 1024) == 124_439_808
```

## Đầu ra

Sau lớp cuối: norm, rồi nhân với ma trận $d\times V$ để ra logit. **Weight tying** dùng chung ma trận này với embedding; model nhỏ hay dùng, model lớn thường tách riêng.

```quiz
Q: Attention và FFN phân công thế nào?
A: Attention chuyển thông tin giữa các token; FFN xử lý phi tuyến từng token độc lập.
Q: Vì sao pre-norm dễ huấn luyện hơn post-norm?
A: Dòng residual không bị chuẩn hóa chặn lại nên gradient có đường đồng nhất thẳng về đầu.
Q: Vì sao SwiGLU thường dùng bề rộng $\frac83d$ thay vì $4d$?
A: SwiGLU có ba ma trận thay vì hai; giảm bề rộng 2/3 để số tham số bằng FFN thường.
Q: QK-Norm giải quyết vấn đề gì?
A: Chặn độ lớn của $q$ và $k$ để điểm attention không bùng nổ và softmax không bão hòa.
Q: Vì sao Transformer dùng LayerNorm thay vì BatchNorm?
A: LayerNorm tính riêng từng token, không phụ thuộc batch hay độ dài câu, nên lúc huấn luyện và lúc sinh giống nhau.
```
