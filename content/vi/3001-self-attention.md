---
id: self-attention
title: Self-attention, từng con số một
part: 3
level: 2
minutes: 60
prereq: seq2seq dai-so
---
Self-attention: mỗi token nhìn mọi token khác trong cùng câu và tự viết lại mình dựa trên những gì thấy được. Bài này tính tay trọn vẹn một ví dụ, rồi mới viết code.

## Trực giác: tra từ điển mềm

Trong từ điển Python, `d[key]` chỉ trả về khi khóa khớp chính xác. Attention là phiên bản mềm: mỗi khóa khớp một phần, kết quả là **trung bình có trọng số** các giá trị.

Mỗi token $x_i$ sinh ra ba vector qua ba ma trận học được:

- **Query** $q_i=x_iW_Q$: "tôi đang tìm gì?"
- **Key** $k_i=x_iW_K$: "tôi có gì để người khác tìm?"
- **Value** $v_i=x_iW_V$: "nếu được chọn, tôi đưa ra thông tin gì?"

Ví dụ: trong "con mèo không ăn vì **nó** no", query của "nó" hỏi "danh từ chỉ con vật ở phía trước"; key của "mèo" trả lời khớp; value của "mèo" chảy vào biểu diễn của "nó".

Tách key khỏi value vì thứ dùng để **tìm** khác với thứ cần **lấy**. Tách query khỏi key vì quan hệ không đối xứng: "nó" cần "mèo", nhưng "mèo" không cần "nó".

$$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

::math::
**Nghĩa.** $QK^\top$ là bảng điểm: hàng là token đang hỏi, cột là token được nhìn, số lớn là hợp nhau. Softmax đổi mỗi hàng thành tỉ lệ cộng lại bằng 1. Nhân với $V$ là **trộn thông tin** theo tỉ lệ đó.

**Vì sao.** Tích vô hướng lớn khi hai vector cùng hướng, nên đo được độ hợp. Nó là tổng của $d_k$ số nên tự phình lên cỡ $\sqrt{d_k}$; chia đi để đưa về thang bình thường. Không chia thì softmax dồn hết vào một chỗ và model gần như ngừng học.

**Ví dụ.** $d_k=64$, hai điểm thô 16 và 8. Chia $\sqrt{64}=8$ được 2 và 1, softmax ra 73% và 27%. Không chia: 99,97% và 0,03%, token thứ hai coi như không tồn tại.
::endmath::

## Tính tay với 3 token

Cho sẵn (đã nhân $W$), $d_k=2$:

| Token | q | k | v |
|---|---|---|---|
| A | (1, 0) | (1, 0) | (10, 0) |
| B | (0, 1) | (0, 1) | (0, 10) |
| C | (1, 1) | (1, 1) | (5, 5) |

**Bước 1, chấm điểm cho C:** $q_C\cdot k_A=1$, $q_C\cdot k_B=1$, $q_C\cdot k_C=2$.

**Bước 2, chia $\sqrt2$:** $0.707,\ 0.707,\ 1.414$.

**Bước 3, softmax:** $e^{0.707}=2.028$, $e^{1.414}=4.113$; tổng $8.169$; trọng số $0.248,\ 0.248,\ 0.503$.

**Bước 4, trộn:** $0.248(10,0)+0.248(0,10)+0.503(5,5)=(5,5)$.

Làm cho cả A, B, C cùng lúc chính là phép nhân ma trận.

::play attention::

```python
import numpy as np
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

def attention(Q, K, V, mask=None):
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(K.shape[-1])      # (n, n): row i = where token i looks
    if mask is not None: scores = np.where(mask, scores, -np.inf)
    A = softmax(scores)
    return A @ V, A

Q = K = np.array([[1., 0], [0, 1], [1, 1]]); V = np.array([[10., 0], [0, 10], [5, 5]])
out, A = attention(Q, K, V); print(A.round(3)); print(out.round(2))
assert np.allclose(A[2], [.248, .248, .503], atol=1e-3)

causal = np.tril(np.ones((3, 3), bool))                         # token i may only see j <= i
print("causal:\n", attention(Q, K, V, causal)[1].round(3))
```

## Vì sao chia cho $\sqrt{d_k}$

Nếu các thành phần của $q,k$ độc lập, trung bình 0, phương sai 1 thì $q\cdot k$ có phương sai $d_k$. Với $d_k=512$, điểm dao động cỡ ±22; softmax dồn gần hết vào một ô và gradient gần bằng 0. Chia cho $\sqrt{d_k}$ đưa phương sai về 1.

```python
rng = np.random.default_rng(0)
for d in (4, 64, 1024):
    q, k = rng.normal(size=(500, d)), rng.normal(size=(500, 10, d))
    s = np.einsum("bd,bnd->bn", q, k)
    grad = lambda a: (a * (1 - a)).mean()                        # size of the softmax derivative
    print(f"d={d:5d}  max weight: raw {softmax(s).max(1).mean():.3f}, scaled {softmax(s / d**.5).max(1).mean():.3f}"
          f"   gradient: raw {grad(softmax(s)):.4f}, scaled {grad(softmax(s / d**.5)):.4f}")
```

## Mặt nạ

- **Causal mask**: đặt điểm của tương lai thành $-\infty$ **trước** softmax. Nhờ vậy huấn luyện được mọi vị trí cùng lúc mà không nhìn trộm đáp án.
- **Padding mask**: bỏ qua token đệm.

> **Bẫy:** nhân trọng số với 0 **sau** softmax là sai: tổng không còn bằng 1 và thông tin tương lai đã ảnh hưởng tới mẫu số.

## Nhiều đầu

Một đầu chỉ cho mỗi token một phân phối chú ý. Muốn cùng lúc tìm chủ ngữ, từ ngay trước và dấu ngoặc mở, cần nhiều đầu. Chia $d$ chiều thành $h$ phần $d/h$, mỗi phần chú ý riêng, ghép lại rồi nhân $W_O$. Tổng chi phí gần như không đổi.

```python
class MultiHeadAttention:
    def __init__(self, d, h, rng):
        assert d % h == 0
        self.h = h; self.WQ, self.WK, self.WV, self.WO = rng.normal(0, d ** -.5, (4, d, d))
    def split(self, X):                                           # (n, d) -> (h, n, d/h)
        n, d = X.shape; return X.reshape(n, self.h, d // self.h).swapaxes(0, 1)
    def __call__(self, X, context=None, mask=None):
        C = X if context is None else context                     # cross-attention: K, V come from elsewhere
        out, self.A = attention(self.split(X @ self.WQ), self.split(C @ self.WK), self.split(C @ self.WV), mask)
        n = len(X); return out.swapaxes(0, 1).reshape(n, -1) @ self.WO

mha = MultiHeadAttention(16, 4, rng); X = rng.normal(size=(6, 16))
Y = mha(X, mask=np.tril(np.ones((6, 6), bool)))
print("in", X.shape, "out", Y.shape, "attention", mha.A.shape)
X2 = X.copy(); X2[5] += 10                                        # change the LAST token ...
assert np.allclose(mha(X2, mask=np.tril(np.ones((6, 6), bool)))[:5], Y[:5])      # ... earlier outputs do not move
print("cross:", mha(X, context=rng.normal(size=(9, 16))).shape, mha.A.shape)
```

## Ba cách dùng

| Kiểu | Q từ | K, V từ | Dùng ở |
|---|---|---|---|
| Self (hai chiều) | câu này | câu này | encoder, BERT |
| Self (nhân quả) | câu này | câu này, chỉ quá khứ | GPT |
| Cross | decoder | encoder | dịch, T5, Whisper, một số mô hình đa phương thức |

## Chi phí

Với chuỗi dài $n$: thời gian $O(n^2d)$, bộ nhớ ma trận chú ý $O(n^2)$ mỗi đầu. Tăng ngữ cảnh 10 lần thì phần này tăng 100 lần.

- **FlashAttention** không đổi phép toán, chỉ chia khối để không ghi ma trận $n\times n$ ra bộ nhớ chính: bộ nhớ về $O(n)$, nhanh hơn vài lần, kết quả **chính xác**.
- Muốn thật sự giảm $n^2$ phải đổi thuật toán: [[sparse-attention]], [[tuyen-tinh]].

## Điều attention không làm được một mình

1. **Không biết thứ tự.** Hoán vị đầu vào thì đầu ra hoán vị theo. Cần [[vi-tri]].
2. **Chỉ trộn, không tính.** Đầu ra là tổng có trọng số các value; phần biến đổi phi tuyến do FFN lo ([[khoi-transformer]]).

```quiz
Q: Vì sao cần ba phép chiếu Q, K, V riêng thay vì dùng thẳng $X$?
A: Để quan hệ được bất đối xứng (Q khác K), và để thứ dùng để tìm (K) khác với thứ mang về (V). Dùng thẳng $X$ thì mỗi token chủ yếu giống chính nó nhất.
Q: Điều gì xảy ra nếu bỏ $\sqrt{d_k}$ khi $d_k$ lớn?
A: Điểm có phương sai $d_k$, softmax bão hòa thành gần one-hot, gradient gần 0 nên học rất chậm.
Q: Causal mask đặt trước hay sau softmax? Vì sao?
A: Trước, bằng $-\infty$. Như vậy trọng số vẫn có tổng bằng 1 và tương lai không ảnh hưởng tới mẫu số.
Q: Multi-head với $h$ đầu có đắt gấp $h$ lần một đầu không?
A: Không. Mỗi đầu chỉ có $d/h$ chiều nên tổng phép tính gần như bằng một đầu $d$ chiều.
Q: FlashAttention có phải attention xấp xỉ không?
A: Không. Kết quả chính xác; nó chỉ sắp xếp tính toán theo khối để giảm đọc ghi bộ nhớ.
```
