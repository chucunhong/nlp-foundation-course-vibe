---
id: xac-suat
title: Xác suất, entropy, cross-entropy, perplexity, KL
part: 0
level: 1
minutes: 35
---
Mọi mô hình ngôn ngữ, từ đếm n-gram đến GPT, đều làm một việc: cho một đoạn chữ, trả về **phân phối xác suất của token kế tiếp**. Bài này xây bộ từ vựng để nói phân phối đó tốt hay xấu.

## Trực giác: đo sự bất ngờ

Một sự kiện có xác suất $p$ gây ra độ bất ngờ $-\log_2 p$ bit. Sự kiện chắc chắn ($p=1$) bất ngờ 0 bit. Sự kiện $p=1/8$ bất ngờ 3 bit, đúng bằng số câu hỏi có/không cần để tìm ra nó trong 8 khả năng đều nhau.

**Entropy** là độ bất ngờ trung bình khi sự kiện thật sự sinh ra từ $p$:

$$H(p) = -\sum_x p(x)\log p(x)$$

**Cross-entropy** là độ bất ngờ trung bình khi dữ liệu sinh từ $p$ nhưng bạn dự đoán bằng $q$:

$$H(p,q) = -\sum_x p(x)\log q(x)$$

**KL divergence** là phần bất ngờ dư ra vì dùng sai phân phối:

$$D_{KL}(p\|q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = H(p,q) - H(p) \ge 0$$

## Ví dụ tính tay

Sau "con mèo đuổi con", dữ liệu thật là $p=(\text{chuột}: 0.5,\ \text{chó}: 0.25,\ \text{chim}: 0.25)$.

- $H(p) = 0.5\cdot1 + 0.25\cdot2 + 0.25\cdot2 = 1.5$ bit.
- Mô hình đoán đều $q=(1/3,1/3,1/3)$: $H(p,q)=\log_2 3 \approx 1.585$ bit.
- $D_{KL}(p\|q) \approx 0.085$ bit. Đó là cái giá của việc đoán đều.

```python
import numpy as np

def entropy(p):
    p = np.asarray(p, float); nz = p > 0          # 0*log(0) is defined as 0
    return -(p[nz] * np.log2(p[nz])).sum()

def cross_entropy(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float); nz = p > 0
    return -(p[nz] * np.log2(q[nz])).sum()

def kl(p, q):
    return cross_entropy(p, q) - entropy(p)

p, q = [.5, .25, .25], [1/3] * 3
print(f"H(p)={entropy(p):.3f}  H(p,q)={cross_entropy(p, q):.3f}  KL(p||q)={kl(p, q):.3f}  KL(q||p)={kl(q, p):.3f}")
assert abs(entropy(p) - 1.5) < 1e-9
```

Hai giá trị KL ở cuối khác nhau: KL **không đối xứng**. Điều này quyết định hành vi của nhiều phương pháp huấn luyện:

| Hướng | Tên | Phạt nặng khi | Hệ quả |
|---|---|---|---|
| $D_{KL}(p\|q)$ | thuận (forward) | $q\approx0$ ở nơi $p>0$ | $q$ phủ hết mọi đỉnh của $p$, chấp nhận lan ra chỗ thừa |
| $D_{KL}(q\|p)$ | ngược (reverse) | $q>0$ ở nơi $p\approx0$ | $q$ co vào một vài đỉnh, tránh nói điều $p$ không nói |

Chưng cất kiểu cổ điển dùng KL thuận. MiniLLM, on-policy distillation và phần phạt trong RLHF dùng KL ngược.

## Softmax: từ điểm số đến xác suất

Mạng nơ-ron trả về **logit** $z_i$ là số thực bất kỳ. Softmax biến chúng thành phân phối:

$$p_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$$

$T$ là nhiệt độ. $T\to0$ thành chọn cái lớn nhất, $T\to\infty$ thành phân phối đều. Cộng cùng một hằng số vào mọi logit không đổi kết quả, nên khi cài đặt ta trừ đi giá trị lớn nhất để tránh tràn số.

::play sampling::

## Loss của mô hình ngôn ngữ

Trong huấn luyện, $p$ là phân phối dồn hết vào token đúng, nên cross-entropy rút gọn thành $-\log q(\text{token đúng})$. Lấy trung bình trên $N$ token rồi mũ lên thì được **perplexity**:

$$\text{PPL} = \exp\Big(-\frac1N\sum_{t=1}^N \ln q(x_t\mid x_{<t})\Big)$$

Đọc là: trung bình mô hình đang phân vân giữa bao nhiêu lựa chọn đều nhau. PPL = 20 nghĩa là khó ngang với tung xúc xắc 20 mặt.

```python
def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    e = np.exp(z - z.max(-1, keepdims=True))      # subtracting the max avoids overflow
    return e / e.sum(-1, keepdims=True)

def lm_loss(logits, targets):
    """logits: (N, V), targets: (N,) token ids. Returns mean loss in nats."""
    p = softmax(logits)
    return -np.log(p[np.arange(len(targets)), targets]).mean()

rng = np.random.default_rng(0)
V = 1000
logits = rng.normal(size=(200, V)) * 0.01          # an untrained model: nearly uniform
targets = rng.integers(0, V, 200)
loss = lm_loss(logits, targets)
print(f"loss={loss:.3f}  ln(V)={np.log(V):.3f}  perplexity={np.exp(loss):.1f}")
assert abs(loss - np.log(V)) < 0.05
```

> **Mẹo kiểm tra:** loss lúc mới khởi tạo phải xấp xỉ $\ln V$. Nếu lệch nhiều thì mô hình hoặc dữ liệu có lỗi. Với từ vựng 50.257 của GPT-2, con số này là 10,82.

> **Bẫy:** không so sánh perplexity giữa hai mô hình dùng tokenizer khác nhau, vì đơn vị "một token" không giống nhau. Hãy đổi sang **bits-per-byte**: tổng loss (bit) chia tổng số byte UTF-8.

## Các biến thể và họ hàng

- **Jensen–Shannon**: $\frac12D_{KL}(p\|m)+\frac12D_{KL}(q\|m)$ với $m=\frac{p+q}2$. Đối xứng và bị chặn.
- **Mutual information**: $I(X;Y)=D_{KL}(p(x,y)\|p(x)p(y))$. Biết $Y$ thì giảm được bao nhiêu bất ngờ về $X$. **PMI** là giá trị tại một cặp cụ thể, dùng trong [[word-embedding]].
- **Label smoothing**: thay nhãn 0/1 bằng $1-\epsilon$ và $\epsilon/V$ để mô hình bớt tự tin.
- **Focal loss**: nhân thêm $(1-q)^\gamma$ để bớt chú ý mẫu dễ.
- **Rényi, total variation, Wasserstein**: cách khác để đo khoảng cách giữa hai phân phối.

## Ước lượng tham số: MLE và MAP

**MLE** chọn tham số làm dữ liệu có xác suất cao nhất. Điều này tương đương cực tiểu cross-entropy, nên "huấn luyện LLM" chính là MLE. **MAP** nhân thêm phân phối tiên nghiệm của tham số; tiên nghiệm Gauss cho ra weight decay L2.

```quiz
Q: Vì sao cực tiểu cross-entropy $H(p,q)$ theo $q$ cũng là cực tiểu $D_{KL}(p\|q)$?
A: Vì $H(p,q)=H(p)+D_{KL}(p\|q)$ và $H(p)$ không phụ thuộc $q$.
Q: Mô hình có từ vựng 32.000 token cho loss 10,4 ngay lúc khởi tạo. Có đáng lo không?
A: Không. $\ln 32000\approx10{,}37$, đúng mức đoán đều.
Q: KL ngược $D_{KL}(q\|p)$ khiến $q$ có xu hướng gì?
A: Co vào một vài đỉnh của $p$ (mode-seeking), vì bị phạt nặng khi đặt xác suất vào nơi $p$ gần 0.
Q: Vì sao không so perplexity giữa hai mô hình khác tokenizer? Thay bằng gì?
A: Vì chia trung bình trên số token, mà mỗi tokenizer cắt ra số token khác nhau. Dùng bits-per-byte.
```
