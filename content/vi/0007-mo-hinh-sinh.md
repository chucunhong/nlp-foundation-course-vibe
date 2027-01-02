---
id: mo-hinh-sinh
title: Các họ mô hình sinh: tự hồi quy, VAE, GAN, năng lượng, khuếch tán
part: 0
level: 3
minutes: 45
prereq: xac-suat mang-noron
---
LLM là **một** cách học phân phối $p(x)$. Các cách khác vẫn sống trong ảnh, tiếng nói, mô hình ngôn ngữ khuếch tán, và nhiều mẹo của LLM lấy từ chúng.

## Bản đồ

| Họ | Ý | Tính được $p(x)$? | Sinh mẫu | Với chữ |
|---|---|---|---|---|
| **Tự hồi quy** | $\prod_tp(x_t\mid x_{<t})$ | có, chính xác | tuần tự, chậm | GPT |
| **VAE** | biến ẩn $z$, tối ưu cận dưới | chỉ có cận | một lượt | dễ sập; VQ-VAE cho token ảnh, tiếng |
| **GAN** | người vẽ đấu với người soi | không | một lượt | khó, vì chữ rời rạc |
| **Dòng chuẩn hóa** | biến đổi khả nghịch từ nhiễu | có | một lượt | ít dùng |
| **Năng lượng** (EBM) | $p(x)=e^{-E(x)}/Z$ | không, $Z$ khó tính | MCMC | chấm lại câu, ràng buộc toàn cục |
| **Khuếch tán, flow matching** | gỡ nhiễu từng bước | cận hoặc qua ODE | vài đến vài chục bước | [[diffusion-lm]] |

Mỗi họ phải trả giá ở một chỗ: tính xác suất, tốc độ sinh, hay độ ổn định khi học.

## VAE và cận dưới ELBO

Muốn cực đại $\log p(x)=\log\int p(z)p(x\mid z)\,dz$ nhưng tích phân không tính được. Đưa vào $q(z\mid x)$ tùy ý:

$$\log p(x)=\underbrace{\mathbb E_q[\log p(x\mid z)]-D_{KL}(q\,\|\,p(z))}_{\text{ELBO}}+\underbrace{D_{KL}(q\,\|\,p(z\mid x))}_{\ge0}$$

::math::
**Nghĩa.** $z$ là nguyên nhân ẩn, $q$ là phỏng đoán của ta về $z$. ELBO gồm hai phần: dựng lại $x$ từ $z$ tốt tới đâu, trừ đi mức $q$ đi xa khỏi niềm tin ban đầu $p(z)$.

**Vì sao.** Phần cuối cùng là một KL nên không bao giờ âm. Bỏ nó đi thì ELBO luôn **nhỏ hơn hoặc bằng** $\log p(x)$. Thứ cần tối đa không tính được, nhưng đẩy cái sàn lên thì nó cũng bị đội lên theo.

**Ví dụ.** Trong ví dụ $x=2$ bên dưới. Đoán đúng, $q=\mathcal N(1,\frac12)$: dựng lại $-1{,}669$, trừ KL $0{,}597$, ra $-2{,}266$, bằng đúng $\log p(2)$. Đoán lười, $q=\mathcal N(0,1)$: KL bằng 0 nhưng dựng lại tệ, ELBO chỉ $-3{,}419$.
::endmath::

Tăng ELBO vừa làm model khớp dữ liệu, vừa kéo $q$ về hậu nghiệm thật.

**Tính tay.** $z\sim\mathcal N(0,1)$, $x\mid z\sim\mathcal N(z,1)$, quan sát $x=2$. Khi đó $x\sim\mathcal N(0,2)$ nên $\log p(2)=-\tfrac12\log(4\pi)-1=-2{,}266$. Hậu nghiệm là $\mathcal N(1,\tfrac12)$. Đặt $q$ đúng bằng nó thì ELBO bằng $\log p$; mọi $q$ khác cho số nhỏ hơn.

```python
import numpy as np
def elbo(m, v, x=2.):                                            # q = N(m, v); prior N(0,1); likelihood N(x; z, 1)
    recon = -.5 * np.log(2 * np.pi) - .5 * ((x - m) ** 2 + v)    # E_q[log p(x|z)] in closed form
    return recon - .5 * (v + m * m - 1 - np.log(v))              # minus KL(q || prior)
logp = -.5 * np.log(2 * np.pi * 2) - 2 ** 2 / 4
for name, m, v in (("true posterior", 1, .5), ("right mean, too wide", 1, 1.), ("ignores x (= prior)", 0, 1.)): print(f"{name:22s} ELBO {elbo(m, v):.3f}   gap {logp - elbo(m, v):.3f}")
print(f"log p(x) = {logp:.3f}"); assert abs(elbo(1, .5) - logp) < 1e-9
```

Để có gradient qua phép lấy mẫu, viết $z=\mu+\sigma\epsilon$ với $\epsilon\sim\mathcal N(0,1)$ (**mẹo tái tham số**).

> **Bẫy: sập hậu nghiệm.** Nếu decoder là một mô hình ngôn ngữ mạnh, nó tự viết được câu mà không cần $z$; cách rẻ nhất để giảm KL là cho $q=p(z)$, và $z$ thành vô nghĩa. Cách chữa: tăng dần trọng số KL, làm yếu decoder, hoặc dùng mã rời rạc như **VQ-VAE** ([[da-phuong-thuc]], [[tieng-noi]]).

## Gumbel: lấy mẫu rời rạc mà vẫn có gradient

Cộng nhiễu Gumbel $g=-\log(-\log u)$ vào logit rồi lấy argmax thì được **đúng** một mẫu từ softmax (**Gumbel-max**). Thay argmax bằng softmax nhiệt độ $\tau$ (**Gumbel-softmax**, 2016) thì khả vi: $\tau\to0$ gần one-hot nhưng gradient dao động mạnh, $\tau$ lớn thì mượt nhưng lệch.

```python
rng = np.random.default_rng(0); z = np.log(np.array([.6, .3, .1]))
sm = lambda x: np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)
g = rng.gumbel(size=(100_000, 3)); pick = (z + g).argmax(1)
print("Gumbel-max frequencies:", np.bincount(pick) / len(pick), " target [0.6 0.3 0.1]")
for tau in (5., 1., .1): s = sm((z + g) / tau); print(f"tau {tau}: one sample {s[0].round(3)}   average largest entry {s.max(1).mean():.3f}")
assert np.allclose(np.bincount(pick) / len(pick), [.6, .3, .1], atol=.01)
```

::play gumbel::

Dùng ở đâu: học chọn chuyên gia, học mặt nạ, và sinh chữ nhanh (cộng nhiễu một lần rồi lấy top-k cho mẫu **không lặp lại**). Watermark kiểu Gumbel của Aaronson cũng dựa trên phép này.

## GAN, và vì sao chữ làm khó nó

$\min_G\max_D\ \mathbb E[\log D(x)]+\mathbb E[\log(1-D(G(\epsilon)))]$. Gradient phải chảy từ người soi qua mẫu về người vẽ. Với ảnh thì được; với chữ, bước chọn token cắt đứt gradient. **SeqGAN** (2016) dùng REINFORCE với điểm của người soi làm phần thưởng. Kết quả thua huấn luyện hợp lý cực đại cả về chất lượng lẫn độ đa dạng, vì **sập mode**: người vẽ chỉ lặp vài câu an toàn. Nhưng cấu trúc "model sinh + model chấm + REINFORCE" chính là khung của RLHF ([[can-chinh]]).

::math::
**Nghĩa.** $D(x)$ là xác suất người soi cho rằng $x$ là hàng thật. $G(\epsilon)$ là hàng giả vẽ từ nhiễu. Người soi muốn tổng **lớn**: hàng thật được gần 1, hàng giả gần 0. Người vẽ muốn tổng đó **nhỏ**.

**Vì sao.** Hai người dùng chung một con số nhưng kéo ngược nhau, nên ai cũng phải giỏi lên. Dùng $\log$ vì đây chính là loss phân loại thật/giả đổi dấu.

**Ví dụ.** Người soi giỏi: hàng thật 0,9, hàng giả 0,1: $\ln0{,}9+\ln0{,}9=-0{,}21$. Khi hàng giả giống hệt, người soi chỉ biết đoán 0,5: $2\ln0{,}5=-1{,}39$. Đó là chỗ người vẽ muốn tới.
::endmath::

## Mô hình năng lượng

Gán cho **cả câu** một điểm $E(x)$ tùy ý, không cần phân tích theo từng token. Rất hợp với ràng buộc toàn cục ("câu phải chứa từ *mèo*"), nhưng $Z=\sum_xe^{-E(x)}$ thì không tính nổi. **Metropolis–Hastings** tránh được $Z$: đề nghị sửa một chỗ, chấp nhận với xác suất $\min(1,e^{E(x)-E(x')})$; tỉ số làm $Z$ triệt tiêu.

::math::
**Nghĩa.** $E(x)$ là "độ khó chịu" của câu: càng thấp càng hợp. $x$ là câu hiện tại, $x'$ là câu sau khi sửa thử một chỗ. Công thức cho biết có nhận bản sửa không.

**Vì sao.** Sửa cho tốt hơn thì luôn nhận. Sửa làm tệ đi vẫn nhận **đôi khi**, để không kẹt ở câu tạm được đầu tiên. $Z$ có mặt ở cả tử lẫn mẫu nên biến mất, vì vậy không cần tính nó.

**Ví dụ.** Từ $E=3$ xuống $2$: $e^1>1$, nhận chắc chắn. Từ $2$ lên $3$: nhận với xác suất $e^{-1}=37\%$. Từ $2$ lên $7$: $0{,}7\%$.
::endmath::

```python
import itertools
V = ["con", "mèo", "chó", "ngủ", "ăn"]; B = np.full((5, 5), .02)                 # a tiny bigram language model
for a, b, p in [(0, 1, .45), (0, 2, .45), (1, 3, .5), (1, 4, .4), (2, 3, .5), (2, 4, .4), (3, 0, .5), (4, 0, .5)]: B[a, b] = p
def energy(s): return -sum(np.log(B[a, b]) for a, b in zip(s, s[1:])) + 3. * (1 not in s)       # soft rule: mention the cat
S = list(itertools.product(range(5), repeat=3)); p = np.exp([-energy(s) for s in S]); p /= p.sum()   # exact answer, by brute force
x, count, T = [0, 1, 3], {}, 30_000
for i, w, u in zip(rng.integers(3, size=T).tolist(), rng.integers(5, size=T).tolist(), rng.random(T).tolist()):
    y = list(x); y[i] = w                                                        # propose changing one word
    if u < np.exp(energy(x) - energy(y)): x = y
    count[tuple(x)] = count.get(tuple(x), 0) + 1
for i in np.argsort(-p)[:4]: print(f"{' '.join(V[k] for k in S[i]):14s} exact {p[i]:.3f}   MCMC {count.get(S[i], 0) / T:.3f}")
```

Học EBM thường tránh $Z$ bằng **NCE**: phân biệt mẫu thật với mẫu nhiễu. Đó là gốc của negative sampling ([[word-embedding]]) và InfoNCE ([[dense-retrieval]]).

## Khuếch tán và flow matching

Khuếch tán học gỡ nhiễu từng chút. **Flow matching** (2022) đơn giản hơn: nối nhiễu $x_0$ với dữ liệu $x_1$ bằng đường thẳng $x_t=(1-t)x_0+tx_1$, rồi cho mạng học vận tốc $v(x_t,t)\approx x_1-x_0$. Khi sinh: đi theo vận tốc từ $t=0$ tới $1$.

```python
x1, w = np.array([-2., 1.]), np.array([.3, .7])                                  # data: two points with weights 0.3 and 0.7
def velocity(x, t):                                                              # the ideal network: E[x1 - x0 | x_t = x], in closed form here
    r = w * np.exp(-(x[:, None] - t * x1) ** 2 / (2 * (1 - t) ** 2)); r /= r.sum(1, keepdims=True)
    return (r * (x1 - (x[:, None] - t * x1) / (1 - t))).sum(1)
for steps in (1, 2, 5, 50):
    x = rng.normal(size=20_000)
    for i in range(steps): x = x + velocity(x, i / steps) / steps
    print(f"{steps:2d} steps: near -2: {np.mean(abs(x + 2) < .3):.2f}   near +1: {np.mean(abs(x - 1) < .3):.2f}   lost in between: {np.mean((abs(x + 2) >= .3) & (abs(x - 1) >= .3)):.2f}")
```

Một bước cho **trung bình** của dữ liệu, một giá trị không tồn tại; cần vài bước để tách hai đỉnh. Chưng cất (consistency models) nhằm rút lại còn 1–4 bước.

```quiz
Q: Khoảng cách giữa $\log p(x)$ và ELBO bằng gì?
A: $D_{KL}(q(z\mid x)\,\|\,p(z\mid x))$; bằng 0 khi $q$ đúng là hậu nghiệm.
Q: Sập hậu nghiệm là gì, và khi nào hay xảy ra?
A: Biến ẩn bị bỏ qua vì decoder đủ mạnh để tự sinh dữ liệu; KL về 0 và $z$ không mang thông tin.
Q: Vì sao GAN khó dùng cho chữ?
A: Chọn token là phép rời rạc nên gradient của người soi không truyền về người vẽ được.
Q: Vì sao Metropolis–Hastings không cần $Z$?
A: Nó chỉ dùng tỉ số xác suất hai câu, trong đó $Z$ triệt tiêu.
```
