---
id: toi-uu
title: Tối ưu hóa: từ SGD đến AdamW và Muon
part: 0
level: 2
minutes: 40
prereq: mang-noron
---
Backprop cho biết hướng dốc. Bộ tối ưu quyết định **bước đi thế nào**. Mỗi thế hệ sửa một điểm yếu của thế hệ trước.

## Dòng tiến hóa

**SGD**: $\theta \leftarrow \theta - \eta g$. Trong thung lũng hẹp nó nảy qua nảy lại giữa hai vách mà tiến rất chậm dọc đáy.

**Momentum** (1964): giữ vận tốc $m\leftarrow\beta m+g$. Dao động triệt tiêu nhau, hướng nhất quán cộng dồn. **Nesterov** tính gradient tại điểm sắp tới.

**AdaGrad → RMSProp**: chia cho căn trung bình bình phương gradient, để mỗi tham số có bước riêng. AdaGrad cộng dồn mãi nên bước teo dần; RMSProp dùng trung bình trượt.

**Adam** (2014) = momentum + RMSProp + hiệu chỉnh thiên lệch:

$$m\leftarrow\beta_1m+(1-\beta_1)g,\quad v\leftarrow\beta_2v+(1-\beta_2)g^2,\quad \theta\leftarrow\theta-\eta\frac{m/(1-\beta_1^t)}{\sqrt{v/(1-\beta_2^t)}+\epsilon}$$

::math::
**Nghĩa.** $m$ là **hướng** trung bình của các gradient gần đây. $v$ là trung bình của gradient bình phương, tức **độ lớn**. Bước đi là hướng chia cho độ lớn, nhân $\eta$. ($\leftarrow$ nghĩa là "cập nhật thành"; $\beta$ là phần nhớ cái cũ.)

**Vì sao.** Chia cho $\sqrt v$ để tham số có gradient to bị hãm, gradient bé được đẩy, nên mọi tham số đi những bước cỡ như nhau. $m,v$ bắt đầu từ 0 nên mấy bước đầu bị nhỏ giả; chia cho $1-\beta^t$ để bù. $\epsilon$ chỉ để tránh chia cho 0.

**Ví dụ.** Bước đầu tiên, $g=0{,}01$, $\beta_1=0{,}9$, $\beta_2=0{,}999$: $m=0{,}001$, bù thành $0{,}01$; $v=10^{-7}$, bù thành $10^{-4}$, căn là $0{,}01$. Bước đi $=\eta\cdot0{,}01/0{,}01=\eta$. Thử $g=100$: bước đi vẫn là $\eta$.
::endmath::

**AdamW** (2017): weight decay cộng vào gradient sẽ bị chia cho $\sqrt v$ nên méo. AdamW trừ thẳng $\eta\lambda\theta$, tách khỏi phần thích nghi. Đây là mặc định của LLM trong nhiều năm.

**Muon** (2024): coi trọng số là **ma trận** chứ không phải túi số rời. Ma trận cập nhật thường bị vài hướng mạnh lấn át; Muon trực giao hóa nó để mọi hướng được học đều nhau. Kimi K2, DeepSeek-V4 dùng Muon cho phần lớn ma trận và AdamW cho embedding, đầu ra.

::play optim::

### Momentum nhanh hơn bao nhiêu?

"Quả bóng lăn xuống dốc" là hình ảnh dễ nhớ nhưng không trả lời được câu này. Xét thung lũng đơn giản nhất: một hướng cong ít (độ cong 1), một hướng cong nhiều (độ cong $\kappa$). SGD phải chọn bước đủ nhỏ để không văng ở hướng dốc, nên hướng thoải bò rất chậm: số bước tỉ lệ với $\kappa$. Momentum chỉnh đúng cần số bước tỉ lệ với $\sqrt\kappa$, và mức đó gần như không thể tốt hơn nếu chỉ dùng gradient ([Distill 2017](https://distill.pub/2017/momentum/)).

```python
import numpy as np
def steps(lr, beta, kappa, tol=1e-3):                        # f(w) = (w1^2 + kappa w2^2) / 2, start at (1, 1)
    lam, w, z = np.array([1., kappa]), np.ones(2), np.zeros(2)
    for k in range(1, 10 ** 6):
        z = beta * z + lam * w; w = w - lr * z
        if abs(w).max() < tol: return k
for kappa in (10, 100, 1000, 10000):
    r = np.sqrt(kappa); gd = steps(2 / (1 + kappa), 0, kappa); mo = steps((2 / (1 + r)) ** 2, ((r - 1) / (r + 1)) ** 2, kappa)
    print(f"kappa {kappa:5d}: best plain SGD {gd:6d} steps, best momentum {mo:4d} (beta = {((r - 1) / (r + 1)) ** 2:.3f})")
```

Khi $\kappa$ tăng 100 lần, SGD chậm đi khoảng 100 lần, momentum khoảng 12 lần. Thung lũng càng hẹp thì $\beta$ tốt nhất càng gần 1. Với mạng thật, độ cong thay đổi liên tục và gradient có nhiễu, nên đây là trực giác chứ không phải công thức chọn $\beta$.

## Ví dụ tính tay: bước đầu tiên của Adam

$g=0.1$, $\beta_1=0.9$, $\beta_2=0.999$: $m=0.01$, $v=10^{-5}$. Hiệu chỉnh: $\hat m=0.1$, $\hat v=0.01$. Bước $=\eta\cdot0.1/0.1=\eta$. Nếu $g=100$, bước vẫn là $\eta$. Adam quan tâm **dấu và độ ổn định**, không quan tâm độ lớn tuyệt đối.

```python
import numpy as np

def adamw(theta, g, s, lr=1e-3, b1=.9, b2=.999, eps=1e-8, wd=0.0):
    s["t"] = s.get("t", 0) + 1
    s["m"] = b1 * s.get("m", 0) + (1 - b1) * g
    s["v"] = b2 * s.get("v", 0) + (1 - b2) * g * g
    mh, vh = s["m"] / (1 - b1 ** s["t"]), s["v"] / (1 - b2 ** s["t"])
    return theta - lr * wd * theta - lr * mh / (np.sqrt(vh) + eps)   # decay is decoupled

for g in (0.1, 100.0):
    print("first step for g =", g, "->", -adamw(np.zeros(1), np.array([g]), {})[0])
```

## Muon: trực giao hóa bằng Newton–Schulz

Muốn thay $M=U\Sigma V^\top$ bằng $UV^\top$ (đặt mọi giá trị kỳ dị về 1) mà không chạy SVD. Lặp $X\leftarrow\frac32X-\frac12XX^\top X$ đẩy mọi giá trị kỳ dị trong $(0,\sqrt3)$ về 1, và chỉ cần nhân ma trận.

::math::
**Nghĩa.** $X$ đi qua công thức này nhiều vòng. Mỗi vòng, từng giá trị kỳ dị $s$ của nó đổi thành $1{,}5s-0{,}5s^3$, còn các hướng thì giữ nguyên.

**Vì sao.** $XX^\top X$ có cùng các hướng với $X$ nhưng giá trị kỳ dị mũ ba. Số 1 đứng yên vì $1{,}5-0{,}5=1$; số nhỏ hơn 1 bị đẩy lên. Vậy lặp mãi thì mọi hướng đều mạnh như nhau, chỉ bằng phép nhân, thứ GPU làm nhanh nhất.

**Ví dụ.** $s=0{,}5$: vòng một $0{,}75-0{,}0625=0{,}6875$, vòng hai $0{,}869$, vòng ba $0{,}975$. Tiến dần tới 1.
::endmath::

```python
def orthogonalize(M, steps=30):
    X = M / np.linalg.norm(M)                     # Frobenius norm puts singular values in (0, 1]
    for _ in range(steps):
        X = 1.5 * X - 0.5 * X @ X.T @ X
    return X

rng = np.random.default_rng(0)
M = rng.normal(size=(4, 6)) * np.array([[10], [1], [1], [1]])   # one dominant direction
print("singular values before:", np.linalg.svd(M)[1].round(2))
print("singular values after: ", np.linalg.svd(orthogonalize(M))[1].round(3))
assert np.allclose(np.linalg.svd(orthogonalize(M))[1], 1, atol=1e-3)
```

Bản thực tế chỉ chạy khoảng 5 bước với hệ số đa thức được chỉnh, chấp nhận giá trị kỳ dị xấp xỉ 1.

## Learning rate thay đổi theo thời gian

- **Warmup**: tăng dần từ 0 trong vài trăm đến vài nghìn bước, vì thống kê của Adam lúc đầu còn nhiễu.
- **Cosine decay**: giảm mượt theo nửa chu kỳ cos. Phổ biến nhất cho pretrain.
- **WSD** (warmup, stable, decay): giữ phẳng rồi giảm nhanh ở cuối. Tiện vì có thể quyết định dừng muộn.
- **Không giảm** (Kolibri-1, 2026): giữ lr phẳng tới hết rồi lấy **trung bình trọng số** của các checkpoint cuối. Trung bình khử nhiễu giống như giảm lr, mà không cần biết trước tổng số bước.
- **Noam**: lịch của Transformer gốc, $\propto\min(t^{-1/2}, t\cdot w^{-3/2})$.
- **Quy tắc tuyến tính**: batch tăng $k$ lần thì SGD tăng lr $k$ lần; với Adam thường dùng $\sqrt k$.

```python
def noisy_sgd(schedule, T=2000, d=50, seed=0):                      # quadratic bowl, noisy gradients; loss = distance to the optimum
    r = np.random.default_rng(seed); h = np.linspace(.2, 1, d); w = np.ones(d) * 3; tail = np.zeros(d)
    for t in range(T):
        lr = .2 * {"constant": 1, "cosine": .5 * (1 + np.cos(np.pi * t / T)), "wsd": min(1, (T - t) / (.2 * T))}[schedule]
        w = w - lr * (h * w + r.normal(size=d)); tail += w * (t >= .8 * T) / (.2 * T)
    return .5 * (h * w * w).sum(), .5 * (h * tail * tail).sum()
for s in ("constant", "cosine", "wsd"): a, b = np.mean([noisy_sgd(s, seed=k) for k in range(10)], 0); print(f"{s:9s} last weights: loss {a:.3f}   average of the last 20%: {b:.3f}")
```

Giữ lr phẳng thì trọng số cuối còn rung quanh đáy; lấy trung bình gần như xóa hết độ rung đó.

::more Giữ trọng số trên một mặt cong (manifold)::

Ta chuẩn hóa activation (LayerNorm) và bước cập nhật (Muon). Còn **trọng số** thì để tự lớn, rồi dùng weight decay kéo lại. [Modular Manifolds](https://thinkingmachines.ai/blog/modular-manifolds/) (Thinking Machines, 2025) đề nghị ràng buộc thẳng. Trường hợp đơn giản nhất: vector $w$ luôn dài 1, tức nằm trên mặt cầu. Ba bước:

1. Bỏ phần gradient hướng ra ngoài mặt cầu: $g_\perp=g-w\,(w^\top g)$.
2. Đi đúng $\eta$ theo hướng đó: $a=-\eta\,g_\perp/\lVert g_\perp\rVert$.
3. Kéo về mặt cầu: $w\leftarrow (w+a)/\sqrt{1+\eta^2}$ (định lý Pythagoras, vì $a\perp w$).

Lợi ích: $\eta$ bây giờ có nghĩa rõ ràng, là **góc quay** mỗi bước (chính xác là $\arctan\eta$), không phụ thuộc trọng số đang to hay nhỏ. Với ma trận, ràng buộc tương ứng là $W^\top W=I$ (**đa tạp Stiefel**: mọi giá trị kỳ dị bằng 1), và bước cập nhật có giới hạn phổ cho ra **manifold Muon**. Đây vẫn là hướng nghiên cứu: thử nghiệm trong bài chỉ là một MLP nhỏ trên CIFAR-10.

```python
import numpy as np
rng = np.random.default_rng(0); target = rng.normal(size=16); target /= np.linalg.norm(target); w = rng.normal(size=16); w /= np.linalg.norm(w)
for step in range(46):
    if step % 15 == 0: print(f"step {step:2d}  |w| = {np.linalg.norm(w):.6f}   angle to target {np.degrees(np.arccos(np.clip(w @ target, -1, 1))):6.2f} deg")
    g = -target; old = w; tangent = g - w * (w @ g); eta = .05 * (1 - step / 60)
    if eta > 0: w = (w - eta * tangent / np.linalg.norm(tangent)) / np.sqrt(1 + eta ** 2)
    if step == 0: print(f"         one step of eta = {eta}: rotated by {np.arccos(old @ w):.5f} rad, arctan(eta) = {np.arctan(eta):.5f}")
```

::end::

## Các biến thể khác

::more Bảng 12 optimizer và kỹ thuật khác::

| Tên | Ý chính |
|---|---|
| LAMB, LARS | chuẩn hóa bước theo từng lớp để dùng batch rất lớn |
| Adafactor | lưu $v$ dạng tích hai vector để tiết kiệm bộ nhớ |
| Lion | chỉ dùng dấu của momentum |
| Sophia, Shampoo, SOAP | dùng thông tin bậc hai |
| Schedule-Free | bỏ lịch lr, dùng trung bình các điểm đã qua |
| SAM | tìm vùng cực tiểu phẳng |
| Prodigy, D-Adaptation | tự ước lượng learning rate từ quãng đường đã đi |
| AdaBelief | bước lớn khi gradient giống dự đoán (momentum), bước nhỏ khi lệch |
| APOLLO | thay $v$ bằng bản chiếu ngẫu nhiên hạng thấp: bộ nhớ gần bằng SGD |
| Grokfast | khuếch đại phần gradient đổi chậm để model sớm chuyển từ thuộc lòng sang hiểu |
| PCGrad | hai việc có gradient ngược nhau: bỏ phần đối đầu bằng phép chiếu |
| EMA/SWA | trung bình trọng số để ổn định |

::end::

> **Bẫy:** loss bùng lên giữa chừng thường do lr quá cao hoặc batch xấu. Cắt chuẩn gradient (**gradient clipping**, thường ở 1.0) là lớp bảo vệ đầu tiên.

```quiz
Q: AdamW khác Adam + L2 ở điểm nào?
A: AdamW trừ weight decay trực tiếp vào tham số. Với Adam + L2, phần decay bị chia cho $\sqrt v$ nên tham số có gradient lớn lại bị decay ít.
Q: Độ lớn bước đầu tiên của Adam phụ thuộc gì vào $|g|$?
A: Hầu như không: sau hiệu chỉnh, bước xấp xỉ $\eta\cdot\text{sign}(g)$.
Q: Muon làm gì với ma trận cập nhật?
A: Trực giao hóa: đưa mọi giá trị kỳ dị về gần 1 để các hướng yếu cũng được học, bằng phép lặp Newton–Schulz.
Q: Vì sao cần warmup?
A: Ước lượng $m$, $v$ lúc đầu dựa trên rất ít mẫu nên bước lớn dễ phá trạng thái khởi tạo.
```
