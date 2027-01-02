---
id: it-nhan
title: Khi ít nhãn: học chuyển giao, học chủ động, nhãn yếu, tăng dữ liệu
part: 1
level: 2
minutes: 35
prereq: phan-loai
---
Dữ liệu thô thì nhiều, nhãn thì đắt. Trước khi có LLM, phần lớn công việc NLP thực tế là xoay quanh câu này; bây giờ vẫn vậy, chỉ khác là LLM trở thành một **người gán nhãn** nữa.

## Bản đồ các cách

| Bạn có | Cách | Ví dụ |
|---|---|---|
| model đã học việc khác | **học chuyển giao**: fine-tune | ULMFiT, BERT |
| nhiều việc liên quan | **học đa nhiệm**: chung thân, riêng đầu | MT-DNN, T5 |
| người gán nhãn, ngân sách nhỏ | **học chủ động**: chọn câu đáng hỏi | uncertainty, BADGE |
| luật, từ điển, mẹo | **nhãn yếu**: gộp nhiều nguồn nhiễu | Snorkel |
| nhiều dữ liệu không nhãn | **bán giám sát**: tự gán nhãn, nhất quán | self-training, UDA |
| vài chục câu mẫu | **few-shot**: SetFit, PET, prompt LLM | |
| ít câu, muốn thêm | **tăng dữ liệu** | dịch vòng, EDA, LLM viết lại |

## Học chủ động

Mỗi vòng: huấn luyện → chọn câu model **phân vân nhất** → hỏi người → lặp. Độ phân vân đo bằng $1-\max p$, hiệu hai lớp đầu, hoặc entropy.

```python
import numpy as np
rng = np.random.default_rng(0); d = 10; w_true = rng.normal(size=d)
X = rng.normal(size=(3000, d)); y = (X @ w_true > 0) * 1.; Xt = rng.normal(size=(4000, d)); yt = (Xt @ w_true > 0) * 1.
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def fit(X, y, w=None, steps=300, lr=.5, l2=.01):
    w = np.zeros(X.shape[1]) if w is None else w
    for _ in range(steps): w = w - lr * (X.T @ (sig(X @ w) - y) / len(y) + l2 * w)
    return w
def run(active, seed, budget=(20, 40, 80, 160)):
    r = np.random.default_rng(seed); have = list(r.choice(len(X), 20, replace=False)); accs = []
    for b in budget:
        while len(have) < b:
            rest = np.setdiff1d(np.arange(len(X)), have); p = sig(X[rest] @ fit(X[have], y[have]))
            have += list(rest[np.argsort(np.abs(p - .5))[:10]] if active else r.choice(rest, 10, replace=False))
        accs.append(((sig(Xt @ fit(X[have], y[have])) > .5) == yt).mean())
    return accs
print("labels    20    40    80   160")
for name, a in (("random", 0), ("active", 1)): print(f"{name:7s}", *(f"{v:.3f}" for v in np.mean([run(a, s) for s in range(10)], 0)))
```

::play active::

> **Bẫy:** ở đây dữ liệu sạch và model đúng dạng nên học chủ động thắng đẹp. Ngoài đời, câu "phân vân nhất" thường là **câu lỗi hoặc ngoại lai**, và tập chọn ra bị lệch: đừng dùng nó làm tập kiểm tra. Hãy lấy tập kiểm tra ngẫu nhiên trước tiên.

## Nhãn yếu

Viết nhiều **hàm gán nhãn** (có chữ "hoàn tiền" → khiếu nại; từ điển; model cũ), mỗi hàm được phép **bỏ qua**. Vấn đề: hàm nào đáng tin? Điều hay là không cần nhãn thật: nếu các hàm **độc lập khi biết nhãn**, mức chúng **đồng ý với nhau** đã để lộ độ chính xác. Với phiếu $\lambda_i\in\{\pm1\}$ và $a_i=E[\lambda_iY]$:

$$E[\lambda_i\lambda_j]=a_ia_j\quad\Rightarrow\quad |a_1|=\sqrt{\frac{E[\lambda_1\lambda_2]\,E[\lambda_1\lambda_3]}{E[\lambda_2\lambda_3]}}$$

::math::
**Nghĩa.** $\lambda_i$ là phiếu $+1$ hoặc $-1$ của hàm $i$. $E[\lambda_i\lambda_j]$ đo hai hàm hay đồng ý tới đâu. $a_i$ là mức hàm $i$ khớp với **sự thật** mà ta không thấy.

**Vì sao.** Hai hàm chỉ giống nhau qua sự thật, nên mức đồng ý bằng tích $a_ia_j$. Có ba cặp thì có ba phương trình: nhân hai cái chứa $a_1$ rồi chia cho cái không chứa, còn lại $a_1^2$.

**Ví dụ.** Đo được mức đồng ý 0,48; 0,40; 0,30. $a_1=\sqrt{0{,}48\cdot0{,}40/0{,}30}=\sqrt{0{,}64}=0{,}8$, tức hàm 1 đúng $(1+0{,}8)/2=90\%$. Biết được mà chưa cần nhãn thật nào.
::endmath::

Rồi bỏ phiếu có trọng số $\log\frac{p_i}{1-p_i}$ với $p_i=(1+a_i)/2$, đúng như Naive Bayes.

```python
Y = rng.choice([-1, 1], 20000); acc = np.array([.86, .66, .60, .58, .74])
L = np.where(rng.random((len(Y), 5)) < acc, Y[:, None], -Y[:, None]); M = L.T @ L / len(Y)       # agreement matrix: no true label used
est = []
for i in range(5):
    o = [j for j in range(5) if j != i]
    est.append(np.median([np.sqrt(abs(M[i, j] * M[i, k] / M[j, k])) for j in o for k in o if j < k]))
p = (1 + np.array(est)) / 2; W = np.log(p / (1 - p))
print("true accuracy     ", acc); print("estimated, unlabeled", p.round(2))
print(f"majority vote {np.mean(np.sign(L.sum(1)) == Y):.3f}   weighted vote {np.mean(np.sign(L @ W) == Y):.3f}   best single {np.mean(L[:, 0] == Y):.3f}")
```

Bỏ phiếu đều **thua** cả hàm tốt nhất, vì bốn hàm yếu lấn át nó. Có trọng số thì gộp vượt hàm tốt nhất, nhưng chỉ một chút: nguồn yếu đóng góp ít. Nếu một nguồn mạnh hơn hẳn (thử 0,90), gộp chỉ hòa. LLM cũng nên được coi là một hàm gán nhãn: nhanh, khá đúng, nhưng sai **có hệ thống**; ba prompt trên cùng một model không phải ba nguồn độc lập.

## Bán giám sát

- **Tự huấn luyện**: model gán nhãn giả cho câu nó chắc, rồi học tiếp. Rủi ro: tự khẳng định lỗi của mình. Giảm bằng ngưỡng cao, nhiễu lên học trò (Noisy Student).
- **Nhất quán**: câu gốc và câu viết lại phải ra cùng phân phối (**UDA**): thêm $\mathrm{KL}(p(x)\,\|\,p(\tilde x))$ trên dữ liệu không nhãn.
- **Pretrain** chính là bán giám sát ở quy mô lớn nhất.

## Tăng dữ liệu

EDA (thay từ đồng nghĩa, chèn, đổi chỗ, xóa), **dịch vòng**, trộn (mixup), LLM viết lại. Phải giữ được nhãn: xóa chữ "không" là đổi nghĩa. Lợi ích lớn khi có vài trăm câu, gần như mất khi dùng model đã pretrain với vài nghìn câu.

::more Học cách học (meta-learning)::

Trước LLM, few-shot được giải bằng cách **tập trên nhiều việc nhỏ**: mỗi lượt (episode) là một bài mới gồm vài lớp, mỗi lớp vài ví dụ, rồi hỏi trên câu mới. Ba họ:

| Họ | Ý | Ví dụ |
|---|---|---|
| Theo **khoảng cách** | học không gian mà cùng lớp thì gần nhau; lớp = trung bình các ví dụ | Matching Networks (2016), **Prototypical Networks** (2017) |
| Theo **tối ưu** | học điểm khởi đầu mà vài bước gradient là đủ | **MAML** (2017), Reptile (2018) |
| Theo **model** | mạng có bộ nhớ đọc cả tập ví dụ rồi trả lời | MANN (2016) |

MAML tối ưu loss **sau khi** đã thích nghi: $\min_\theta\sum_{\tau}\mathcal L_\tau\big(\theta-\alpha\nabla\mathcal L_\tau(\theta)\big)$. Đạo hàm đi xuyên qua bước gradient bên trong nên cần đạo hàm bậc hai; bản bậc nhất (FOMAML, Reptile) bỏ phần đó mà kết quả gần bằng.

::math::
**Nghĩa.** $\tau$ là một việc nhỏ. Trong ngoặc là trọng số **sau khi** đã học việc đó một bước cỡ $\alpha$. Ta tìm điểm xuất phát $\theta$ sao cho học một bước xong thì mọi việc đều tốt.

**Vì sao.** Tối ưu loss trước khi học sẽ cho một điểm trung bình nhạt nhòa. Tối ưu loss sau khi học thì tìm được chỗ **dễ đi tới mọi việc**, đúng thứ cần khi chỉ có vài ví dụ.

**Ví dụ.** Hai việc có đáp án tốt nhất là 2 và 6, loss là bình phương khoảng cách, $\alpha=0{,}25$ nên một bước đi được nửa đường. Từ $\theta=4$: tới 3 và 5, tổng loss $1+1=2$. Từ $\theta=2$: tới 2 và 4, tổng $0+4=4$. Điểm 4 tốt hơn.
::endmath::

```python
import numpy as np
rng = np.random.default_rng(0); A = rng.normal(size=(20, 3)); noise = 2.5            # classes differ only in 3 hidden directions; 20 observed features are very noisy
def episode(ways=5, shots=3, queries=10):
    centre = rng.normal(size=(ways, 3)) * 1.5; draw = lambda n: (np.repeat(centre, n, 0) @ A.T + noise * rng.normal(size=(ways * n, 20)), np.repeat(np.arange(ways), n)); return draw(shots), draw(queries)
def proto_acc(W, trials=300):
    ok = []
    for _ in range(trials):
        (xs, ys), (xq, yq) = episode(); P = np.stack([(xs[ys == c] @ W).mean(0) for c in range(5)]); ok.append((((xq @ W)[:, None] - P[None]) ** 2).sum(-1).argmin(1) == yq)
    return np.mean(ok)
Sw, Sb = np.zeros((20, 20)), np.zeros((20, 20))                                      # "meta-training": learn from many OTHER tasks which directions separate classes
for _ in range(200):
    (x, y), _ = episode(shots=8); mu = np.stack([x[y == c].mean(0) for c in range(5)]); Sw += (x - mu[y]).T @ (x - mu[y]) / len(x); Sb += np.cov(mu.T)
L = np.linalg.inv(np.linalg.cholesky(Sw)).T; U = np.linalg.eigh(L.T @ Sb @ L)[1][:, -3:]
print(f"new classes, 3 examples each: raw features {proto_acc(np.eye(20)):.0%}, learned space {proto_acc(L @ U):.0%} (chance 20%)")
```

Các lớp khi kiểm tra **chưa từng gặp**; thứ được chuyển giao là *không gian*, không phải lớp. Học trong ngữ cảnh ([[prompt]]) là hậu duệ của họ thứ ba: pretrain trên vô số việc nhỏ lẫn trong văn bản, nên model đọc ví dụ rồi làm luôn mà không cần gradient. Tổng quan: [Lilian Weng](https://lilianweng.github.io/posts/2018-11-30-meta-learning/).

::end::

## Few-shot trước và sau LLM

**PET** biến phân loại thành điền chỗ trống ("Bộ phim này thật [MASK]"). **SetFit** tinh chỉnh bộ nhúng câu bằng các cặp cùng/khác lớp, 8 câu mỗi lớp là chạy được. **MAML** học điểm khởi đầu dễ thích nghi. Thực tế hiện nay: prompt LLM để có mốc → LLM gán nhãn → người soát mẫu khó → **chưng cất** vào model nhỏ ([[chung-cat]]).

```quiz
Q: Học chủ động khác lấy mẫu ngẫu nhiên ở đâu, và rủi ro chính?
A: Nó hỏi nhãn cho câu model phân vân nhất. Rủi ro: chọn trúng câu nhiễu và tạo tập dữ liệu lệch.
Q: Làm sao ước lượng độ chính xác của hàm gán nhãn khi không có nhãn thật?
A: Dựa vào mức các hàm đồng ý với nhau, giả định chúng độc lập khi biết nhãn thật.
Q: Vì sao bỏ phiếu đều có thể thua nguồn tốt nhất?
A: Nhiều nguồn yếu lấn át nguồn mạnh; cần trọng số theo log-odds của độ chính xác.
Q: Ba prompt khác nhau trên cùng một LLM có phải ba người gán nhãn độc lập?
A: Không, chúng sai giống nhau, nên đồng thuận cao không chứng minh là đúng.
```
