---
id: phan-loai
title: Phân loại văn bản: Naive Bayes, logistic regression, SVM, TextCNN
part: 1
level: 1
minutes: 35
prereq: bm25 mang-noron
---
Lọc thư rác, phân tích cảm xúc, gán chủ đề. Các mô hình ở đây nhỏ, nhanh, dễ giải thích, và là thước đo để biết một LLM có đáng tiền hay không.

## Naive Bayes: lật ngược câu hỏi

Muốn $P(\text{lớp}\mid\text{văn bản})$, dùng Bayes: $P(c\mid d)\propto P(c)\prod_{w\in d}P(w\mid c)$. "Ngây thơ" ở chỗ coi các từ độc lập với nhau khi đã biết lớp. Giả định sai, nhưng **thứ hạng** giữa các lớp thường vẫn đúng.

**Tính tay.** Thư rác: "trúng thưởng lớn", "trúng xe". Thư thường: "họp lớp lớn". Từ vựng gồm 6 từ: trúng, thưởng, lớn, xe, họp, lớp. Với làm mượt Laplace (+1): $P(\text{trúng}\mid\text{rác})=\frac{2+1}{5+6}=\frac3{11}$, $P(\text{trúng}\mid\text{thường})=\frac{0+1}{3+6}=\frac19$. Không có +1 thì một từ chưa gặp sẽ kéo cả tích về 0.

```python
import math
from collections import Counter, defaultdict

class NaiveBayes:
    def fit(self, texts, labels):
        self.prior = Counter(labels); self.counts = defaultdict(Counter)
        for t, y in zip(texts, labels): self.counts[y].update(t.split())
        self.vocab = {w for c in self.counts.values() for w in c}
        return self
    def p_word(self, w, y): return (self.counts[y][w] + 1) / (sum(self.counts[y].values()) + len(self.vocab))
    def scores(self, text):                       # sum logs instead of multiplying tiny numbers
        n = sum(self.prior.values())
        return {y: math.log(c / n) + sum(math.log(self.p_word(w, y)) for w in text.split() if w in self.vocab)
                for y, c in self.prior.items()}

nb = NaiveBayes().fit(["trúng thưởng lớn", "trúng xe", "họp lớp lớn"], ["spam", "spam", "ham"])
s = nb.scores("trúng lớn"); print(s, "->", max(s, key=s.get))
assert len(nb.vocab) == 6 and abs(nb.p_word("trúng", "spam") - 3/11) < 1e-9 and abs(nb.p_word("trúng", "ham") - 1/9) < 1e-9
```

::play bayes::

## Logistic regression: học trọng số trực tiếp

$P(y=1\mid x)=\sigma(w\cdot x+b)$. Nó không giả định độc lập: hai từ luôn đi cùng nhau sẽ chia nhau trọng số thay vì đếm hai lần. Bản nhiều lớp là softmax regression, và cũng chính là **lớp cuối cùng của mọi LLM**.

Naive Bayes là mô hình **sinh** (học $P(x,y)$), logistic regression là mô hình **phân biệt** (học $P(y\mid x)$). Ít dữ liệu thì mô hình sinh thường lên nhanh hơn; nhiều dữ liệu thì mô hình phân biệt thắng.

## SVM: đường ranh giới rộng nhất

Tìm mặt phẳng cách hai lớp xa nhất, với hinge loss $\max(0,1-y\,(w\cdot x+b))$. Mẫu đã đúng và đủ xa không đóng góp gradient. TF-IDF + SVM tuyến tính là đường cơ sở rất mạnh cho văn bản dài.

```python
import numpy as np
rng = np.random.default_rng(0)
X = np.vstack([rng.normal([2, 2], 1, (100, 2)), rng.normal([-1, -1], 1, (100, 2))]); y = np.r_[np.ones(100), -np.ones(100)]

def train(loss, steps=500, lr=.1, lam=1e-2):
    w, b = np.zeros(2), 0.0
    for _ in range(steps):
        m = y * (X @ w + b)                                  # margin
        g = -y * ((m < 1) if loss == "hinge" else 1 / (1 + np.exp(m)))
        w -= lr * ((g[:, None] * X).mean(0) + lam * w); b -= lr * g.mean()
    return w, b, ((X @ w + b) * y > 0).mean()

for loss in ("logistic", "hinge"): print(loss, *[np.round(v, 3) for v in train(loss)])
```

## Từ đặc trưng thủ công đến mạng học đặc trưng

- **fastText** (2016): trung bình embedding từ và n-gram rồi phân loại tuyến tính. Huấn luyện trong vài giây trên CPU.
- **TextCNN** (2014): bộ lọc tích chập rộng 3, 4, 5 từ rồi lấy max theo thời gian. Mỗi bộ lọc là một bộ dò cụm từ.
- **DAN, LSTM, HAN**: trung bình embedding; đọc tuần tự; attention theo từ rồi theo câu.
- **BERT + một lớp tuyến tính** trên `[CLS]`: chuẩn từ 2018; xem [[ho-model]].
- **SetFit**: tinh chỉnh sentence embedding bằng cặp đối lập, chỉ cần vài mẫu mỗi lớp.
- **LLM zero-shot**: chỉ mô tả nhãn trong prompt. Tiện, nhưng đắt hơn nhiều lần khi chạy khối lượng lớn.

> **Bẫy:** dữ liệu lệch 99/1 thì đoán bừa cũng đúng 99%. Đọc precision, recall, F1 trong [[do-do-phan-loai]].

```quiz
Q: Làm mượt Laplace giải quyết vấn đề gì?
A: Từ chưa từng xuất hiện với một lớp có xác suất 0, làm cả tích bằng 0. Cộng 1 vào mọi số đếm để tránh.
Q: Vì sao tính tổng log thay vì tích xác suất?
A: Tích nhiều số nhỏ sẽ tràn dưới (underflow) thành 0; log biến tích thành tổng và không đổi thứ hạng.
Q: Mô hình sinh và mô hình phân biệt khác nhau thế nào?
A: Mô hình sinh học $P(x,y)$ (Naive Bayes, HMM); mô hình phân biệt học thẳng $P(y\mid x)$ (logistic regression, CRF).
Q: Trong hinge loss, mẫu nào có gradient bằng 0?
A: Mẫu có $y(w\cdot x+b)\ge1$, tức đúng phía và nằm ngoài lề.
```
