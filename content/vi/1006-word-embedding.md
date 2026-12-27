---
id: word-embedding
title: Word embedding: PMI, LSA, word2vec, GloVe, fastText
part: 1
level: 2
minutes: 45
prereq: dai-so ngram
---
"Hãy nhìn bạn bè của một từ để biết từ đó là gì" (Firth, 1957). Giả thuyết phân bố này là nền của mọi embedding: hai từ xuất hiện trong ngữ cảnh giống nhau thì có nghĩa gần nhau.

## Từ one-hot đến vector dày

Vector one-hot của "mèo" và "chó" vuông góc với nhau, nên máy không biết chúng gần nghĩa. Ta muốn vector vài trăm chiều sao cho góc giữa hai vector phản ánh độ gần nghĩa.

## Cách đếm: đồng xuất hiện, PMI, SVD

1. Đếm $X_{ij}$: từ $j$ xuất hiện quanh từ $i$ bao nhiêu lần trong cửa sổ $\pm k$.
2. Số đếm thô bị từ phổ biến lấn át, nên đổi sang **PMI**: $\log\frac{P(i,j)}{P(i)P(j)}$, tức hai từ đi cùng nhau nhiều hơn tình cờ bao nhiêu. Giữ phần dương (**PPMI**).
3. Dùng SVD giữ $d$ chiều đầu. Áp dụng SVD lên ma trận từ–tài liệu chính là **LSA** (1990).

```python
import numpy as np
corpus = """mèo ăn cá . chó ăn thịt . mèo uống sữa . chó uống nước . mèo đuổi chuột . chó đuổi mèo .
vua cai trị nước . nữ hoàng cai trị nước . vua đội vương miện . nữ hoàng đội vương miện .""".split()
vocab = sorted(set(corpus)); ix = {w: i for i, w in enumerate(vocab)}
X = np.zeros((len(vocab),) * 2)
for i, w in enumerate(corpus):
    for j in range(max(0, i - 2), min(len(corpus), i + 3)):
        if i != j: X[ix[w], ix[corpus[j]]] += 1

P = X / X.sum(); pi = P.sum(1, keepdims=True)
with np.errstate(divide="ignore"): ppmi = np.maximum(np.log(P / (pi @ pi.T)), 0)
U, S, _ = np.linalg.svd(ppmi)
E = U[:, :6] * S[:6]; E /= np.linalg.norm(E, axis=1, keepdims=True)

def near(w, k=3): return [vocab[i] for i in np.argsort(-E @ E[ix[w]]) if vocab[i] != w][:k]
for w in ("mèo", "vua"): print(w, "->", near(w))
```

## word2vec: biến việc đếm thành việc đoán

- **Skip-gram**: cho từ giữa, đoán các từ xung quanh. Tốt cho từ hiếm.
- **CBOW**: cho các từ xung quanh, đoán từ giữa. Nhanh hơn.

Softmax trên toàn từ vựng quá đắt. **Negative sampling** đổi thành phân loại nhị phân: cặp $(w,c)$ thật có nhãn 1, $k$ cặp bịa có nhãn 0:

$$\mathcal L=-\log\sigma(u_c^\top v_w)-\sum_{i=1}^k\log\sigma(-u_{n_i}^\top v_w),\quad n_i\sim \text{freq}^{3/4}$$

Số mũ $3/4$ nâng nhẹ cơ hội của từ hiếm. Cách khác để tránh softmax đầy đủ: **hierarchical softmax** (đi theo cây nhị phân, $O(\log V)$ bước).

```python
rng = np.random.default_rng(0)
V, d = len(vocab), 12
W, C = rng.normal(0, .1, (V, d)), np.zeros((V, d))           # word vectors, context vectors
freq = np.bincount([ix[w] for w in corpus]) ** .75; freq /= freq.sum()
sig = lambda z: 1 / (1 + np.exp(-z))
pairs = [(ix[corpus[i]], ix[corpus[j]]) for i in range(len(corpus)) for j in range(max(0, i-2), min(len(corpus), i+3)) if i != j]
for epoch in range(200):
    loss = 0
    for w, c in rng.permutation(pairs):
        ctx = np.r_[c, rng.choice(V, 4, p=freq)]; label = np.array([1, 0, 0, 0, 0])
        p = sig(C[ctx] @ W[w]); g = p - label                # same (p - y) rule as always
        loss -= np.log(np.where(label, p, 1 - p) + 1e-9).sum()
        gw = g @ C[ctx]; np.add.at(C, ctx, -.05 * g[:, None] * W[w]); W[w] -= .05 * gw
    if epoch % 50 == 0: print("epoch", epoch, "loss", round(loss / len(pairs), 3))
print("last loss", round(loss / len(pairs), 3))
```

**Điều đáng nhớ:** Levy và Goldberg (2014) chứng minh skip-gram với negative sampling ngầm phân tích ma trận $\text{PMI}(w,c)-\log k$. "Đếm" và "đoán" là hai đường tới cùng một nơi.

## GloVe và fastText

**GloVe** khớp trực tiếp log số đếm: $\sum_{ij}f(X_{ij})(w_i^\top\tilde w_j+b_i+\tilde b_j-\log X_{ij})^2$. Trọng số $f$ chặn trên để cặp quá phổ biến không lấn át.

**fastText** biểu diễn từ bằng tổng vector của các n-gram ký tự. Từ lạ hoặc sai chính tả vẫn có vector.

## Phép cộng trừ nghĩa

$\vec{vua}-\vec{nam}+\vec{nữ}\approx\vec{nữ\ hoàng}$. Nó đúng khi hiệu vector mã hóa một quan hệ nhất quán. Đừng phóng đại: phép thử chuẩn loại các từ đầu vào khỏi kết quả, nếu không thì đáp án thường chính là "vua".

::play embed::

## Giới hạn mở đường cho mô hình ngữ cảnh

Mỗi từ chỉ có **một** vector, nên "đường" (đi) và "đường" (ăn) chung một điểm. **ELMo** (2018) lấy trạng thái ẩn của LSTM hai chiều làm embedding theo ngữ cảnh; BERT làm tiếp việc đó bằng Transformer ([[ho-model]]). Embedding của cả câu nằm ở [[dense-retrieval]].

> **Bẫy:** embedding học cả định kiến trong dữ liệu (nghề nghiệp và giới tính). Phép đo hay dùng là WEAT.

```quiz
Q: Vì sao dùng PMI thay cho số đếm thô?
A: Số đếm thô bị từ phổ biến như "là", "của" chi phối. PMI so với mức đi cùng nhau tình cờ.
Q: Negative sampling thay softmax bằng gì?
A: Phân loại nhị phân: phân biệt cặp từ–ngữ cảnh thật với vài cặp lấy ngẫu nhiên.
Q: Skip-gram negative sampling liên hệ gì với phân tích ma trận?
A: Tại tối ưu, $u_c^\top v_w=\text{PMI}(w,c)-\log k$, tức nó ngầm phân tích ma trận PMI dịch.
Q: Vì sao fastText xử lý được từ chưa gặp?
A: Vector từ là tổng vector các n-gram ký tự, và các n-gram đó đã gặp trong từ khác.
```
