---
id: chu-de
title: Mô hình chủ đề: pLSA, LDA, NMF, BERTopic
part: 1
level: 2
minutes: 30
prereq: word-embedding phan-loai
---
Có 100.000 bài báo không nhãn. Chúng nói về những gì? Mô hình chủ đề trả lời bằng cách coi mỗi văn bản là **hỗn hợp chủ đề** và mỗi chủ đề là **phân phối trên từ**.

## Câu chuyện sinh của LDA

Để viết tài liệu $d$:

1. Rút tỉ lệ chủ đề $\theta_d\sim\text{Dirichlet}(\alpha)$, ví dụ 70% thể thao, 30% kinh tế.
2. Với mỗi vị trí: rút chủ đề $z\sim\theta_d$, rồi rút từ $w\sim\phi_z$, với $\phi_k\sim\text{Dirichlet}(\beta)$.

Huấn luyện là đi ngược: thấy từ, suy ra $\theta,\phi$. $\alpha$ nhỏ làm mỗi tài liệu tập trung vào ít chủ đề; $\beta$ nhỏ làm mỗi chủ đề tập trung vào ít từ.

## Gibbs sampling: mỗi từ tự chọn lại chủ đề

Lần lượt bỏ một từ ra rồi gán lại với xác suất

$$P(z=k\mid\cdot)\propto\underbrace{(n_{d,k}+\alpha)}_{\text{tài liệu này thích }k}\cdot\underbrace{\frac{n_{k,w}+\beta}{n_k+V\beta}}_{\text{chủ đề }k\text{ thích từ }w}$$

::math::
**Nghĩa.** $n_{d,k}$: tài liệu này đã có mấy từ thuộc chủ đề $k$. $n_{k,w}$: chủ đề $k$ đã có mấy lần từ $w$; $n_k$ là tổng số từ của chủ đề $k$. $\propto$ là "tỉ lệ với": tính xong mọi $k$ rồi chia cho tổng.

**Vì sao.** Một từ nên theo chủ đề mà **cả tài liệu lẫn chính nó** đều thích, nên hai mức thích được nhân với nhau. $\alpha,\beta$ là số đếm ảo, để chuyện chưa từng thấy không bị xác suất 0.

**Ví dụ.** Từ "bóng" trong bài có 8 từ thể thao, 2 từ kinh tế. "bóng" chiếm 50 trên 1.000 từ của thể thao, 1 trên 1.000 của kinh tế. Với $\alpha=0{,}1$, $\beta=0{,}01$, $V=1.000$: 0,401 so với 0,0021, tức 99,5% về thể thao.
::endmath::

Từ tụ lại với nhau dần dần, không cần đạo hàm.

```python
import numpy as np
docs = [d.split() for d in ["bóng_đá cầu_thủ ghi_bàn bóng_đá", "cầu_thủ trận_đấu ghi_bàn", "cổ_phiếu ngân_hàng lãi_suất",
        "ngân_hàng cổ_phiếu lạm_phát", "trận_đấu bóng_đá cầu_thủ", "lãi_suất lạm_phát ngân_hàng", "cầu_thủ ngân_hàng cổ_phiếu bóng_đá"]]
vocab = sorted({w for d in docs for w in d}); ix = {w: i for i, w in enumerate(vocab)}
K, a, b, V = 2, .1, .1, len(vocab)
rng = np.random.default_rng(0)
z = [rng.integers(K, size=len(d)) for d in docs]
ndk, nkw = np.zeros((len(docs), K)), np.zeros((K, V))
for d, doc in enumerate(docs):
    for i, w in enumerate(doc): ndk[d, z[d][i]] += 1; nkw[z[d][i], ix[w]] += 1

for sweep in range(200):
    for d, doc in enumerate(docs):
        for i, w in enumerate(doc):
            k, w = z[d][i], ix[w]
            ndk[d, k] -= 1; nkw[k, w] -= 1                              # take the word out
            p = (ndk[d] + a) * (nkw[:, w] + b) / (nkw.sum(1) + V * b)
            k = z[d][i] = rng.choice(K, p=p / p.sum())                  # put it back
            ndk[d, k] += 1; nkw[k, w] += 1
for k in range(K): print("topic", k, [vocab[i] for i in np.argsort(-nkw[k])[:4]])
print(((ndk + a) / (ndk + a).sum(1, keepdims=True)).round(2))
```

::play topics::

Tài liệu cuối nói cả hai chuyện nên có thể có tỉ lệ pha trộn; đó là điều phân cụm cứng (k-means) không diễn tả được.

## Họ hàng

| Tên | Khác gì |
|---|---|
| LSA (1990) | SVD thuần, thành phần có thể âm, khó diễn giải |
| pLSA (1999) | như LDA nhưng không có tiên nghiệm Dirichlet; dễ quá khớp |
| LDA (2003) | thêm tiên nghiệm |
| NMF | phân tích ma trận không âm; nhanh, chủ đề rõ |
| HDP | tự suy ra số chủ đề |
| CTM, STM, DTM | chủ đề tương quan; có biến phụ; thay đổi theo thời gian |
| ProdLDA, ETM | học bằng VAE; dùng embedding từ |
| Top2Vec, **BERTopic** | embedding câu → UMAP → HDBSCAN → c-TF-IDF lấy từ khóa |
| TopicGPT | để LLM đề xuất và gán chủ đề |

## Đánh giá

**Coherence** ($C_{NPMI}$, $C_V$): các từ hàng đầu của một chủ đề có hay đi cùng nhau không. **Diversity**: các chủ đề có dùng từ khác nhau không. Perplexity thấp **không** đồng nghĩa chủ đề dễ hiểu với người đọc (Chang và cộng sự, 2009).

```quiz
Q: Trong LDA, $\alpha$ nhỏ có tác dụng gì?
A: Mỗi tài liệu tập trung vào ít chủ đề hơn.
Q: Công thức Gibbs là tích của hai lực nào?
A: Tài liệu này đang dùng chủ đề $k$ nhiều đến đâu, và chủ đề $k$ hay dùng từ $w$ đến đâu.
Q: LDA khác k-means ở điểm nào?
A: LDA cho mỗi tài liệu một hỗn hợp chủ đề; k-means gán mỗi tài liệu vào đúng một cụm.
Q: BERTopic lấy từ khóa cho cụm bằng cách nào?
A: c-TF-IDF: gộp mọi tài liệu của cụm thành một tài liệu lớn rồi tính TF-IDF giữa các cụm.
```
