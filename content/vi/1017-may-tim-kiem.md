---
id: may-tim-kiem
title: Bên trong máy tìm kiếm: chỉ mục, xác suất, liên kết và cú nhấp
part: 1
level: 2
minutes: 40
prereq: bm25 xac-suat
---
[[bm25]] cho một công thức chấm điểm. Bài này trả lời ba câu còn lại: công thức đó **từ đâu ra**, máy tìm kiếm **chạy nó thế nào** trên hàng tỷ trang, và nó **học gì** từ liên kết và người dùng.

## Chỉ mục có vị trí

Danh sách tài liệu chứa từ chưa đủ để tìm cụm "học máy": cần biết hai từ có **đứng cạnh nhau** không. **Chỉ mục vị trí** lưu thêm vị trí của từng lần xuất hiện. Tìm cụm = giao hai danh sách rồi kiểm vị trí sau bằng vị trí trước cộng 1.

```python
import re
from collections import defaultdict
docs = ["machine learning is fun", "learning to repair a machine", "deep learning and machine learning", "the machine is learning"]
index = defaultdict(lambda: defaultdict(list))                     # term -> doc -> positions
for d, text in enumerate(docs):
    for i, t in enumerate(re.findall(r"\w+", text)): index[t][d].append(i)
def both(a, b): return sorted(index[a].keys() & index[b].keys())
def phrase(a, b): return [d for d in both(a, b) if any(p + 1 in index[b][d] for p in index[a][d])]
def near(a, b, k): return [d for d in both(a, b) if any(abs(p - q) <= k for p in index[a][d] for q in index[b][d])]
print("machine AND learning :", both("machine", "learning")); print('"machine learning"   :', phrase("machine", "learning")); print("within 2 words       :", near("machine", "learning", 2))
```

Các mẹo để chạy ở quy mô lớn:

| Vấn đề | Cách |
|---|---|
| Kho lớn hơn RAM | **SPIMI**: dựng chỉ mục từng khối trong RAM, ghi ra đĩa, rồi trộn |
| Tài liệu mới liên tục | chỉ mục nhỏ trong RAM + trộn định kỳ (Lucene gọi là *segment*) |
| Giao danh sách dài | **skip pointer**: nhảy qua đoạn chắc chắn không khớp |
| Chỉ cần top 10 | WAND; **tiered index**: tìm ở tầng tài liệu tốt trước, thiếu mới xuống tầng dưới |
| Nhiều máy | chia theo tài liệu, mỗi máy trả top k, một máy gộp |

## BM25 từ đâu ra

**Nguyên lý xếp hạng xác suất** (PRP): nếu độ liên quan của các tài liệu độc lập với nhau, xếp theo $P(\text{liên quan}\mid d,q)$ giảm dần là tối ưu. Giả sử từ xuất hiện độc lập (**Binary Independence Model**), với $p_t,u_t$ là xác suất tài liệu liên quan / không liên quan chứa từ $t$, điểm trở thành tổng các trọng số:

$$w_t=\log\frac{p_t(1-u_t)}{u_t(1-p_t)}$$

::math::
**Nghĩa.** Từ $t$ là bằng chứng mạnh tới đâu cho việc tài liệu liên quan? So **tỉ lệ cược** gặp từ đó ở tài liệu liên quan, $\frac{p}{1-p}$, với tỉ lệ cược ở tài liệu không liên quan, $\frac{u}{1-u}$.

**Vì sao.** Các từ được coi là độc lập nên bằng chứng nhân với nhau; lấy $\log$ để biến thành cộng điểm. Từ xuất hiện như nhau ở hai nhóm thì tỉ số bằng 1, điểm bằng 0.

**Ví dụ.** Từ có trong 80% tài liệu liên quan, 10% tài liệu còn lại: $\frac{0{,}8\cdot0{,}9}{0{,}1\cdot0{,}2}=36$, điểm $\ln36=3{,}58$. Nếu cả hai đều 50%: điểm 0.
::endmath::

Chưa biết gì về độ liên quan thì đặt $p_t=0{,}5$ và ước lượng $u_t\approx n_t/N$: $w_t\approx\log\frac{N-n_t}{n_t}$. Đó chính là **IDF** của BM25. Bão hòa tần suất và phạt độ dài được thêm vào sau.

**Tính tay:** $N=1000,n_t=10$: $w_t=\ln\frac{990}{10}=4{,}6$. Từ có trong 500 tài liệu: $w_t=0$.

**Con đường thứ hai, mô hình ngôn ngữ**: mỗi tài liệu là một mô hình unigram; xếp theo xác suất nó **sinh ra câu hỏi**. Làm mượt Dirichlet: $P(t\mid d)=\frac{tf+\mu P(t\mid C)}{|d|+\mu}$ ([[ngram]]). Hai con đường cho kết quả thực tế tương đương.

## Phản hồi liên quan và mở rộng truy vấn

Người dùng gõ 2–3 từ, tài liệu dùng từ khác. **Mở rộng truy vấn** thêm từ gần nghĩa từ từ điển, nhật ký tìm kiếm hoặc LLM. **Rocchio** kéo vector câu hỏi về phía tài liệu tốt và ra xa tài liệu dở. **Phản hồi giả** (RM3) coi luôn top 10 là tốt: thường giúp, nhưng nếu top 10 sai thì câu hỏi bị kéo lạc (*query drift*).

## Liên kết là lá phiếu: PageRank và HITS

Một người lướt ngẫu nhiên: với xác suất $d=0{,}85$ bấm một liên kết bất kỳ trên trang, còn lại nhảy tới trang ngẫu nhiên. **PageRank** là tỉ lệ thời gian họ ở mỗi trang:

$$PR(j)=\frac{1-d}{N}+d\sum_{i\to j}\frac{PR(i)}{\text{số liên kết ra của }i}$$

::math::
**Nghĩa.** Điểm của trang $j$ = một phần nhỏ ai cũng có (do người lướt nhảy ngẫu nhiên) + phiếu từ các trang trỏ tới nó. Mỗi trang **chia đều** điểm của mình cho các liên kết ra.

**Vì sao.** Phiếu của trang quan trọng nặng hơn, còn trang trỏ lung tung thì mỗi phiếu nhẹ đi. Phần nhảy ngẫu nhiên giữ cho người lướt không kẹt trong ngõ cụt.

**Ví dụ.** $N=10$, $d=0{,}85$. Trang $j$ nhận phiếu từ một trang điểm 0,4 có 4 liên kết (góp 0,1) và một trang điểm 0,1 có 1 liên kết (cũng góp 0,1): $0{,}015+0{,}85\cdot0{,}2=0{,}185$.
::endmath::

**Tính tay:** A→B, A→C, B→C, C→A. Giải hệ: $PR(A)=0{,}388$, $PR(B)=0{,}215$, $PR(C)=0{,}397$. C cao nhất vì có hai phiếu; A gần bằng dù chỉ có một phiếu, vì phiếu đó đến từ C.

```python
import numpy as np
def pagerank(links, n, d=.85, steps=60):
    P = np.zeros((n, n))
    for i in range(n):
        out = links.get(i, []); P[i, out if out else slice(None)] = 1 / (len(out) or n)      # dangling page: jump anywhere
    r = np.ones(n) / n
    for _ in range(steps): r = (1 - d) / n + d * r @ P
    return r
print("A, B, C:", pagerank({0: [1, 2], 1: [2], 2: [0]}, 3).round(3))
for farm in (0, 5, 50):                                                # a link farm: extra pages that all point to B
    links = {0: [1, 2], 1: [2], 2: [0], **{3 + k: [1] for k in range(farm)}}
    r = pagerank(links, 3 + farm); print(f"{farm:2d} spam pages -> share of B among A, B, C: {r[1] / r[:3].sum():.2f}")
```

::play pagerank::

**HITS** tách hai vai: *hub* (trang trỏ tới nhiều nơi hay) và *authority* (trang được hub tốt trỏ tới). Trang trại liên kết là lý do công cụ thật dùng hàng trăm tín hiệu, không riêng PageRank. Ý tưởng sống tiếp trong TextRank ([[hoi-dap]]) và HippoRAG ([[rag-nang-cao]]).

## Học từ cú nhấp

Cú nhấp rẻ và nhiều nhưng **lệch**: người ta bấm kết quả đầu vì nó ở đầu. **Mô hình theo vị trí** (PBM): $P(\text{bấm})=P(\text{nhìn vị trí }k)\times P(\text{liên quan})$. Muốn biết độ liên quan, chia cho xác suất được nhìn (**IPW**). **Mô hình thác** (cascade): đọc từ trên xuống, dừng ở kết quả đầu tiên vừa ý.

::math::
**Nghĩa.** Một cú bấm cần hai điều cùng xảy ra: người dùng **nhìn tới** vị trí $k$, và kết quả đó **đáng bấm**. Ta quan sát được tích, nhưng chỉ muốn biết phần thứ hai.

**Vì sao.** Hai việc coi như độc lập nên xác suất nhân với nhau; muốn tách một phần thì chia cho phần kia. Kết quả nằm dưới ít được nhìn, nên mỗi cú bấm ở đó đáng giá hơn.

**Ví dụ.** Vị trí 1 ai cũng nhìn, bấm 15%: liên quan $0{,}15/1=15\%$. Vị trí 5 chỉ 20% người nhìn tới, bấm 5%: liên quan $0{,}05/0{,}2=25\%$. Kết quả thứ năm thật ra tốt hơn.
::endmath::

```python
rng = np.random.default_rng(0)
look = 1 / np.arange(1, 6) ** 1.0; rel = np.array([.2, .3, .5, .6, .4])              # the old system shows the best document (index 3) at rank 4
shown = np.zeros(5); clicks = np.zeros(5)
for _ in range(40000):
    k = np.arange(5); 
    if rng.random() < .1: i = rng.integers(1, 5); k[0], k[i] = i, 0                    # small random swaps reveal how much position matters
    c = rng.random(5) < look * rel[k]; clicks[k] += c; shown[k] += look                # shown = expected number of times really looked at
raw = clicks / 40000; ipw = clicks / shown
print("true relevance ", rel); print("raw click rate ", raw.round(2), "-> best:", raw.argmax()); print("position-debiased", ipw.round(2), "-> best:", ipw.argmax())
```

Ở đây ta cho sẵn xác suất nhìn; ngoài đời phải ước lượng nó, nhờ chính các lần đổi chỗ ngẫu nhiên hoặc EM.

## Từ công thức tới học xếp hạng

**Learning to rank**: đưa BM25, PageRank, độ mới, tỉ lệ nhấp… làm đặc trưng cho một model ([[cay]]). Ba kiểu loss: từng tài liệu (*pointwise*), từng cặp (*pairwise*: RankNet), cả danh sách (*listwise*: LambdaMART). Nay cross-encoder thường là đặc trưng mạnh nhất ([[dense-retrieval]]).

**Đa dạng**: câu "jaguar" có thể là xe hoặc báo, nên top 10 cần cả hai. **α-nDCG** giảm điểm cho tài liệu lặp lại một ý đã có. **Đánh giá kiểu Cranfield** (từ thập niên 1960): kho cố định + câu hỏi + nhãn liên quan; mọi bộ đo như TREC, BEIR theo khuôn này ([[do-do-truy-hoi]]).

::more Viết để được máy trả lời trích dẫn: GEO::

SEO tối ưu thứ hạng của trang. Khi máy tìm kiếm tự viết câu trả lời, người viết web lại muốn trang của mình **được trích dẫn** trong câu trả lời ấy: **generative engine optimization** ([Aggarwal 2023](https://arxiv.org/abs/2311.09735)). Bài gốc báo cáo độ hiện diện tăng tới 40% trong thí nghiệm của họ, tùy lĩnh vực; các cách có ích là thêm trích dẫn nguồn, lời dẫn và số liệu. Với người làm RAG, đây là lời cảnh báo: nội dung web có thể được viết để chiều lòng model, thậm chí chèn lệnh ([[an-toan]]), nên cần chấm độ tin cậy của nguồn riêng với độ liên quan.

::end::

```quiz
Q: Chỉ mục vị trí thêm gì so với chỉ mục ngược thường, và để làm gì?
A: Vị trí của từng lần xuất hiện, để tìm đúng cụm từ và các từ đứng gần nhau.
Q: IDF của BM25 xuất phát từ đâu?
A: Từ trọng số của Binary Independence Model khi chưa biết gì về độ liên quan (p = 0,5) và ước lượng u bằng tỉ lệ tài liệu chứa từ.
Q: Vì sao trang chỉ có một liên kết trỏ tới vẫn có thể có PageRank cao?
A: Phiếu được nhân với điểm của trang bầu: một phiếu từ trang rất quan trọng đáng giá hơn nhiều phiếu yếu.
Q: Vì sao không dùng thẳng tỉ lệ nhấp làm nhãn liên quan?
A: Nó lẫn thiên lệch vị trí: kết quả ở trên được nhìn nhiều hơn. Phải chia cho xác suất được nhìn.
```
