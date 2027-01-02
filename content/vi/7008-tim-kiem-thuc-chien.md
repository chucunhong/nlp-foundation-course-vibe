---
id: tim-kiem-thuc-chien
title: Thủ thuật tìm kiếm: cắt đoạn, lọc, gộp điểm, tự biết khi tìm hụt
part: 7
level: 2
minutes: 45
prereq: ann rag
---
Bài này gom những kỹ thuật ít nằm trong bài báo mà nằm trong blog và tài liệu của người làm vector DB, vì chúng chỉ lộ ra khi hệ thống chạy thật: bộ lọc làm đứt đồ thị, đoạn văn mất ngữ cảnh, hai thang điểm không cộng được, và lần tìm hụt mà không ai biết.

## Tìm bằng cái này, đọc bằng cái kia

Đoạn dùng để **tìm** không cần là đoạn đưa cho LLM **đọc**. Phần lớn mẹo cắt đoạn là các cách tách hai việc đó:

| Kỹ thuật | Lập chỉ mục cái gì | Đưa LLM cái gì |
|---|---|---|
| **Sentence window** | từng câu | câu đó và vài câu quanh nó |
| **Auto-merging** | đoạn con trong cây | đoạn cha, khi đủ nhiều con của nó được tìm thấy |
| **Tiêu đề ngữ cảnh** (chunk header) | tên tài liệu + tên mục + đoạn | như trên |
| **Mệnh đề** (proposition) | từng sự thật đứng một mình, do LLM viết lại | sự thật hoặc đoạn chứa nó |
| **HyPE** | các **câu hỏi** mà đoạn trả lời được, sinh sẵn | đoạn gốc |
| **Ghép đoạn liền** (relevant segment extraction) | đoạn thường | khúc liên tục, kể cả đoạn kẹp giữa hai đoạn trúng |

**HyPE khác HyDE** ([[rag]]) ở chỗ trả tiền: HyDE gọi LLM ở **mỗi câu hỏi**, HyPE gọi một lần khi lập chỉ mục, rồi so câu hỏi với câu hỏi.

Cách thử rẻ nhất: thêm tiêu đề ngữ cảnh. Nó không cần đổi kiến trúc, và chữa đúng lỗi hay gặp: đoạn viết "công ty", "điều này" mà không nói công ty nào.

**Đừng đưa năm đoạn nói cùng một điều.** MMR ([[hoi-dap]]) trừ điểm đoạn giống đoạn đã chọn. **Dartboard** (2024) đặt lại mục tiêu: chọn tập đoạn sao cho *ít nhất một* đoạn gần với điều người dùng cần; sự đa dạng tự xuất hiện, không cần thêm một số hạng riêng.

## Bộ lọc làm vỡ đồ thị

"Tìm hợp đồng giống cái này, **chỉ của chi nhánh Huế**." HNSW đi từ điểm này sang láng giềng ([[ann]]). Nếu chỉ 4% điểm qua lọc và mỗi điểm có 21 cạnh, thì trung bình còn $21\times0{,}04=0{,}84$ cạnh dùng được: đồ thị vỡ thành đảo, và cuộc đi dừng ở đảo đầu tiên.

| Cách | Ý | Giá |
|---|---|---|
| Lọc sau | tìm 10 rồi bỏ điểm sai | có thể còn 0 kết quả |
| Quét thẳng | đọc danh sách điểm qua lọc, so từng cái | rất tốt khi còn ít điểm |
| **ACORN-1** | láng giềng bị loại thì nhìn **láng giềng của nó** | chậm hơn lúc tìm |
| **Thêm cạnh** khi lập chỉ mục | nối các điểm cùng giá trị thuộc tính | lập chỉ mục chậm hơn |

[Qdrant](https://qdrant.tech/articles/filtered-vector-search-acorn/) đo trên một triệu vector (Recall@10, `ef`=64):

| Còn lại sau lọc | Đồ thị thường | + ACORN | Thêm cạnh |
|---|---|---|---|
| 20% | 62,9% | 98,9% | 94,8% |
| 10% | 20,6% | 98,1% | 99,0% |
| 1% | 0,1% | 67,7% | 99,8% |

Đó là một máy, một bộ dữ liệu, do nhà cung cấp tự đo: đọc **xu hướng**, đừng đọc số lẻ. Khi còn vài trăm điểm, quét thẳng thắng mọi đồ thị; bộ lập kế hoạch tốt tự chọn cách theo từng câu hỏi.

```python
import numpy as np, heapq
rng = np.random.default_rng(0); n, d, M = 3000, 12, 14
X = rng.normal(size=(n, d)); D = ((X[:, None] - X[None]) ** 2).sum(-1); near = D.argsort(1)[:, 1:M+1]
def search(q, ok, mode, extra=None, ef=40, k=10):
    dq = ((X - q) ** 2).sum(1); s = int(np.flatnonzero(ok)[0]); seen = {s}; cand = [(dq[s], s)]; best = [(-dq[s], s)]
    while cand:
        c, u = heapq.heappop(cand)
        if len(best) >= ef and c > -best[0][0]: break
        nb = list(near[u]) + (list(extra[u]) if extra is not None else [])
        if mode == "acorn": nb += [w for v in near[u] if not ok[v] for w in near[v]]        # step over a rejected neighbour
        for v in nb:
            if ok[v] and v not in seen:
                seen.add(v); heapq.heappush(cand, (dq[v], v)); heapq.heappush(best, (-dq[v], v))
                if len(best) > ef: heapq.heappop(best)
    return {v for _, v in sorted(best, reverse=True)[:k]}
print("kept   plain  acorn  extra edges")
for keep in (.5, .2, .1, .03):
    ok = rng.random(n) < keep; ids = np.flatnonzero(ok); extra = np.zeros((n, M), int)
    extra[ids] = ids[D[np.ix_(ids, ids)].argsort(1)[:, 1:M+1]]                                # links between points that share the attribute
    R = {m: [] for m in ("plain", "acorn", "extra")}
    for q in rng.normal(size=(30, d)):
        truth = set(ids[((X[ids] - q) ** 2).sum(1).argsort()[:10]])
        for m in R: R[m].append(len(truth & search(q, ok, m, extra if m == "extra" else None)) / 10)
    print(f"{keep:4.0%} " + "".join(f"{np.mean(v):7.0%}" for v in R.values()))
```

::play filterhnsw::

> **Bẫy:** đừng đo recall chỉ trên câu hỏi không lọc. Hệ thống thật gần như câu nào cũng lọc (khách hàng, quyền, ngày), và lỗi này **im lặng**: vẫn trả về 10 kết quả, chỉ là 10 kết quả sai.

::more PathSeer: chọn cách lọc tại từng nút::

**PathSeer** (SIGMOD 2026, [Weaviate giải thích](https://weaviate.io/blog/pathseer-filtered-vector-search)) coi đây là một lựa chọn **tại từng nút**, không phải cho cả câu hỏi: *tính khoảng cách trước* (không đứt đồ thị nhưng phí công) hay *kiểm bộ lọc trước* (rẻ nhưng dễ đứt)? Bản dùng trong Weaviate: lúc danh sách ứng viên chưa đầy thì nhìn cả hàng xóm bậc hai; đầy rồi thì từ một nút **không** khớp bộ lọc, bỏ qua các hàng xóm cũng không khớp. Nút không khớp nhưng nằm cạnh nút khớp vẫn được giữ làm **cầu**.

::end::

::more Cắt bớt câu hỏi thưa::

Với SPLADE, phần lớn trọng số dồn vào vài chiều. Chỉ giữ $N$ chiều nặng nhất của **câu hỏi** thì phải đọc ít danh sách posting hơn. Ý lấy từ SEISMIC; Qdrant có tham số [`max_sparse_dims`](https://qdrant.tech/articles/sparse-query-cutting/). Cắt câu hỏi chứ không cắt tài liệu, nên đổi ý lúc nào cũng được mà không phải lập lại chỉ mục.

::end::

## Nhiều vector mỗi tài liệu, tìm như một: MUVERA

ColBERT ([[dense-retrieval]]) giữ một vector cho mỗi token và chấm bằng MaxSim. Tốt nhưng HNSW không phục vụ được phép chấm đó. **MUVERA** (2024) đổi cả túi vector thành **một** vector dài:

1. Chia không gian bằng vài mặt phẳng ngẫu nhiên (SimHash): mỗi token rơi vào một ô.
2. Câu hỏi: **cộng** các token trong ô. Tài liệu: lấy **trung bình** trong ô; ô trống thì mượn token gần nhất.
3. Nối các ô lại, lặp với vài bộ mặt phẳng khác. Tích vô hướng của hai vector này xấp xỉ MaxSim.

Tìm bằng vector đó, rồi chấm lại nhóm đầu bằng MaxSim thật.

```python
def fde(T, planes, is_query):                                       # T: (tokens, dim) -> one fixed-length vector
    out = []
    for H in planes:
        b = ((T @ H.T > 0) @ (1 << np.arange(len(H)))); cells = np.zeros((2 ** len(H), T.shape[1]))
        for c in range(len(cells)):
            hit = T[b == c]
            if is_query: cells[c] = hit.sum(0)
            elif len(hit): cells[c] = hit.mean(0)
            else: cells[c] = T[np.argmin([bin(int(x) ^ c).count("1") for x in b])]          # empty cell: borrow the closest token
        out.append(cells.ravel())
    return np.concatenate(out) / np.sqrt(len(planes))
unit = lambda A: A / np.linalg.norm(A, axis=-1, keepdims=True)
topic = unit(rng.normal(size=(40, 16)))
docs = [unit(topic[rng.choice(40, 12)] + .3 * rng.normal(size=(12, 16))) for _ in range(300)]
planes = [rng.normal(size=(3, 16)) for _ in range(20)]; F = np.array([fde(t, planes, False) for t in docs]); hit = {1: 0, 10: 0, 30: 0}
for _ in range(100):
    i = rng.integers(300); q = unit(docs[i][:4] + .35 * rng.normal(size=(4, 16)))
    exact = int(np.argmax([(q @ t.T).max(1).sum() for t in docs])); order = np.argsort(-F @ fde(q, planes, True))
    for k in hit: hit[k] += exact in order[:k]
print("best MaxSim document found in the top k by the single vector:", hit)
```

## Gộp điểm: ba cách

| Cách | Công thức | Mất gì |
|---|---|---|
| **RRF** | $\sum 1/(60+\text{hạng})$ | mọi thông tin về **khoảng cách** điểm |
| **Relative score** (min–max) | kéo mỗi danh sách về 0–1 rồi cộng có trọng số | một điểm ngoại lai ép dẹt phần còn lại |
| **DBSF** | kéo theo trung bình ± 3 độ lệch chuẩn | cần danh sách đủ dài |

RRF an toàn khi chưa có nhãn. Có vài trăm câu hỏi có nhãn thì thử relative score với trọng số được chỉnh.

```python
bm25 = {"a": 31.0, "b": 12.1, "c": 11.8, "d": 3.0}; dense = {"b": .83, "d": .82, "a": .80, "e": .55}
def rrf(L): return {k: 1 / (60 + i) for i, k in enumerate(sorted(L, key=L.get, reverse=True), 1)}
def minmax(L): lo, hi = min(L.values()), max(L.values()); return {k: (v - lo) / (hi - lo) for k, v in L.items()}
def dbsf(L): m, s = np.mean(list(L.values())), np.std(list(L.values())); return {k: float(np.clip((v - m + 3 * s) / (6 * s), 0, 1)) for k, v in L.items()}
for f in (rrf, minmax, dbsf):
    A, B = f(bm25), f(dense); S = {k: round(A.get(k, 0) + B.get(k, 0), 4) for k in A | B}; print(f"{f.__name__:7s}", dict(sorted(S.items(), key=lambda t: -t[1])))
```

`a` vượt xa ở BM25. RRF không thấy điều đó nên chọn `b`; hai cách kia chọn `a`.

## Biết mình vừa tìm hụt, không cần hỏi LLM

**Dự đoán chất lượng truy vấn** (query performance prediction) đọc chính kết quả vừa tìm để đoán nó có dùng được không:

- **Độ tản** của điểm: tìm trúng thì vài điểm đầu vượt lên; lạc thì cả nhóm sát nhau.
- **Đồng thuận**: BM25 và dense có chung kết quả không? Hai model embedding có chung không?
- **Độ phủ**: các tên riêng trong câu hỏi có xuất hiện trong đoạn không?

[Thử nghiệm của Qdrant](https://qdrant.tech/articles/predicting-weak-retrieval/) trên ba kho: tín hiệu tốt nhất mỗi kho chỉ đạt AUC khoảng 0,73–0,76, và **không tín hiệu nào tốt nhất ở cả ba**. Với câu hỏi nhiều bước, lần tìm đầu trông rất tự tin mà vẫn thiếu mắt xích, nên các tín hiệu rẻ khó thấy. Cách dùng: đo trên nhãn của bạn, rồi dùng tín hiệu để **quyết định khi nào** đáng trả tiền cho viết lại câu hỏi, rerank hay agent.

**Phản hồi liên quan** (relevance feedback) là bước tiếp theo, và rất cũ: Rocchio (thập niên 1970) kéo vector câu hỏi về phía tài liệu tốt và đẩy khỏi tài liệu xấu, $q'=\alpha q+\beta\,\overline{d^+}-\gamma\,\overline{d^-}$. Bản hiện đại cho reranker hoặc LLM chấm vài kết quả đầu thay người.

::math::
**Nghĩa.** $q$ là vector câu hỏi, $\overline{d^+}$ là trung bình các tài liệu được đánh giá là **đúng ý**, $\overline{d^-}$ là trung bình các tài liệu sai ý. $\alpha,\beta,\gamma$ là ba núm trọng lượng.

**Vì sao.** Người hỏi hay dùng chữ khác tài liệu. Kéo câu hỏi về phía tài liệu tốt là mượn luôn cách nói của chúng. $\gamma$ thường nhỏ vì "sai ý" có vô vàn kiểu, không chỉ rõ nên đi đâu.

**Ví dụ.** $\alpha=1,\beta=0{,}75,\gamma=0{,}15$. Hai chiều là "xe" và "ô tô". $q=(1,0)$, tài liệu đúng $(0{,}5;1)$, tài liệu sai $(1;0)$: $q'=(1+0{,}375-0{,}15;\ 0{,}75)=(1{,}225;0{,}75)$. Câu hỏi giờ tìm được cả "ô tô".
::endmath::

## Chuyện BM42: đọc cả phần đính chính

Năm 2024 Qdrant công bố **BM42**, thay tần suất từ trong BM25 bằng attention, với benchmark nói nó tốt hơn. Bộ chấm có lỗi. [Bài viết hiện nay](https://qdrant.tech/articles/bm42/) mở đầu bằng lời đính chính: BM42 **không** vượt BM25, chỉ nên coi là thử nghiệm. Nhóm viết tiếp **miniCOIL**: giữ công thức BM25, thêm một vector rất nhỏ cho mỗi từ để phân biệt nghĩa ("bat" con dơi và "bat" gậy bóng chày).

Hai bài học. Blog kỹ thuật cho bạn thứ mà bài báo không có, nhưng **không ai phản biện trước khi đăng**. Và khi mốc so sánh cũ như BM25 thua dễ dàng, hãy nghi bộ chấm trước.

```quiz
Q: HyPE và HyDE khác nhau ở chỗ nào?
A: HyDE sinh câu trả lời giả định khi có câu hỏi, tốn một lần gọi LLM mỗi câu. HyPE sinh sẵn các câu hỏi cho mỗi đoạn khi lập chỉ mục.
Q: Vì sao lọc làm HNSW mất kết quả?
A: Phần lớn láng giềng bị loại nên đồ thị vỡ thành đảo, và cuộc tìm kẹt ở một đảo.
Q: ACORN-1 sửa bằng cách nào?
A: Khi một láng giềng bị loại, nó nhìn tiếp láng giềng của láng giềng đó, nên bước qua được chỗ đứt. Giá là chậm hơn lúc tìm.
Q: MUVERA dùng để làm gì?
A: Biến nhiều vector token thành một vector dài mà tích vô hướng xấp xỉ MaxSim, để tìm nhanh bằng chỉ mục thường rồi chấm lại.
Q: RRF bỏ mất thông tin gì?
A: Khoảng cách điểm: kết quả vượt xa và kết quả hơn sát nút được tính như nhau.
Q: Khi nào tín hiệu độ tản không báo được lần tìm hụt?
A: Khi câu hỏi nhiều bước: lần tìm đầu trông tự tin nhưng thiếu mắt xích mà câu hỏi không nhắc tới.
```
