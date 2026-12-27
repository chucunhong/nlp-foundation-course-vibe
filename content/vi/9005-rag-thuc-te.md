---
id: rag-thuc-te
title: RAG thực tế: từ bản demo đến hệ thống dùng được
part: 9
level: 2
minutes: 45
prereq: rag rag-eval
---
Demo RAG mất một buổi chiều. Khoảng cách từ đó đến hệ thống người ta tin được nằm ở bốn chỗ: **nạp tài liệu**, **quyền truy cập**, **biết im lặng**, và **đo trước khi đổi**.

## Bản đồ hệ thống

```text
Nguồn → trích chữ → làm sạch → cắt đoạn + siêu dữ liệu → nhúng → chỉ mục (vector + BM25)
Source → parse    → clean    → chunk + metadata        → embed → index (vector + BM25)
                                                                      │
Câu hỏi → viết lại → lọc QUYỀN → truy hồi lai → rerank → đủ bằng chứng? → sinh + trích dẫn → kiểm → trả lời
Question → rewrite → ACL filter → hybrid search → rerank → enough evidence? → generate + cite → check → answer
```

## Nạp tài liệu: nơi hỏng nhiều nhất

- **Mở 20 tài liệu đã trích chữ ra đọc.** Bảng vỡ, hai cột trộn vào nhau, đầu trang lặp lại: không model nào cứu được.
- PDF quét, bảng phức tạp: dùng model thị giác đọc tài liệu, hoặc truy hồi thẳng trên ảnh trang ([[rag-nang-cao]]).
- Siêu dữ liệu tối thiểu: nguồn, tiêu đề mục, ngày hiệu lực, phiên bản, **ai được xem**.
- **Cập nhật từng phần**: băm nội dung từng đoạn, chỉ nhúng lại đoạn đổi, và nhớ **xóa** đoạn không còn.

```python
import hashlib, math, re
from collections import Counter
class Store:
    def __init__(self): self.chunks, self.embedded = {}, 0                                         # key -> chunk
    def sync(self, doc, text, groups):
        """Make the index match the document: add what is new, delete what is gone, skip what is unchanged."""
        want = {hashlib.sha256(f"{doc}|{sorted(groups)}|{p}".encode()).hexdigest()[:12]: dict(doc=doc, text=p, groups=set(groups)) for p in text.split("\n") if p.strip()}
        old = {k for k, c in self.chunks.items() if c["doc"] == doc}; new = want.keys() - old; gone = old - want.keys()
        for k in gone: del self.chunks[k]
        for k in new: self.chunks[k] = want[k]; self.embedded += 1                                 # the only place that pays for embeddings
        return f"{doc}: +{len(new)} -{len(gone)} ={len(want) - len(new)}"
    def search(self, q, user_groups, k=2):
        C = [c for c in self.chunks.values() if c["groups"] & user_groups]                         # permission filter BEFORE ranking
        tok = lambda s: re.findall(r"\w+", s.lower()); df = Counter(t for c in C for t in set(tok(c["text"])))
        idf = lambda t: math.log(1 + len(C) / df[t]) if df[t] else 0.
        need = sum(math.log(1 + len(C) / max(df[t], .5)) for t in set(tok(q))) or 1.
        return sorted(((sum(idf(t) for t in set(tok(q)) & set(tok(c["text"]))) / need, c["doc"], c["text"]) for c in C), reverse=True)[:k]
db = Store()
print(db.sync("handbook", "Annual leave is 12 days per year\nRemote work needs manager approval\nOffice opens at 8 am", ["all"]))
print(db.sync("payroll", "Director salary is 9000 per month", ["hr"]))
print(db.sync("handbook", "Annual leave is 14 days per year\nRemote work needs manager approval\nOffice opens at 8 am", ["all"]), "| embeddings computed:", db.embedded)
def answer(q, groups, floor=.3):
    hits = db.search(q, groups); s, doc, text = hits[0]
    return f"{text} [{doc}] (score {s:.2f})" if s >= floor else f"I could not find this in the documents you can access. (best score {s:.2f})"
for q, g in (("how many days of annual leave", {"all"}), ("director salary per month", {"all"}), ("director salary per month", {"all", "hr"}), ("parking fee policy", {"all"})): print(f"{q!r:34s} {sorted(g)} -> {answer(q, g)}")
```

Ba điều cần thấy: sửa một dòng chỉ nhúng lại một đoạn; số cũ "12 ngày" **biến mất** chứ không nằm cạnh số mới; người ngoài phòng nhân sự nhận câu "không tìm thấy", không phải câu "bạn không có quyền xem lương", vì câu đó đã lộ rằng tài liệu tồn tại.

> **Bẫy bảo mật:** lọc quyền phải ở tầng truy hồi. Đưa hết cho model rồi dặn "đừng tiết lộ" không phải là phân quyền.

## Biết im lặng

Ngưỡng từ chối là **đánh đổi**: ngưỡng cao thì bớt bịa nhưng từ chối nhầm câu trả lời được. Đặt nó bằng dữ liệu: tập có cả câu **không có đáp án** trong kho (khoảng 20–30%), vẽ hai tỉ lệ lỗi theo ngưỡng. Xem [[rag-eval]] và playground `threshold`.

::play threshold::

## Đo trước khi đổi

Cổng kiểm: mỗi thay đổi (cỡ đoạn, embedding, prompt, model) chạy lại toàn bộ tập câu hỏi. So **theo cặp**, vì cùng câu hỏi thì nhiễu triệt tiêu:

```python
def sign_test(old, new):
    b, c = sum(o and not n for o, n in zip(old, new)), sum(n and not o for o, n in zip(old, new)); n = b + c      # only disagreements carry information
    return b, c, min(1., 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.
import random
r = random.Random(4); old = [r.random() < .78 for _ in range(200)]
small = [r.random() < .97 if o else r.random() < .12 for o in old]; big = [o or r.random() < .45 for o in old]
for name, new in (("tweak A", small), ("tweak B", big)):
    b, c, p = sign_test(old, new); print(f"{name}: {sum(old) / 2:.1f}% -> {sum(new) / 2:.1f}%   broke {b}, fixed {c}, p = {max(p, .001):.3f}  {'not proven: keep the old version' if p >= .05 else 'better: ship it' if c > b else 'worse: reject'}")
```

Đọc **những câu bị hỏng thêm**, không chỉ nhìn trung bình.

::more Đổi model embedding mà không dừng hệ thống::

Vector của hai model **không so được với nhau**, kể cả khi cùng số chiều. Cách an toàn: lập chỉ mục mới song song, đo, rồi chuyển; tốn gấp đôi chỗ trong thời gian đó. Khi không đủ chỗ, phải chuyển dần, và có lúc một nửa kho dùng model cũ, một nửa dùng model mới. Gộp hai danh sách thế nào?

- **Điểm thô**: thang khác nhau, một bên luôn thắng.
- **RRF**: hỏng, vì nó giả định cùng tài liệu có thể xuất hiện ở cả hai danh sách. Khi mới chuyển 5%, tài liệu hạng nhất của nhóm 5% đó vẫn được coi ngang hạng nhất của 95% còn lại.
- **z-score theo tập tham chiếu** ([Weaviate, 12/2026](https://weaviate.io/blog/migrating-embeddings-in-place)): nhúng sẵn vài nghìn tài liệu bằng **cả hai** model. Với mỗi câu hỏi, lấy trung bình và độ lệch chuẩn của nhóm điểm cao nhất trên tập đó, rồi đổi mọi điểm thành "hơn một kết quả tốt điển hình bao nhiêu độ lệch chuẩn".

```python
import numpy as np
rng = np.random.default_rng(0); D, Q = 4000, 300; topic = rng.normal(size=(D, 32)); topic /= np.linalg.norm(topic, axis=1, keepdims=True); gold = rng.integers(D, size=Q)
def model(noise, shift, scale):                                                      # each model has its own noise and its own score range
    s = topic[gold] @ topic.T + rng.normal(0, noise, (Q, D)); return shift + scale * s
old, new = model(.20, .6, .15), model(.14, .1, .5); order = rng.permutation(D); ref = rng.choice(D, 500, replace=False)
def z(s): top = np.sort(s[:, ref], 1)[:, -25:]; return (s - top.mean(1, keepdims=True)) / top.std(1, keepdims=True)
def hit(score): return (score.argmax(1) == gold).mean()
def rrf(s, mask): t = np.where(mask, s, -np.inf); r = (-t).argsort(1).argsort(1); return np.where(mask, 1 / (60 + r), 0) + 1e-9 * rng.random(s.shape)
zo, zn = z(old), z(new); print("share migrated | raw scores |  RRF | reference z-score")
for f in (0, .05, .25, .5, .75, .95, 1):
    m = np.zeros(D, bool); m[order[:int(f * D)]] = True
    print(f"{f:14.0%} | {hit(np.where(m, new, old)):10.2f} | {hit(np.maximum(rrf(new, m), rrf(old, ~m))):4.2f} | {hit(np.where(m, zn, zo)):.2f}")
```

Nếu model mới chỉ là bản **tinh chỉnh nhẹ** của model cũ, thử trước cách rẻ nhất: đổi model cho câu hỏi ngay, nhúng lại tài liệu dần dần. Có dùng được không thì phải đo.

::end::

## Khi câu trả lời sai: tìm tầng hỏng

| Kiểm lần lượt | Nếu không | Sửa |
|---|---|---|
| Đáp án có trong kho? | thiếu tài liệu | nạp thêm |
| Có trong một đoạn đọc được? | trích/cắt hỏng | parser, cỡ đoạn |
| Nằm trong top 50? | truy hồi | lai BM25, viết lại câu hỏi, embedding |
| Nằm trong top 5? | xếp hạng | reranker |
| Model dùng đúng? | sinh | prompt, model, bớt đoạn nhiễu |

Đây là RAG triad nhìn từ phía người sửa lỗi: đừng đổi model khi lỗi ở parser.

## Độ trễ và tiền

Ngân sách ví dụ: viết lại 200 ms, truy hồi 50 ms, rerank 100 ms, token đầu 500 ms. Chạy song song BM25 và vector; bỏ bước viết lại khi câu hỏi đã rõ; hiện nguồn trước khi chữ chạy ra. Ngữ cảnh dài hơn **không** tự động tốt hơn: 5 đoạn đúng thường hơn 50 đoạn lẫn lộn.

## Kho nhỏ thì đừng làm RAG

Toàn bộ tài liệu dưới vài trăm nghìn token và ít đổi? Đưa **thẳng vào ngữ cảnh** với prompt caching: không có lỗi truy hồi. So tiền và chất lượng rồi hãy dựng hệ thống.

```quiz
Q: Vì sao phải lọc quyền trước khi xếp hạng?
A: Đoạn không được xem không bao giờ được tới model; dặn model giữ kín không phải phân quyền.
Q: Khi tài liệu sửa một dòng, chỉ mục nên làm gì?
A: So mã băm: thêm đoạn mới, xóa đoạn cũ, giữ nguyên phần không đổi.
Q: Vì sao tập đánh giá cần câu không có đáp án?
A: Để đo tỉ lệ bịa khi đáng ra phải từ chối, và để đặt ngưỡng.
Q: Đáp án nằm ở vị trí 30 của truy hồi thì sửa tầng nào?
A: Xếp hạng: truy hồi đã lấy được, reranker cần đưa nó lên.
```
