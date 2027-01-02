---
id: do-do-truy-hoi
title: Độ đo truy hồi: Recall@k, MRR, MAP, nDCG
part: 8
level: 1
minutes: 30
prereq: bm25
---
Hệ tìm kiếm trả về một **danh sách có thứ tự**. Độ đo phải trả lời hai câu: có tìm thấy không, và có ở trên cao không?

## Bảng độ đo

| Độ đo | Hỏi gì | Dùng khi |
|---|---|---|
| **Hit@k** | có ít nhất một kết quả đúng trong $k$? | FAQ |
| **Recall@k** | tìm được bao nhiêu phần tài liệu đúng? | bước lấy ứng viên, RAG |
| **Precision@k** | trong $k$ kết quả, bao nhiêu đúng? | ngữ cảnh hạn chế |
| **MRR** | kết quả đúng **đầu tiên** ở đâu? | chỉ cần một đáp án |
| **MAP** | precision trung bình tại mỗi vị trí đúng | nhiều tài liệu đúng, nhãn có/không |
| **nDCG@k** | thứ tự tốt đến đâu, với nhiều **mức** liên quan? | xếp hạng, BEIR/MTEB |
| ERR, RBP | người dùng dừng khi đã hài lòng | tìm kiếm web |

## Công thức

$$\text{MRR}=\frac1{|Q|}\sum_q\frac1{\text{rank}_q}\qquad \text{AP}=\frac{1}{R}\sum_{k}P@k\cdot rel_k\qquad \text{DCG@}k=\sum_{i=1}^k\frac{2^{rel_i}-1}{\log_2(i+1)}$$

::math::
**Nghĩa.** **MRR**: kết quả đúng đầu tiên ở hạng mấy, lấy nghịch đảo. **AP**: mỗi lần gặp tài liệu đúng thì ghi lại độ chính xác tới lúc đó, rồi lấy trung bình ($R$ là số tài liệu đúng, $rel_k$ bằng 1 nếu hạng $k$ đúng). **DCG**: cộng giá trị từng tài liệu, càng nằm dưới càng bị chia nhiều.

**Vì sao.** Người ta đọc từ trên xuống và bỏ dở giữa chừng, nên thứ ở trên phải đáng giá hơn. $\log_2(i+1)$ tăng chậm: hạng 1 chia 1, hạng 3 chia 2, hạng 7 chia 3. $2^{rel}-1$ khiến một tài liệu "rất đúng" hơn hẳn vài tài liệu "hơi đúng".

**Ví dụ.** Ba câu hỏi có kết quả đúng đầu tiên ở hạng 1, 2, 5: MRR $=(1+0{,}5+0{,}2)/3=0{,}57$. Tài liệu mức 3 đáng $2^3-1=7$ điểm ở hạng 1, nhưng chỉ 3,5 ở hạng 3.
::endmath::

nDCG chia DCG cho DCG của thứ tự lý tưởng nên nằm trong $[0,1]$. Có hai công thức DCG: bản trên dùng $2^{rel}-1$, còn `trec_eval` (và BEIR) dùng thẳng $rel$. Với nhãn 0/1 chúng bằng nhau; với nhiều mức thì khác, nên phải ghi rõ.

**Tính tay:** nhãn theo thứ tự trả về: đúng, sai, đúng; tổng cộng 2 tài liệu đúng.
$\text{RR}=1$; $\text{AP}=\frac12(\frac11+\frac23)=0.833$; $\text{DCG}=1+0+\frac1{2}=1.5$; lý tưởng $1+\frac1{1.585}=1.631$; $\text{nDCG}=0.920$.

::play ndcg::

```python
import numpy as np
def dcg(rel): rel = np.asarray(rel, float); return ((2 ** rel - 1) / np.log2(np.arange(2, len(rel) + 2))).sum()
def metrics(rel, all_rel=None, k=10):                     # rel: grades in returned order; all_rel: every relevant grade in the collection
    rel = np.asarray(rel); all_rel = np.asarray(rel if all_rel is None else all_rel); top = rel[:k]; hit = np.flatnonzero(rel > 0); R = (all_rel > 0).sum()
    return dict(recall=(top > 0).sum() / R, precision=(top > 0).sum() / k, RR=1 / (hit[0] + 1) if len(hit) else 0.,
                AP=sum((i + 1) / (r + 1) for i, r in enumerate(hit)) / R, nDCG=dcg(top) / dcg(np.sort(all_rel)[::-1][:k]))
show = lambda name, m: print(f"{name:26s}", {a: round(float(b), 3) for a, b in m.items()})
show("by hand", metrics([1, 0, 1], k=3)); assert abs(metrics([1, 0, 1], k=3)["nDCG"] - .920) < 1e-3
G = [3, 2, 1]                                              # three relevant documents with grades 3, 2, 1
for name, r in {"best first": [3, 2, 1, 0, 0], "worst first": [1, 2, 3, 0, 0], "found only one": [3, 0, 0, 0, 0], "all found, low": [0, 0, 3, 2, 1]}.items(): show(name, metrics(r, G, 5))
```

"best first" và "worst first" giống hệt nhau ở mọi độ đo trừ **nDCG**: chỉ nó hiểu mức độ liên quan.

## Lấy nhãn từ đâu?

- **Pooling** (TREC): gộp top-$k$ của nhiều hệ, người chấm phần gộp.
- **LLM chấm** (UMBRELA): rẻ, tương quan cao ở mức hệ thống, nhưng thiên vị hệ dùng cùng LLM.
- **Tự sinh**: LLM viết câu hỏi từ từng đoạn. Dễ quá mức vì câu hỏi trùng chữ với đoạn.
- **Click**: nhiều nhưng lệch theo vị trí; cần inverse propensity.

> **Bẫy lỗ hổng nhãn:** tài liệu **chưa được chấm** bị coi là sai. Hệ mới tìm ra thứ hay mà nhóm cũ chưa thấy sẽ bị phạt oan. Kiểm tra tỷ lệ chưa chấm trong top-k (judged@k), hoặc dùng bpref.

```python
rng = np.random.default_rng(1); a = rng.beta(6, 4, 50); b = np.clip(a + rng.normal(.02, .08, 50), 0, 1)        # per-query nDCG of two systems
d = b - a; boot = d[rng.integers(50, size=(10000, 50))].mean(1); signs = rng.choice([-1, 1], (10000, 50))
print(f"gain {d.mean():+.3f}, 95% CI [{np.quantile(boot, .025):+.3f}, {np.quantile(boot, .975):+.3f}], permutation p = {(abs((signs * d).mean(1)) >= abs(d.mean())).mean():.3f}")
```

So hai hệ trên **cùng câu hỏi**, kèm khoảng tin cậy. 50 câu hỏi hiếm khi đủ để thấy chênh lệch 0,02.

## Đo trên người dùng thật: A/B và xen kẽ

Nhãn ngoại tuyến không phải người dùng. **A/B**: chia người dùng thành hai nhóm, so lượt click hoặc tỉ lệ xong việc; người dùng khác nhau nhiều nên cần mẫu lớn. **Xen kẽ** (interleaving): trộn kết quả của hai hệ vào **một** danh sách cho **cùng** một người rồi đếm click thuộc về hệ nào. Kiểu **team draft** giống chia đội đá bóng: mỗi vòng tung đồng xu xem ai chọn trước, mỗi hệ lấy tài liệu cao nhất chưa có mặt.

```python
def team_draft(A, B, rng, k=6):                                    # returns [(document, team)]: a click counts for that team
    out, seen = [], set()
    while len(out) < k:
        for team in rng.permutation(2):                            # a coin flip decides who picks first this round
            d = next((d for d in (A, B)[team] if d not in seen), None)
            if d is not None and len(out) < k: out.append((d, "AB"[team])); seen.add(d)
    return out
rng = np.random.default_rng(0); print(team_draft(["d1", "d2", "d3", "d4"], ["d2", "d5", "d1", "d6"], rng))

rate_a, rate_b, trials = 1., 1.1, 400                              # B truly earns 10% more clicks per unit of activity
for n in (300, 3000):
    act = rng.lognormal(0, 1.2, (trials, n)); h = n // 2           # some users click 50 times more than others
    ab = rng.poisson(act[:, h:] * rate_b).mean(1) > rng.poisson(act[:, :h] * rate_a).mean(1)
    il = rng.poisson(act * rate_b / 2).sum(1) > rng.poisson(act * rate_a / 2).sum(1)      # each team owns half of every list
    print(f"{n} users: A/B picks the better system in {ab.mean():.0%} of trials, interleaving in {il.mean():.0%}")
```

Mỗi người tự so hai hệ nên khác biệt giữa người với người (có người click gấp 50 lần người khác) bị triệt tiêu; A/B thì phải chịu trọn. Đổi lại, xen kẽ chỉ nói hệ nào được ưa hơn, không đo được tác động lên doanh thu hay việc quay lại.

## Chọn cho RAG

Bước tìm kiếm: **Recall@k** với $k$ bằng số ứng viên đưa vào rerank. Sau rerank: nDCG hoặc precision ở số đoạn thật sự đưa cho LLM. Rồi đo câu trả lời: [[rag-eval]].

```quiz
Q: Khi nào dùng MRR thay vì nDCG?
A: Khi người dùng chỉ cần một đáp án đúng và ta quan tâm nó đứng ở vị trí nào.
Q: Vì sao nDCG chia cho DCG lý tưởng?
A: Để các câu hỏi có số tài liệu đúng khác nhau so sánh được với nhau trên thang 0–1.
Q: "Lỗ hổng nhãn" hại hệ nào?
A: Hệ mới tìm được tài liệu tốt chưa ai chấm; chúng bị tính là sai.
Q: Độ đo nào quan trọng nhất ở bước lấy ứng viên trước rerank?
A: Recall@k, vì reranker không thể cứu tài liệu không được lấy lên.
```
