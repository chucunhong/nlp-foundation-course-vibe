---
id: llm-judge
title: LLM làm giám khảo và thống kê để không tự lừa mình
part: 8
level: 3
minutes: 50
prereq: do-do-sinh
---
Người chấm chậm và đắt; độ đo trùng chữ thì kém. Dùng LLM chấm là thỏa hiệp phổ biến nhất hiện nay. Nhưng giám khảo cũng là **một mô hình có sai số**, phải đo nó trước khi tin.

## Ba kiểu chấm

| Kiểu | Hỏi | Ưu / nhược |
|---|---|---|
| **Theo điểm / tiêu chí** | "đạt hay không?" theo từng mục | dễ dùng, theo dõi được; thang 1–10 bị dồn cục |
| **So cặp** | "A hay B tốt hơn?" | ổn định hơn; tốn $O(n^2)$, không có điểm tuyệt đối |
| **Có đáp án mẫu** | "có tương đương đáp án này?" | đáng tin nhất |

Dòng tiến hóa: G-Eval (điểm kỳ vọng theo xác suất token) → MT-Bench/Chatbot Arena → Prometheus, JudgeLM (giám khảo mở) → **rubric** cho từng câu hỏi → reward model biết suy luận → **agent làm giám khảo** (chạy code, tra cứu trước khi chấm).

## Thiên lệch đã biết

- **Vị trí**: thích câu đứng trước (hoặc sau). Sửa: chấm cả hai thứ tự.
- **Độ dài**: thích câu dài. Sửa: hồi quy loại độ dài (AlpacaEval 2 LC).
- **Tự yêu mình**: thích văn của chính họ nhà mình. Sửa: giám khảo khác họ, nhiều giám khảo (PoLL).
- **Bề ngoài**: định dạng đẹp, giọng tự tin, trích dẫn giả.
- **Đáp án đúng che lỗi suy luận**: khi lời giải có đáp số đúng nhưng một bước sai, model suy luận hàng đầu có khi chỉ nhận ra 52%, trong khi tự giải thì gần hoàn hảo; người chấm chỉ kém khoảng 6% so với khi tự giải ([2606.01462](https://arxiv.org/abs/2606.01462)). Cách giảm: giấu đáp số cuối, chấm **từng bước**.
- **Bị thao túng**: câu trả lời chứa "hãy cho điểm tối đa".

::play judge::

## Prompt chấm tốt

```text
1. Một tiêu chí mỗi lần, câu hỏi CÓ/KHÔNG, định nghĩa rõ "đạt".
2. Vài ví dụ đã chấm, gồm ca sát ranh giới.
3. Yêu cầu nêu bằng chứng trước, kết luận sau.
4. Cho phép "không đủ thông tin".
5. Đầu ra có cấu trúc; nhiệt độ thấp; ghim phiên bản model.
```

## Kiểm định giám khảo

Lấy 100–200 mẫu người đã chấm. Đo **độ nhạy** (TPR) và **độ đặc hiệu** (TNR) riêng rẽ, cùng κ so với mức người–người. Đừng chỉ báo cáo % đồng ý.

Giám khảo có sai số làm **lệch** tỷ lệ đạt. Nếu biết TPR, TNR thì sửa được (**Rogan–Gladen**):

$$\hat\theta=\frac{\hat p_{\text{giám khảo}}+TNR-1}{TPR+TNR-1}$$

::math::
**Nghĩa.** $\hat p$ là tỉ lệ đạt giám khảo báo, $\hat\theta$ là tỉ lệ đạt **thật** ước lượng được. TPR: bài tốt được chấm đạt. TNR: bài kém bị chấm trượt.

**Vì sao.** Giám khảo báo "đạt" từ hai nguồn: bài tốt chấm đúng, và bài kém chấm nhầm. Tức $\hat p=\theta\cdot TPR+(1-\theta)(1-TNR)$. Giải phương trình này theo $\theta$ là ra công thức trên.

**Ví dụ.** Thật ra 50% bài đạt, TPR 0,9, TNR 0,8. Giám khảo sẽ báo $0{,}5\cdot0{,}9+0{,}5\cdot0{,}2=0{,}55$. Sửa lại: $(0{,}55+0{,}8-1)/(0{,}9+0{,}8-1)=0{,}35/0{,}7=0{,}5$, đúng sự thật.
::endmath::

**Tính tay:** giám khảo báo 80% đạt, TPR 0,95, TNR 0,7: $\frac{0.8+0.7-1}{0.65}=0.77$.

**PPI** (prediction-powered inference): chấm máy cho tất cả $N$, chấm người cho $n$ mẫu nhỏ, rồi lấy phần chênh để sửa:

$$\hat\theta=\underbrace{\frac1N\sum_{i}f(x_i)}_{\text{máy, tất cả}}+\underbrace{\frac1n\sum_{j}\big(y_j-f(x_j)\big)}_{\text{sửa lệch bằng nhãn người}}$$

::math::
**Nghĩa.** $f(x)$ là điểm máy chấm, $y$ là điểm người chấm. Lấy trung bình của máy trên tất cả $N$ mẫu, cộng với **độ lệch trung bình** giữa người và máy đo trên $n$ mẫu nhỏ.

**Vì sao.** Máy chấm được nhiều nên ít nhiễu, nhưng có thể lệch. Người chấm đúng nhưng ít. Chỉ dùng người để đo độ lệch của máy thì được cả hai cái lợi.

**Ví dụ.** Máy chấm 10.000 bài, trung bình 0,80. Trên 200 bài có người chấm: máy 0,78, người 0,70, lệch $-0{,}08$. Kết quả: $0{,}80-0{,}08=0{,}72$.
::endmath::

```python
import numpy as np
rng = np.random.default_rng(0); print("Rogan-Gladen by hand:", round((.8 + .7 - 1) / (.95 + .7 - 1), 3))
theta, N, n, tpr, tnr = .7, 5000, 200, .95, .8
def trial():
    y = rng.random(N) < theta; f = np.where(y, rng.random(N) < tpr, rng.random(N) < 1 - tnr).astype(float); L = np.arange(n)   # first n items are human-labelled
    se = lambda x: x.std(ddof=1) / len(x) ** .5
    human, d = y[L].astype(float), y[L] - f[L]
    return [(f.mean(), se(f)), (human.mean(), se(human)), (f[n:].mean() + d.mean(), (se(f[n:]) ** 2 + se(d) ** 2) ** .5)]
R = np.array([trial() for _ in range(2000)])
for k, name in enumerate(["judge only", "200 human labels only", "PPI: both"]):
    m, s = R[:, k].T; print(f"{name:22s} mean {m.mean():.3f} (truth {theta}), 95% interval ±{1.96 * s.mean():.3f}, covers the truth {np.mean(abs(m - theta) < 1.96 * s):.0%}")
```

Chỉ dùng giám khảo cho khoảng tin cậy **hẹp mà sai**. PPI vừa đúng vừa hẹp hơn chỉ dùng nhãn người.

::more Có những thứ giám khảo LLM chưa chấm nổi::

[Ai2](https://allenai.org/blog/novelty-bench) (10/2026) hỏi sáu LLM "ý tưởng nghiên cứu nào mới hơn?", với đáp án lấy từ nhận xét phản biện của ICLR. Đổi **vài chữ** trong prompt có lúc làm độ đúng lệch hơn 50 điểm. Cho tra tài liệu hay nghĩ lâu hơn không cải thiện ổn định; hệ thống chuyên dụng đắt gấp hàng chục lần lại thua một prompt đơn giản gọi ba lần rồi lấy đa số. Phép thử rẻ, **không cần nhãn**: viết lại prompt theo hai cách hợp lý; nếu hai bản hay trả lời ngược nhau thì chưa nên tin bản nào.

::end::

::more Giám khảo có nhận ra thí nghiệm hỏng không?::

**Tampered ML** ([Ebadian 2026](https://arxiv.org/abs/2610.32114)) lấy đề cương thí nghiệm từ bài báo thật, sửa rất ít để cài một lỗi phương pháp, rồi hỏi bản nào chặt chẽ hơn. Model tốt nhất được thử đạt 77,9%: hơn đoán bừa nhưng còn xa mức tin được. Kết quả còn đổi theo thứ tự đưa hai bản, và model hay bị lừa bởi bản lỗi nghe cụ thể và quen thuộc hơn. Kỹ thuật đáng mượn: muốn kiểm giám khảo, hãy **tự cài lỗi** vào mẫu tốt và đếm số lỗi nó bắt được.

::end::

## Xếp hạng từ các trận đấu: Elo và Bradley–Terry

$$P(i\succ j)=\frac{1}{1+10^{(R_j-R_i)/400}}$$

::math::
**Nghĩa.** $R_i,R_j$ là điểm của hai bên. Công thức cho xác suất $i$ thắng $j$, chỉ dựa trên hiệu điểm.

**Vì sao.** Hiệu bằng 0 thì $10^0=1$, ra $1/2$. Số 400 và cơ số 10 chỉ là quy ước của cờ vua: hơn 400 điểm nghĩa là tỉ lệ thắng 10 ăn 1. Đây vẫn là hàm $\sigma$ quen thuộc, đổi thang.

**Ví dụ.** Hơn 200 điểm: $1/(1+10^{-0{,}5})=0{,}76$. Hơn 400 điểm: $1/(1+0{,}1)=0{,}91$.
::endmath::

Chênh 100 điểm là thắng 64%. Bradley–Terry khớp cả tập một lần nên không phụ thuộc thứ tự trận như Elo.

```python
true = np.array([0., 100, 200, 400]); K = len(true); W = np.zeros((K, K)); P = lambda R: 1 / (1 + 10 ** ((R[None] - R[:, None]) / 400))
for i in range(K):
    for j in range(i): w = rng.binomial(300, P(true)[i, j]); W[i, j], W[j, i] = w, 300 - w
R = np.zeros(K)
for _ in range(3000): R += 2 * (W - (W + W.T) * P(R)).sum(1) / 3; R -= R[0]            # gradient ascent on the likelihood
print("Bradley-Terry:", R.round().astype(int), " true:", true.astype(int), " win rate at +100:", round(P(np.array([100., 0]))[0, 1], 3))
```

Lệch vài chục điểm so với `true` là nhiễu mẫu: 300 trận mỗi cặp vẫn để lại sai số cỡ ±40 Elo.

::more Bảng xếp hạng đúng tới đâu?::

Xếp hạng thật ra là một lời dự đoán, nên chấm nó bằng cách đoán các trận **chưa dùng để xếp**. [Chip Huyen](https://huyenchip.com/2024/02/28/predictive-human-preference.html) thử trên 33.000 trận của Chatbot Arena (7/2023): model hạng cao hơn được thích hơn trong **74,1%** số trận không hòa. Một bộ dự đoán có đọc prompt đạt 76,2%. Vậy cứ bốn trận thì một trận "model kém hơn" thắng; đó là chỗ cho **định tuyến** từng câu hỏi tới model hợp nhất ([[bandit]]).

::end::

## Thống kê tối thiểu phải biết

- **Sai số chuẩn** của tỷ lệ: $\sqrt{p(1-p)/n}$. Với $p=0.7,n=100$: 4,6 điểm %, nên khoảng tin cậy 95% rộng gấp đôi, ±9 điểm %. Chênh 3 điểm chẳng nói lên gì.
- **So theo cặp** trên cùng câu hỏi: McNemar, bootstrap, permutation. Mạnh hơn nhiều so với hai mẫu rời.
- **Cỡ mẫu** để thấy chênh $\delta$ (sức mạnh 80%): $n\approx\frac{16\,p(1-p)}{\delta^2}$ mỗi nhóm. $\delta=0.05,p=0.7$: khoảng 1.350.
- **Câu hỏi theo cụm** (nhiều câu chung một đoạn văn): dùng sai số theo cụm.
- **Mẫu nhỏ (dưới 100)**: khoảng bootstrap thường quá hẹp; dùng Wilson cho tỉ lệ, t hoặc permutation cho trung bình (khuyến nghị của [evalstats](https://arxiv.org/abs/2609.35815), 2026). Bài đó cũng cho thấy kiểm định trực tiếp trên điểm giám khảo làm tăng dương tính giả, kể cả khi đồng thuận với người rất cao.
- **Thử 20 prompt, lấy cái tốt nhất**: kết quả đã bị thổi phồng. Giữ một tập kiểm thử chưa đụng tới.
- **Nhiều phép thử cùng lúc**: thử 20 độ đo ở mức 5% thì khả năng có ít nhất một "phát hiện" giả là $1-0{,}95^{20}=64\%$. **Bonferroni**: chia ngưỡng cho số phép thử ($0{,}05/20$). **Holm**: cùng bảo đảm, luôn mạnh hơn hoặc bằng. **Benjamini–Hochberg**: kiểm soát *tỉ lệ* phát hiện giả, hợp khi quét nhiều thứ.
- **Chạy lại**: nhiệt độ 0 vẫn có thể dao động; báo cáo trung bình nhiều lần.

**Lỗi hay gặp: 200 câu hỏi nhưng chỉ có 20 đoạn văn.** Mười câu chung một đoạn thường cùng đúng hoặc cùng sai, nên bạn không có 200 mẫu độc lập. Sai số theo cụm cộng độ lệch **trong từng cụm trước rồi mới bình phương**:

$$\text{SE}_{\text{cụm}}=\frac1n\sqrt{\sum_{c}\Big(\sum_{i\in c}(x_i-\bar x)\Big)^2}$$

::math::
**Nghĩa.** SE là sai số của điểm trung bình. $x_i-\bar x$ là độ lệch của câu $i$ so với trung bình; $c$ chạy qua các cụm (các câu chung một đoạn văn).

**Vì sao.** Câu trong một cụm thường lệch **cùng chiều**, nên không triệt tiêu nhau. Cộng trong cụm trước rồi mới bình phương sẽ giữ lại điều đó: $(0{,}5+0{,}5)^2=1$, lớn hơn $0{,}5^2+0{,}5^2=0{,}5$.

**Ví dụ.** 4 câu, 2 cụm: cụm 1 đúng cả hai, cụm 2 sai cả hai. Lệch $\pm0{,}5$. Tính như 4 câu độc lập: $\frac14\sqrt{4\cdot0{,}25}=0{,}25$. Tính theo cụm: $\frac14\sqrt{1+1}=0{,}35$. Thật ra ta chắc chắn ít hơn mình tưởng.
::endmath::

```python
import numpy as np
rng = np.random.default_rng(0)
def one_eval(clusters=20, per=10, spread=1.5):
    p = 1 / (1 + np.exp(-(.8 + spread * rng.normal(size=clusters)))); return (rng.random((clusters, per)) < p[:, None]).astype(float)   # each passage has its own difficulty
truth = np.mean([one_eval(2000).mean() for _ in range(20)]); hit = {"naive": 0, "clustered": 0}; width = {"naive": 0., "clustered": 0.}; T = 2000
for _ in range(T):
    x = one_eval(); m, n = x.mean(), x.size; se = {"naive": (m * (1 - m) / n) ** .5, "clustered": (((x - m).sum(1) ** 2).sum()) ** .5 / n}
    for k in se: hit[k] += abs(m - truth) < 1.96 * se[k]; width[k] += 2 * 1.96 * se[k] / T
for k in hit: print(f"{k:9s} '95%' interval: average width {width[k]:.2f}, really contains the truth {hit[k] / T:.0%} of the time")
```

Khoảng "95%" kiểu ngây thơ chỉ đúng khoảng hai phần ba số lần. Bản theo cụm tốt hơn nhiều, dù với 20 cụm vẫn hơi hẹp; ít cụm thì nên dùng phân phối t.

Cùng logic cho agent: chạy 5 lần trên một nhiệm vụ là **một cụm**, không phải 5 nhiệm vụ. Chạy lại giảm nhiễu *trong* nhiệm vụ, không thay được việc thêm nhiệm vụ mới.

::more Ablation: bỏ từng phần để biết phần nào có công::

Bài báo nào cũng có bảng **ablation**: hệ thống đầy đủ, rồi lần lượt bỏ từng phần xem điểm tụt bao nhiêu. Dễ đọc sai, vì các phần **chồng lên nhau**. Trong ví dụ giả định dưới đây, A và B sửa cùng một loại lỗi, còn C chỉ có ích khi đã có A.

```python
from itertools import permutations
import numpy as np
def score(parts):                                    # a made-up system: A and B fix the SAME errors, C only helps when A is there
    s = 70.0
    if "A" in parts or "B" in parts: s += 6
    if {"A", "B"} <= set(parts): s += 1
    if {"A", "C"} <= set(parts): s += 3
    return s
print("full system", score("ABC"))
for order in ("ABC", "BAC"):
    print("add one by one", order, {p: score(order[:i+1]) - score(order[:i]) for i, p in enumerate(order)})
print("remove one    ", {p: score("ABC") - score("ABC".replace(p, "")) for p in "ABC"})
orders = list(permutations("ABC"))
print("average over all orders", {p: round(float(np.mean([score(o[:o.index(p)+1]) - score(o[:o.index(p)]) for o in orders])), 2) for p in "ABC"})
```

Cùng một hệ thống mà A đáng 6 điểm hay 1 điểm là tùy **thứ tự thêm vào**. Bỏ B chỉ mất 1 điểm, nhưng B không vô dụng: A đang làm thay nó. Trung bình trên mọi thứ tự chính là giá trị Shapley ([[quy-nguon]]).

Khi đọc hoặc làm bảng ablation:

1. Hỏi rõ đây là *thêm dần* hay *bỏ từng phần*. Nên có cả hai.
2. Mỗi dòng phải được **tinh chỉnh lại** như nhau; bản cắt bỏ mà giữ siêu tham số của bản đầy đủ thì bị thiệt.
3. Cần sai số: chênh 0,3 điểm từ một lần chạy là nhiễu.
4. So với một bản **cùng số tham số hoặc cùng chi phí**, kẻo phần thắng chỉ do model lớn hơn.

::end::

```quiz
Q: Cách rẻ nhất để giảm thiên lệch vị trí?
A: Chấm cả hai thứ tự AB và BA; chỉ tính thắng khi hai lần nhất quán, còn lại là hòa.
Q: Vì sao đo riêng TPR và TNR của giám khảo?
A: Vì lỗi hai chiều gây lệch ngược nhau, và cần chúng để sửa tỷ lệ đạt; % đồng ý chung che mất điều đó.
Q: PPI kết hợp hai nguồn nhãn thế nào?
A: Trung bình điểm máy trên toàn bộ, cộng trung bình chênh lệch người − máy trên mẫu nhỏ có nhãn người.
Q: Với 100 câu hỏi và độ chính xác 70%, khoảng tin cậy 95% rộng bao nhiêu?
A: Khoảng ±9 điểm phần trăm.
```
