---
id: thong-ke-tu
title: Thống kê trên từ: cụm cố định, từ đặc trưng, sửa chính tả, gom cụm
part: 1
level: 2
minutes: 40
prereq: xac-suat ngram
---
Trước khi gọi LLM, nhiều câu hỏi về một kho chữ chỉ cần **đếm cho đúng**: cụm nào đi liền với nhau, nhóm này nói khác nhóm kia ở từ nào, từ này gõ sai từ gì, kho này có mấy loại bài.

## Cụm cố định: đi cùng nhau hay tình cờ?

"Trà đá" là một cụm; "ăn và" chỉ là hai từ hay gặp. Ba cách đo với số lần $c_1,c_2,c_{12}$ trong $N$ cặp:

| Độ đo | Công thức | Tật |
|---|---|---|
| **PMI** | $\log_2\frac{c_{12}N}{c_1c_2}$ | thổi phồng cặp hiếm |
| **t** | $\frac{c_{12}-E}{\sqrt{c_{12}}}$ với $E=\frac{c_1c_2}N$ | ưu tiên cặp nhiều |
| **LLR** (Dunning 1993) | $2\sum O\ln\frac OE$ trên bảng 2×2 | ổn hơn $\chi^2$ khi số đếm nhỏ, nhưng vẫn cần ngưỡng đếm |

::math::
**Nghĩa.** Với LLR: $O$ là số lần đếm được ở mỗi ô của bảng, $E$ là số lần **đáng lẽ** có nếu hai thứ không liên quan. Cộng qua cả bốn ô. Bằng 0 khi mọi ô đúng như dự kiến.

**Vì sao.** $\ln\frac OE$ là mức bất ngờ của ô, nhân với $O$ là tính cho mọi lần xuất hiện. Hệ số 2 để so được với bảng $\chi^2$ có sẵn: trên 3,84 là hiếm khi tình cờ (5%).

**Ví dụ.** Một từ gặp 20 lần trong 1.000 từ ở nhóm A, 5 lần trong 1.000 từ ở nhóm B. Đáng lẽ mỗi bên 12,5. LLR $=2(20\ln1{,}6+5\ln0{,}4+980\ln\frac{980}{987{,}5}+995\ln\frac{995}{987{,}5})=9{,}75$, vượt 3,84: khác nhau thật.
::endmath::

**Tính tay** (ví dụ kinh điển của Manning & Schütze): *new* 15.828 lần, *companies* 4.675 lần, đi liền 8 lần trong 14.307.668 từ. Kỳ vọng ngẫu nhiên $E=\frac{15828\cdot4675}{14307668}=5{,}17$; $t=\frac{8-5{,}17}{\sqrt8}=1{,}0$, dưới 2,576 nên **chưa đủ** bằng chứng là một cụm.

```python
import math, re
from collections import Counter
def scores(c1, c2, c12, N):
    E = c1 * c2 / N; O = [c12, c1 - c12, c2 - c12, N - c1 - c2 + c12]; X = [E, c1 - E, c2 - E, N - c1 - c2 + E]
    return math.log2(c12 / E), (c12 - E) / math.sqrt(c12), 2 * sum(o * math.log(o / e) for o, e in zip(O, X) if o > 0)
N = 14_307_668
print("pair                         PMI       t       LLR")
for name, c in {"new companies": (15828, 4675, 8), "strong tea (invented)": (3000, 500, 30), "two rare words, seen once": (1, 1, 1), "of the (invented)": (400000, 800000, 60000)}.items():
    p, t, l = scores(*c, N); print(f"{name:26s} {p:6.2f} {t:7.2f} {l:9.1f}")
```

Hàng thứ ba là bài học: hai từ hiếm gặp nhau **một** lần đã cho PMI cao nhất bảng, và LLR 35 cũng vượt xa ngưỡng 7,88; chỉ t còn dè dặt. Một lần có thể là lỗi gõ hay một bài chép lại, nên luôn đặt **ngưỡng số đếm** trước khi tính. word2vec cũng cắt bỏ từ quá hiếm như vậy ([[word-embedding]]).

::play colloc::

## Hai nhóm nói khác nhau ở từ nào?

So tỉ lệ thô thì từ hiếm luôn thắng. **Log-odds với tiên nghiệm Dirichlet** (Monroe 2008) kéo từ hiếm về mức chung, rồi chia cho độ lệch chuẩn để được điểm $z$:

$$\delta_w=\ln\frac{a_w+\alpha_w}{n_a+\alpha_0-a_w-\alpha_w}-\ln\frac{b_w+\alpha_w}{n_b+\alpha_0-b_w-\alpha_w},\qquad z_w=\frac{\delta_w}{\sqrt{\frac1{a_w+\alpha_w}+\frac1{b_w+\alpha_w}}}$$

::math::
**Nghĩa.** $a_w,b_w$ là số lần từ $w$ xuất hiện ở hai nhóm, $n_a,n_b$ là tổng số từ. $\delta$ so tỉ lệ cược của từ đó giữa hai nhóm. $z$ là $\delta$ chia cho độ không chắc chắn của nó.

**Vì sao.** $\alpha$ là số đếm ảo lấy từ ngôn ngữ chung, để từ hiếm không cho kết quả cực đoan. Mẫu số lớn khi số đếm nhỏ, vì vậy từ gặp vài lần không thể được điểm cao.

**Ví dụ.** Bỏ qua $\alpha$, mỗi nhóm 1.000 từ. Gặp 30 và 10 lần: $\delta=1{,}12$, $z=3{,}1$, đáng tin. Gặp 3 và 1 lần: $\delta=1{,}10$ gần như cũ, nhưng $z=0{,}95$, chưa nói lên gì.
::endmath::

```python
good = Counter(dict(the=900, great=60, loved=35, food=80, waiter=20, sublime=1, slow=5, rude=2))
bad = Counter(dict(the=880, great=15, loved=4, food=85, waiter=45, slow=40, rude=30, awful=25))
def fightin(a, b, prior=1.):
    pool = a + b; na, nb = sum(a.values()), sum(b.values()); al = {w: prior * pool[w] for w in pool}; a0 = sum(al.values()); out = {}
    for w in pool:
        x, y = a[w] + al[w], b[w] + al[w]; out[w] = (math.log(x / (na + a0 - x)) - math.log(y / (nb + a0 - y))) / math.sqrt(1 / x + 1 / y)
    return out
z = fightin(good, bad)
for w in sorted(z, key=z.get, reverse=True): print(f"{w:8s} good {good[w]:3d}  bad {bad[w]:3d}   z = {z[w]:5.1f}")
```

"sublime" chỉ có trong nhóm khen nhưng gần như không có điểm: một lần xuất hiện chưa nói lên gì. Cũng dùng **$\chi^2$** và **thông tin tương hỗ** để **chọn đặc trưng** cho bộ phân loại ([[phan-loai]]).

**Từ điển cảm xúc.** Chấm sẵn từng từ: khen/chê (MPQA, VADER), 8 cảm xúc cơ bản (NRC EmoLex), hoặc ba trục liên tục **valence–arousal–dominance** (vui–buồn, kích động–tĩnh, làm chủ–bị động). LIWC đếm nhóm từ tâm lý. Rẻ, giải thích được, mù với phủ định và mỉa mai. **Connotation**: "tiết kiệm" và "keo kiệt" cùng nghĩa đen, khác sắc thái.

## Sửa chính tả: kênh nhiễu

Người ta định viết $w$ nhưng kênh làm méo thành $x$. Chọn $\hat w=\arg\max_wP(x\mid w)\,P(w)$: xác suất gõ nhầm nhân với độ phổ biến. $P(x\mid w)$ lấy từ **bảng nhầm lẫn** (chữ nào hay bị gõ thành chữ nào), $P(w)$ từ mô hình ngôn ngữ.

::math::
**Nghĩa.** $x$ là chữ đã gõ, $w$ là chữ có thể đã định gõ. $P(w)$: từ đó hay dùng tới đâu. $P(x\mid w)$: định gõ $w$ thì dễ gõ nhầm thành $x$ tới đâu. Chọn $w$ có tích lớn nhất.

**Vì sao.** Ta muốn $P(w\mid x)$. Theo Bayes, nó bằng $P(x\mid w)P(w)/P(x)$, và $P(x)$ như nhau với mọi ứng viên nên bỏ được. Hai phần còn lại đếm được riêng từ hai nguồn dữ liệu khác nhau.

**Ví dụ.** Gõ *thw*. Ứng viên *the*: nhầm 0,001, phổ biến 0,05, tích $5\cdot10^{-5}$. Ứng viên *thaw*: nhầm 0,002, phổ biến 0,00001, tích $2\cdot10^{-8}$. Chọn *the*, dù kiểu nhầm của *thaw* dễ xảy ra hơn.
::endmath::

```python
P = Counter(dict(actress=9, across=120, acres=18, access=57, caress=1, cress=1, the=5000, then=600, they=900))
total = sum(P.values()); abc = "abcdefghijklmnopqrstuvwxyz"
def edits(w):
    S = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    yield from ((a + b[1:], "typed an extra letter", .3) for a, b in S if b)
    yield from ((a + b[1] + b[0] + b[2:], "swapped two letters", .2) for a, b in S if len(b) > 1)
    yield from ((a + c + b[1:], "wrong letter", .3 / 26) for a, b in S if b for c in abc)
    yield from ((a + c + b, "missed a letter", .3 / 26) for a, b in S for c in abc)
def correct(x):
    best = Counter()
    for w, why, channel in edits(x):
        if w in P: best[w] = max(best[w], channel * P[w] / total)
    return [(w, f"{s:.1e}") for w, s in best.most_common(3)]
for x in ("acress", "teh", "thay"): print(x, "->", correct(x))
```

"acress" có tới sáu ứng viên hợp lý; chỉ **ngữ cảnh** ("a stellar and versatile acress") mới chọn được *actress*. Đó là lý do cần $P(w\mid\text{ngữ cảnh})$. Cùng công thức kênh nhiễu này sinh ra dịch máy thống kê ([[dich-may]]) và nhận dạng tiếng nói.

## Gom cụm: chia kho thành nhóm

- **K-means**: gán về tâm gần nhất, tính lại tâm, lặp. Phải cho trước $k$. **HDBSCAN** tìm vùng dày, không cần $k$, cho phép "không thuộc nhóm nào".
- **Phân cấp**: gộp dần hai cụm gần nhất thành cây. *Single link* dễ tạo chuỗi dài, *complete link* cho cụm gọn, **Ward** gộp sao cho phương sai tăng ít nhất.
- **Brown clustering** (1992): gộp **từ** theo ngữ cảnh hai bên thành cây nhị phân; mã `0110…` của từ từng là đặc trưng chuẩn cho NER trước word2vec.

**Đo cụm:** có nhãn thật thì dùng **purity**, **NMI**, **ARI**; không có thì *silhouette*. Purity có bẫy: mỗi mẫu một cụm là đạt 100%.

```python
def purity(c, y): return sum(Counter(b for a, b in zip(c, y) if a == k).most_common(1)[0][1] for k in set(c)) / len(y)
def nmi(c, y):
    n = len(y); H = lambda v: -sum(k / n * math.log(k / n) for k in Counter(v).values()); A, B, J = Counter(c), Counter(y), Counter(zip(c, y))
    return 2 * sum(k / n * math.log(k * n / A[a] / B[b]) for (a, b), k in J.items()) / (H(c) + H(y))
y = [0] * 6 + [1] * 6 + [2] * 6
for name, c in {"perfect": y, "two groups merged": [0] * 6 + [1] * 12, "a few mistakes": [0, 0, 0, 0, 0, 1] + [1] * 5 + [2] + [2] * 6, "every item alone": list(range(18))}.items():
    print(f"{name:18s} purity {purity(c, y):.2f}   NMI {nmi(c, y):.2f}")
```

## Văn phong: ai viết, viết khó tới đâu, tiếng gì

- **Nhận tác giả**: từ chức năng ("mà", "thì", "là") và n-gram ký tự lộ thói quen hơn từ nội dung. Mốc lịch sử: Mosteller & Wallace (1964) xác định tác giả các bài *Federalist*. **Burrows' Delta**: trung bình chênh lệch điểm $z$ của các từ phổ biến nhất.
- **Độ khó đọc**: Flesch $=206{,}8-1{,}015\frac{\text{từ}}{\text{câu}}-84{,}6\frac{\text{âm tiết}}{\text{từ}}$. Hệ số khớp cho tiếng Anh; đừng dùng thẳng cho tiếng Việt, nơi hầu như mỗi tiếng là một âm tiết.
- **Nhận ngôn ngữ**: hồ sơ n-gram ký tự (Cavnar & Trenkle 1994) → fastText. Khó với câu ngắn, ngôn ngữ gần nhau và câu trộn.

```quiz
Q: Vì sao PMI không hợp để xếp hạng cụm từ khi có từ hiếm?
A: Hai từ hiếm gặp nhau đúng một lần cũng có PMI rất lớn. Cần đặt ngưỡng số đếm trước, rồi mới xếp hạng.
Q: Tiên nghiệm Dirichlet trong log-odds làm gì?
A: Kéo từ có ít lần đếm về mức chung, nên từ hiếm không được điểm cao chỉ vì tình cờ.
Q: Hai thừa số của kênh nhiễu trong sửa chính tả là gì?
A: P(x|w): khả năng gõ nhầm w thành x; và P(w): độ phổ biến của w, tốt nhất là theo ngữ cảnh.
Q: Purity bằng 1 có chứng tỏ gom cụm tốt không?
A: Không; mỗi mẫu một cụm cũng cho purity 1. NMI phạt việc chia quá nhỏ.
```
