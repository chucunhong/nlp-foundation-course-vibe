---
id: do-do-phan-loai
title: Độ đo phân loại, gán nhãn và hiệu chỉnh xác suất
part: 8
level: 1
minutes: 40
prereq: phan-loai
---
Độ đo là câu hỏi bạn đặt cho mô hình. Hỏi sai thì con số đẹp cũng vô nghĩa. Bộ phát hiện gian lận luôn nói "không" đạt accuracy 99% khi 1% là gian lận.

## Ma trận nhầm lẫn

| | Đoán có | Đoán không |
|---|---|---|
| **Thật có** | TP | FN (bỏ sót) |
| **Thật không** | FP (báo nhầm) | TN |

$$P=\frac{TP}{TP+FP}\qquad R=\frac{TP}{TP+FN}\qquad F_\beta=(1+\beta^2)\frac{PR}{\beta^2P+R}$$

**Tính tay:** TP 30, FP 10, FN 20, TN 940. $P=0.75$, $R=0.6$, $F_1=\frac{2\cdot0.45}{1.35}=0.667$, accuracy 0,97. $F_2$ coi trọng recall (y tế), $F_{0.5}$ coi trọng precision (chặn thư rác).

::play threshold::

## Nhiều lớp: micro, macro, weighted

- **Micro**: cộng TP/FP/FN mọi lớp rồi tính. Với bài một nhãn, bằng đúng accuracy.
- **Macro**: tính F1 từng lớp rồi lấy trung bình; lớp hiếm nặng bằng lớp đông.
- **Weighted**: trung bình theo số mẫu.

Luôn nói rõ bạn báo cáo loại nào.

## Khi lệch lớp

- **MCC**: hệ số tương quan của ma trận 2×2, từ −1 đến 1, dùng cả bốn ô.
- **Balanced accuracy**: trung bình recall các lớp.
- **ROC-AUC**: xác suất một mẫu dương được điểm cao hơn một mẫu âm. Dễ trông đẹp khi lớp dương rất hiếm.
- **PR-AUC / Average Precision**: nhạy với báo nhầm; mức ngẫu nhiên bằng tỷ lệ dương.

```python
import numpy as np
def prf(tp, fp, fn): p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1); return p, r, 2 * p * r / max(p + r, 1e-12)
tp, fp, fn, tn = 30, 10, 20, 940
mcc = (tp * tn - fp * fn) / ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** .5
print("P R F1", np.round(prf(tp, fp, fn), 3), " accuracy", (tp + tn) / 1000, " MCC", round(mcc, 3))

M = np.array([[90, 5, 5], [6, 30, 4], [5, 4, 1]])                              # rows = truth, columns = prediction
f = [prf(M[k, k], M[:, k].sum() - M[k, k], M[k].sum() - M[k, k])[2] for k in range(3)]
print("per-class F1", np.round(f, 2), " macro", round(np.mean(f), 3), " micro = accuracy", round(np.trace(M) / M.sum(), 3))

rng = np.random.default_rng(0); y = (rng.random(20000) < .01).astype(int); s = rng.normal(size=20000) + 2 * y   # 1% positives
rank = np.empty(len(s)); rank[np.argsort(s)] = np.arange(1, len(s) + 1); pos = y.sum(); neg = len(y) - pos
auc = (rank[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)                  # Mann-Whitney form of AUC
o = y[np.argsort(-s)]; ap = (np.cumsum(o) / np.arange(1, len(o) + 1))[o == 1].mean()
print(f"rare positives: ROC-AUC {auc:.3f} looks great, average precision {ap:.3f} does not (random = {y.mean():.3f})")
```

## Hiệu chỉnh: nói 80% thì đúng 80%?

- **ECE**: chia theo độ tự tin thành các thùng, lấy trung bình có trọng số của $|\text{độ chính xác}-\text{độ tự tin}|$.
- **Brier**: $\frac1N\sum(p-y)^2$. **Log loss**: phạt rất nặng khi tự tin mà sai. Cả hai là *proper scoring rule*: nói thật là tối ưu.
- Sửa: **temperature scaling** (chia logit cho một $T$ học trên tập validation), Platt, isotonic.

```python
def ece(p, y, bins=10): b = np.minimum((p * bins).astype(int), bins - 1); return sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())
true_logit = rng.normal(0, 1.5, 20000); y = (rng.random(20000) < 1 / (1 + np.exp(-true_logit))).astype(int); z = 3 * true_logit    # an over-confident model
sig = lambda t: 1 / (1 + np.exp(-z / t)); nll = lambda p: -np.mean(np.where(y, np.log(p + 1e-12), np.log(1 - p + 1e-12)))
T = min(np.linspace(.5, 6, 111), key=lambda t: nll(sig(t)))
for t in (1, T): p = sig(t); print(f"T={t:.2f}: accuracy {((p > .5) == y).mean():.3f}, ECE {ece(p, y):.3f}, Brier {np.mean((p - y) ** 2):.3f}, log loss {nll(p):.3f}")
```

Accuracy không đổi, độ tin cậy sửa được hoàn toàn: temperature không đổi thứ tự.

**Selective prediction**: cho mô hình từ chối khi không chắc; vẽ đường rủi ro theo độ phủ. **Conformal prediction**: trả về một *tập* đáp án chứa đáp án đúng với xác suất ≥ 90%, bảo đảm khi dữ liệu trao đổi được.

::more Conformal prediction: xin một bảo đảm thay vì tin con số::

Ý tưởng: lấy một tập hiệu chỉnh có đáp án, đo xem đáp án đúng thường "lạ" tới mức nào với model. Với câu mới, giữ lại **mọi** đáp án không lạ hơn ngưỡng đó. Không cần model hiệu chỉnh tốt, chỉ cần câu mới giống câu hiệu chỉnh về phân phối.

```python
import numpy as np
rng = np.random.default_rng(0)
def ask(n, k=4, skill=2.0, over=3.0):                        # an overconfident model: it is graded on softmax(over * score)
    y = rng.integers(k, size=n); s = rng.normal(size=(n, k)); s[np.arange(n), y] += skill * rng.random(n)
    p = np.exp(over * s); return p / p.sum(1, keepdims=True), y
P, y = ask(1000); alpha = .1                                 # calibration set
score = 1 - P[np.arange(1000), y]                            # how strange the true answer looked
q = np.sort(score)[int(np.ceil(1001 * (1 - alpha))) - 1]
P, y = ask(20000); keep = 1 - P <= q                         # new questions: keep every answer that is not too strange
size, top = keep.sum(1), P.argmax(1)
print(f"model's own confidence {P.max(1).mean():.2f}, accuracy {(top == y).mean():.2f}")
print(f"true answer inside the set: {keep[np.arange(20000), y].mean():.3f} (target {1 - alpha})")
for m in range(1, 5): print(f"  sets of size {m}: {(size == m).mean():.2f} of questions, top answer right {(top == y)[size == m].mean():.2f}")
```

Model tự tin 0,81 mà chỉ đúng 0,55, vậy mà tập đáp án vẫn chứa đáp án đúng gần 90% như đã hẹn (lệch khoảng 1 điểm vì tập hiệu chỉnh hữu hạn). Tập càng to thì model càng không biết, nên có luật dùng ngay: **một đáp án thì làm, nhiều đáp án thì chuyển cho người**. Lưu ý bảo đảm này là trung bình trên mọi câu, không phải cho từng câu, và không áp dụng riêng cho nhóm "một đáp án".

Hai cách dùng mới ở EMNLP 2026:

- **Tranh luận nhiều agent** ([Wang 2026](https://arxiv.org/abs/2604.07667)): các agent đồng ý với nhau chưa chắc đã đúng. Gộp xác suất của chúng rồi áp conformal ở mức 95%, tác giả bắt được 81,9% số lần cả nhóm cùng sai. Họ cũng nói rõ: ngưỡng xác suất đơn giản bắt được gần bằng; cái được thêm là lời bảo đảm.
- **Cắt chuỗi suy luận** (CROP, [Cheung 2026](https://arxiv.org/abs/2605.30085)): giữ đoạn đầu dài nhất mà xác suất chứa lỗi vẫn dưới mức cho phép, phần sau đem sửa.

::end::

## Gán nhãn chuỗi, phân tích, giọng nói

- **NER**: F1 theo **cả cụm**: đúng ranh giới và đúng loại. Accuracy theo token luôn cao giả vì đa số là nhãn O.
- **Cú pháp**: UAS (đúng cha), LAS (đúng cha và nhãn).
- **Đồng tham chiếu**: MUC, B³, CEAF; CoNLL F1 là trung bình ba số.
- **Giọng nói**: WER $=\frac{S+D+I}{N}$, có thể vượt 100%; CER cho ký tự.

## Đồng thuận giữa người gán nhãn

$$\kappa=\frac{p_o-p_e}{1-p_e}$$

**Tính tay:** hai người đồng ý 90% nhưng cả hai cùng chọn "có" 90% số lần: $p_e=0.9^2+0.1^2=0.82$, $\kappa=\frac{0.08}{0.18}=0.44$. Nhiều người: Fleiss, **Krippendorff α** (chịu được thiếu nhãn). Đồng thuận của người là mốc tham chiếu cho mô hình.

```quiz
Q: Vì sao accuracy 99% có thể vô dụng?
A: Khi một lớp chiếm 99%, luôn đoán lớp đó đã được 99% mà không phát hiện được gì.
Q: Macro-F1 khác micro-F1 thế nào?
A: Macro cho mỗi lớp trọng số như nhau; micro gộp mọi quyết định nên lớp đông chi phối.
Q: Temperature scaling có đổi accuracy không?
A: Không. Chia mọi logit cho cùng một số dương giữ nguyên thứ hạng; chỉ độ tự tin thay đổi.
Q: Hai người đồng ý 90% mà kappa chỉ 0,44, vì sao?
A: Phần lớn sự đồng ý là do ngẫu nhiên, vì cả hai hầu như luôn chọn cùng một nhãn phổ biến.
```
