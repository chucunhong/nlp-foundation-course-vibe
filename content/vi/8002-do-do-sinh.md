---
id: do-do-sinh
title: Độ đo văn bản sinh ra: BLEU, ROUGE, BERTScore, pass@k
part: 8
level: 2
minutes: 45
prereq: do-do-phan-loai
---
Một câu có vô số cách viết đúng. Vì thế mọi độ đo tự động ở đây đều là **xấp xỉ** của ý kiến con người.

## Bốn thế hệ

| Thế hệ | So sánh | Độ đo |
|---|---|---|
| Trùng chữ | n-gram, ký tự, số lần sửa | **BLEU**, NIST, METEOR, **ROUGE**, CIDEr, TER, **chrF** |
| Dùng model có sẵn | embedding của token; BARTScore dùng xác suất sinh ra câu | BERTScore, MoverScore, BARTScore |
| Học từ điểm của người | mô hình hồi quy | BLEURT, **COMET**, xCOMET, MetricX |
| Dùng LLM | đọc và chấm | GEMBA, G-Eval: xem [[llm-judge]] |

## BLEU

Precision n-gram **có chặn trần** (một từ không được tính nhiều hơn số lần có trong bản mẫu), trung bình nhân $n=1..4$, nhân phạt câu ngắn:

$$\text{BLEU}=\min\!\big(1,e^{1-r/c}\big)\cdot\exp\Big(\tfrac14\sum_{n=1}^4\log p_n\Big)$$

::math::
**Nghĩa.** $p_n$: trong các cụm $n$ từ máy viết, bao nhiêu phần có trong bản mẫu. $\exp$ của trung bình $\log$ là **trung bình nhân** của bốn số đó. Phần $\min$ phạt câu ngắn: $c$ là độ dài câu máy, $r$ là độ dài bản mẫu.

**Vì sao.** Trung bình nhân bắt phải tốt ở mọi cỡ cụm: đúng từ mà sai trật tự thì $p_4$ thấp, kéo cả điểm xuống. Phải phạt câu ngắn vì viết vài từ chắc ăn là $p_n$ rất cao mà bỏ mất nội dung.

**Ví dụ.** $p=(0{,}8;0{,}6;0{,}4;0{,}3)$: tích 0,0576, căn bậc bốn 0,49. Máy viết 18 từ, mẫu 20 từ: phạt $e^{1-20/18}=0{,}895$. BLEU $=0{,}49\cdot0{,}895=0{,}44$.
::endmath::

**Tính tay:** máy "the the the the", mẫu "the cat is here": precision thường $4/4$; chặn trần $1/4$.

BLEU là độ đo **cả tập**; tính từng câu cần làm mượt. Luôn dùng **sacreBLEU** và ghi rõ cách tách từ, nếu không các con số không so được. Yếu: không biết đồng nghĩa, mọi từ nặng như nhau, tương quan kém ở hệ chất lượng cao.

## ROUGE và chrF

- **ROUGE-N**: recall n-gram (tóm tắt có phủ bản mẫu không). **ROUGE-L**: dãy con chung dài nhất.
- **chrF**: F-score trên n-gram **ký tự**; tốt cho ngôn ngữ biến hình và không cần tách từ.

::play bleu::

```python
import numpy as np, math
from collections import Counter
grams = lambda x, n: Counter(tuple(x[i:i+n]) for i in range(len(x) - n + 1))
def bleu(hyps, refs, N=4):
    m, t = np.zeros(N), np.zeros(N); c = sum(map(len, hyps)); r = sum(map(len, refs))
    for h, g in zip(hyps, refs):
        for n in range(1, N + 1): a, b = grams(h, n), grams(g, n); m[n-1] += sum((a & b).values()); t[n-1] += sum(a.values())     # & = clipping
    if m.min() == 0: return 0.
    return min(1, math.exp(1 - r / c)) * math.exp(np.log(m / t).mean())
def lcs(a, b):
    D = np.zeros((len(a) + 1, len(b) + 1), int)
    for i, x in enumerate(a):
        for j, y in enumerate(b): D[i+1, j+1] = D[i, j] + 1 if x == y else max(D[i, j+1], D[i+1, j])
    return D[-1, -1]
f = lambda p, r: 2 * p * r / (p + r) if p + r else 0.
rougeL = lambda h, r: f(lcs(h, r) / len(h), lcs(h, r) / len(r))
def chrf(h, r, N=6, beta=2):
    h, r = h.replace(" ", ""), r.replace(" ", ""); P, R = [], []
    for n in range(1, N + 1): a, b = grams(h, n), grams(r, n); o = sum((a & b).values()); P.append(o / max(sum(a.values()), 1)); R.append(o / max(sum(b.values()), 1))
    p, q = np.mean(P), np.mean(R); return (1 + beta**2) * p * q / max(beta**2 * p + q, 1e-12)
ref = "the committee approved the new budget on monday"
for name, h in {"identical": ref, "paraphrase": "on monday the panel passed the new spending plan", "one wrong word": "the committee rejected the new budget on monday", "word salad": "budget monday the on new approved committee the"}.items():
    print(f"{name:15s} BLEU {bleu([h.split()], [ref.split()]):.2f}  ROUGE-L {rougeL(h.split(), ref.split()):.2f}  chrF {chrf(h, ref):.2f}")
print("clipped precision:", sum((grams("the the the the".split(), 1) & grams("the cat is here".split(), 1)).values()) / 4)
```

Câu **sai nghĩa hoàn toàn** ("rejected") điểm cao hơn câu diễn đạt lại đúng. Nhớ bảng này mỗi khi thấy một điểm BLEU.

## BERTScore

Ghép mỗi token với token giống nhất bên kia theo cosine của embedding ngữ cảnh: chiều máy→mẫu cho precision, chiều ngược lại cho recall, rồi F1. Cùng ý với MaxSim ([[dense-retrieval]]). Vẫn yếu với phủ định và số.

## Hỏi đáp và toán

**Exact match** và **token F1** (SQuAD) sau chuẩn hóa. Với toán, so **giá trị**, không so chuỗi: `1/2`, `0.5`, `\frac12` đều đúng. Bộ trích đáp án sai có thể làm lệch điểm vài phần trăm.

## Code: pass@k

Chạy test. Sinh $n$ mẫu, $c$ mẫu qua; ước lượng **không chệch** xác suất ít nhất một trong $k$ mẫu đúng:

$$\text{pass@}k=1-\binom{n-c}{k}\Big/\binom nk$$

::math::
**Nghĩa.** $\binom nk$ là số cách chọn $k$ mẫu trong $n$ mẫu. $\binom{n-c}{k}$ là số cách chọn mà **toàn mẫu sai**. Phân số là xác suất chọn phải toàn sai; lấy 1 trừ đi là "có ít nhất một mẫu đúng".

**Vì sao.** Đếm "không có mẫu nào đúng" dễ hơn nhiều so với đếm mọi cách có 1, 2, 3… mẫu đúng. Chọn không lặp lại từ các mẫu đã có nên trung bình ra đúng giá trị thật.

**Ví dụ.** Sinh 10 bài, chỉ 1 bài đúng, hỏi pass@5: $1-\binom95/\binom{10}5=1-126/252=0{,}5$. Dễ hiểu: bài đúng duy nhất có một nửa cơ hội lọt vào 5 bài được chọn.
::endmath::

**Tính tay:** $n=5,c=2,k=2$: $1-\binom32/\binom52=1-3/10=0.7$. Cách ngây thơ $1-(1-0.4)^2=0.64$ bị lệch thấp.

```python
def pass_at_k(n, c, k): return 1 - math.comb(n - c, k) / math.comb(n, k)
rng = np.random.default_rng(0); p, n, k = .3, 10, 5; C = rng.binomial(n, p, 200000); val, cnt = np.unique(C, return_counts=True)
print("by hand", pass_at_k(5, 2, 2)); print(f"truth {1 - (1 - p) ** k:.4f}  unbiased {sum(pass_at_k(n, int(c), k) * m for c, m in zip(val, cnt)) / len(C):.4f}  naive {np.mean(1 - (1 - C / n) ** k):.4f}")
```

pass@k đo **khả năng**; $\text{pass}^k$ (đúng cả $k$ lần) đo **độ tin cậy**.

## Tính sự thật và tính đa dạng

- **FActScore**: tách thành mệnh đề nhỏ, tính tỷ lệ mệnh đề được nguồn chống đỡ. SAFE: kiểm bằng tìm kiếm.
- **QA/NLI**: QAGS, SummaC, AlignScore: tóm tắt có suy ra được từ nguồn không?
- **Đa dạng**: distinct-n, self-BLEU, **MAUVE** (so hai phân phối văn bản).
- **Perplexity**: chỉ so được khi cùng tokenizer và cùng dữ liệu ([[ngram]]); đổi sang bits-per-byte nếu khác tokenizer.

## Người chấm

Vẫn là chuẩn. Dịch máy dùng **MQM** (đánh dấu từng lỗi, có mức nặng) và ESA. So từng cặp ổn định hơn cho điểm 1–5. Báo cáo đồng thuận và số người chấm.

```quiz
Q: "Chặn trần" trong BLEU để làm gì?
A: Để một từ lặp lại không được tính nhiều hơn số lần nó có trong bản mẫu.
Q: Vì sao cần sacreBLEU?
A: BLEU đổi theo cách tách từ và chuẩn hóa; sacreBLEU cố định chúng để các bài báo so được với nhau.
Q: pass@k khác $\text{pass}^k$ thế nào?
A: pass@k là ít nhất một trong k lần đúng; pass^k là cả k lần đều đúng.
Q: Vì sao không so perplexity của hai model khác tokenizer?
A: Perplexity tính trên mỗi token, mà token của hai model dài ngắn khác nhau. Dùng bits-per-byte.
```
