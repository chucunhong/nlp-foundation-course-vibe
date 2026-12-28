---
id: ngram
title: Mô hình ngôn ngữ n-gram và làm mượt
part: 1
level: 1
minutes: 35
prereq: xac-suat
---
Trước mạng nơ-ron, mô hình ngôn ngữ là **bảng đếm**. Nó cho thấy rõ hai vấn đề mà mọi kiến trúc sau này đều phải giải: dữ liệu thưa và ngữ cảnh ngắn.

## Quy tắc chuỗi và giả định Markov

$P(x_1..x_n)=\prod_t P(x_t\mid x_1..x_{t-1})$ luôn đúng, nhưng lịch sử dài thì hầu như chưa từng gặp. **Giả định Markov** chỉ giữ $n-1$ token gần nhất:

$$P(x_t\mid x_{t-1})=\frac{\text{count}(x_{t-1},x_t)}{\text{count}(x_{t-1})}$$

## Ví dụ tính tay

Kho: `<s> tôi ăn cơm </s>`, `<s> tôi ăn phở </s>`, `<s> bạn ăn cơm </s>`.

- $P(\text{tôi}\mid\text{<s>})=2/3$, $P(\text{ăn}\mid\text{tôi})=1$, $P(\text{cơm}\mid\text{ăn})=2/3$, $P(\text{</s>}\mid\text{cơm})=1$.
- $P(\text{tôi ăn cơm})=\frac23\cdot1\cdot\frac23\cdot1=\frac49$.
- "bạn ăn phở" chưa từng xuất hiện nhưng có xác suất $\frac13\cdot1\cdot\frac13\cdot1=\frac19$: mô hình đã biết khái quát.
- "tôi uống trà": bằng 0. Perplexity vô hạn. Cần làm mượt.

## Làm mượt: lấy của người giàu chia cho người nghèo

| Cách | Ý tưởng |
|---|---|
| Laplace (+1), +k | cộng thêm vào mọi số đếm; lấy đi quá nhiều khi từ vựng lớn |
| Good–Turing | dùng số loại gặp 1 lần để ước lượng xác suất của thứ chưa gặp |
| Nội suy (Jelinek–Mercer) | trộn trigram, bigram, unigram theo trọng số |
| Backoff (Katz), Stupid backoff | có n-gram dài thì dùng, không có thì lùi về ngắn hơn |
| **Kneser–Ney** | trừ một lượng cố định $D$, và lùi về xác suất **tiếp nối** |

**Ý hay của Kneser–Ney.** "Francisco" xuất hiện nhiều, nhưng gần như chỉ sau "San". Khi lùi về unigram, không nên hỏi "từ này phổ biến không?" mà hỏi "từ này theo sau được bao nhiêu từ khác nhau?":

$$P_{KN}(w\mid v)=\frac{\max(c(v,w)-D,0)}{c(v)}+\lambda(v)\,\frac{|\{v':c(v',w)>0\}|}{|\{(v',w'):c(v',w')>0\}|}$$

với $\lambda(v)=\frac{D}{c(v)}\,|\{w:c(v,w)>0\}|$ để tổng bằng 1.

```python
import math, random
from collections import Counter, defaultdict

class KneserNeyBigram:
    def __init__(self, sents, D=0.75):
        self.D, self.big, self.ctx = D, Counter(), Counter()
        for s in sents:
            w = ["<s>"] + s.split() + ["</s>"]
            self.big.update(zip(w, w[1:])); self.ctx.update(w[:-1])
        self.follow, self.hist = defaultdict(set), defaultdict(set)
        for v, w in self.big: self.follow[v].add(w); self.hist[w].add(v)
        self.vocab = list(self.hist)
    def p(self, w, v):
        cont = len(self.hist.get(w, ())) / len(self.big)          # how many distinct words precede w
        if not self.ctx[v]: return cont
        return max(self.big[v, w] - self.D, 0) / self.ctx[v] + self.D * len(self.follow[v]) / self.ctx[v] * cont
    def perplexity(self, s):
        w = ["<s>"] + s.split() + ["</s>"]
        return math.exp(-sum(math.log(self.p(b, a)) for a, b in zip(w, w[1:])) / (len(w) - 1))
    def generate(self, rng):
        out, v = [], "<s>"
        while v != "</s>" and len(out) < 12:
            v = rng.choices(self.vocab, [self.p(w, v) for w in self.vocab])[0]; out.append(v)
        return " ".join(out[:-1])

lm = KneserNeyBigram(["tôi ăn cơm", "tôi ăn phở", "bạn ăn cơm", "bạn uống trà"])
print("sums to 1:", round(sum(lm.p(w, "ăn") for w in lm.vocab), 6))
print("seen  ", round(lm.perplexity("tôi ăn cơm"), 2)); print("unseen", round(lm.perplexity("tôi uống phở"), 2))
print([lm.generate(random.Random(i)) for i in range(3)])
assert abs(sum(lm.p(w, "ăn") for w in lm.vocab) - 1) < 1e-9
```

::play ngram::

## Giới hạn, và vì sao cần mạng nơ-ron

- Số n-gram khả dĩ là $V^n$: với $V=50.000$, trigram đã là $1{,}25\cdot10^{14}$ ô.
- Không chia sẻ sức mạnh: thấy "ăn cơm" không giúp gì cho "ăn phở" vì với bảng đếm, hai từ này không liên quan.
- **Bengio 2003** (NNLM) sửa điều đó: mỗi từ là một vector học được, mạng nhận các vector lịch sử và đoán từ kế. Từ giống nhau có vector gần nhau nên khái quát được. Đây là tổ tiên trực tiếp của GPT.

## N-gram ngày nay

- **KenLM** vẫn dùng để lọc chất lượng dữ liệu (perplexity cao là chữ rác) và chấm lại trong nhận dạng giọng nói.
- **Cache**: một từ vừa xuất hiện thì dễ xuất hiện lại, nên trộn thêm xác suất đếm trong vài trăm từ gần nhất. Bản nơ-ron (Grave 2016) so trạng thái ẩn hiện tại với các trạng thái đã lưu.
- **Infini-gram** đếm n-gram bất kỳ trên hàng nghìn tỷ token bằng suffix array.
- **Prompt lookup decoding** dùng n-gram làm bản nháp ([[speculative]]).
- **Engram** của DeepSeek và embedding n-gram của Qwen đưa bảng tra n-gram trở lại bên trong LLM ([[moe]]).
- **Induction head** trong Transformer ([[giai-thich]]) về bản chất là một n-gram thích ứng ngay trong ngữ cảnh.

```quiz
Q: Giả định Markov bậc 2 nói gì?
A: Từ kế tiếp chỉ phụ thuộc 2 từ ngay trước nó (mô hình trigram).
Q: Xác suất tiếp nối trong Kneser–Ney đo cái gì?
A: Số từ khác nhau mà $w$ từng đứng sau, chia cho tổng số loại bigram, thay vì tần suất thô của $w$.
Q: Vì sao NNLM của Bengio khái quát tốt hơn bảng đếm?
A: Các từ giống nhau có embedding gần nhau, nên điều học được về từ này lan sang từ kia.
Q: Một mô hình n-gram không làm mượt gặp bigram mới. Perplexity là bao nhiêu?
A: Vô hạn, vì có một xác suất bằng 0.
```
