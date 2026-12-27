---
id: giai-ma
title: Giải mã: greedy, beam, top-k, top-p, min-p và đầu ra có cấu trúc
part: 6
level: 1
minutes: 40
prereq: ho-model xac-suat
---
Mô hình chỉ đưa ra phân phối. Việc biến phân phối thành chữ là của **thuật toán giải mã**, và nó có thể làm cùng một mô hình trở nên nhàm chán, sáng tạo hoặc loạn ngôn.

## Tất định

- **Greedy**: luôn lấy token lớn nhất. Ổn định nhưng hay lặp.
- **Beam search**: giữ $B$ chuỗi tốt nhất. Tốt cho dịch, nhận dạng giọng nói. Với văn bản mở, chuỗi xác suất cao nhất thường nhạt và lặp lại (Holtzman 2019): con người không nói câu dễ đoán nhất.

Beam cần **chuẩn hóa độ dài** vì mỗi token thêm vào làm log-xác suất giảm: chia $|y|^\alpha$.

## Lấy mẫu có cắt đuôi

Đuôi của phân phối có hàng chục nghìn token tệ; cộng lại chúng chiếm tỉ lệ đáng kể.

| Cách | Giữ lại | Nhận xét |
|---|---|---|
| Nhiệt độ $T$ | tất cả, làm nhọn hay phẳng | $T<1$ chắc chắn hơn |
| **Top-k** | $k$ token lớn nhất | cứng nhắc: $k$ cố định dù phân phối nhọn hay phẳng |
| **Top-p** (nucleus) | tập nhỏ nhất có tổng $\ge p$ | tự co giãn |
| **Min-p** | token có $p_i\ge m\cdot p_{max}$ | chịu được nhiệt độ cao |
| Typical | token có độ bất ngờ gần entropy | |
| $\eta$, $\epsilon$ cutoff; Mirostat; top-a; top-n-sigma; DRY; XTC | | các biến thể khác |

**Tính tay:** $p=(0.5,0.25,0.15,0.07,0.03)$. Top-k=2 giữ 2. Top-p=0,8 giữ 3 (0,5+0,25+0,15=0,9). Min-p=0,1 giữ mọi token $\ge0.05$: 4 token.

::play sampling::

```python
import numpy as np
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()
def filter_probs(logits, T=1., k=0, p=1., min_p=0.):
    P = softmax(np.asarray(logits, float) / T); order = np.argsort(-P); keep = np.ones(len(P), bool)
    if k: keep[order[k:]] = False
    if p < 1: c = np.cumsum(P[order]); keep[order[1:][c[:-1] >= p]] = False      # keep the token that crosses p
    if min_p: keep &= P >= min_p * P.max()
    P = P * keep; return P / P.sum()
z = np.log([.5, .25, .15, .07, .03])
for kw in (dict(k=2), dict(p=.8), dict(min_p=.1), dict(T=2.), dict(T=.5)): print(f"{str(kw):15s}", filter_probs(z, **kw).round(3))

def beam_search(step, start, B, L, alpha=0.7):
    beams, done = [((start,), 0.)], []
    for _ in range(L):
        cand = [(s + (t,), lp + np.log(q)) for s, lp in beams for t, q in step(s).items()]
        cand.sort(key=lambda c: -c[1]); beams = []
        for s, lp in cand:
            (done if s[-1] == "</s>" else beams).append((s, lp))
            if len(beams) == B: break
        if not beams: break
    return max(done or beams, key=lambda c: c[1] / len(c[0]) ** alpha)
G = {"<s>": {"the": .6, "a": .4}, "the": {"cat": .35, "dog": .33, "end": .32}, "a": {"bird": .9, "cat": .1},
     "cat": {"</s>": 1.}, "dog": {"</s>": 1.}, "end": {"</s>": 1.}, "bird": {"</s>": 1.}}
for B in (1, 2): s, lp = beam_search(lambda s: G[s[-1]], "<s>", B, 5); print(f"beam {B}: {' '.join(s)}  p={np.exp(lp):.3f}")
```

Greedy (beam 1) chọn "the" vì 0,6 > 0,4 rồi kẹt ở nhánh kém. Beam 2 tìm được "a bird" với xác suất 0,36.

## Chống lặp

**Repetition penalty** chia logit của token đã xuất hiện; **frequency/presence penalty** trừ theo số lần; **no-repeat n-gram** cấm hẳn. Dùng quá tay sẽ phá code và bảng, nơi lặp là bình thường.

## Giải mã đối lập

**Contrastive decoding**: lấy logit model lớn trừ logit model nhỏ, làm nổi điều chỉ model lớn biết. **DoLa** làm vậy giữa lớp cuối và lớp đầu. **CFG** cho văn bản, **context-aware decoding**: khuếch đại ảnh hưởng của tài liệu, giảm ảo giác trong RAG.

## Chọn câu thay vì chọn token

- **Diverse beam**: chia beam thành nhóm và phạt nhóm sau nếu giống nhóm trước.
- **Contrastive search**: chọn token vừa xác suất cao, vừa có vector **không giống** các token đã viết: $(1-\alpha)\,p(v)-\alpha\max_j\cos(h_v,h_j)$.
- **MBR** (rủi ro Bayes tối thiểu): lấy mẫu nhiều câu, chọn câu **giống các câu còn lại nhất** theo một độ đo như chrF hoặc COMET. Mạnh trong dịch máy, vì câu có xác suất cao nhất thường không phải câu tốt nhất. Self-consistency ([[prompt]]) là MBR với độ đo "đáp án bằng nhau".

```python
def f1(a, b): a, b = set(a.split()), set(b.split()); return 2 * len(a & b) / (len(a) + len(b))
S = {"the cat sat on the mat": .10, "a cat sat on the mat": .09, "the cat is on the mat": .09, "the cat sat on a mat": .08, "": .14}      # an empty output is the single most likely string
total = sum(S.values()); risk = {h: sum(q / total * f1(h, r) if h or r else q / total for r, q in S.items()) for h in S}
print("most probable:", repr(max(S, key=S.get)), "| MBR picks:", repr(max(risk, key=risk.get)))
```

## Đầu ra có cấu trúc

Muốn JSON hợp lệ 100%, đừng năn nỉ trong prompt: **che** mọi token làm hỏng cú pháp. Biên dịch regex/JSON Schema/văn phạm thành máy trạng thái, mỗi trạng thái có danh sách token được phép (Outlines, **XGrammar**, llguidance, GBNF của llama.cpp).

```python
import json
rng = np.random.default_rng(1)
VOCAB = ['{', '}', '"age"', '"name"', ':', ',', '"An"', '"Bình"', '30', '7', 'xin chào', 'null']
FSM = {0: {'{': 1}, 1: {'"name"': 2}, 2: {':': 3}, 3: {'"An"': 4, '"Bình"': 4}, 4: {',': 5}, 5: {'"age"': 6}, 6: {':': 7}, 7: {'30': 8, '7': 8}, 8: {'}': 9}}
def constrained():
    s, out = 0, ""
    while s != 9:
        logits = rng.normal(size=len(VOCAB))                                       # a model with no idea about JSON
        mask = np.array([t in FSM[s] for t in VOCAB]); P = softmax(np.where(mask, logits, -1e9))
        t = VOCAB[rng.choice(len(VOCAB), p=P)]; out += t; s = FSM[s][t]
    return out
outs = [constrained() for _ in range(200)]; print(outs[:3]); print("valid JSON:", np.mean([isinstance(json.loads(o), dict) for o in outs]))
```

::more Từ vựng 200.000 token thì kiểm từng token sao nổi?::

Rất nhiều token giống hệt nhau dưới mắt văn phạm: trong một chuỗi JSON, `mèo` và `chó` có tác dụng như nhau. **CFGzip** ([Sullivan & Koller 2026](https://arxiv.org/abs/2605.29986), giải Outstanding EMNLP) gom trước các token thay thế được cho nhau thành lớp, mỗi bước chỉ kiểm một đại diện mỗi lớp. Kết quả không đổi một byte nào; tác giả báo cáo độ trễ giảm tới 75 lần với văn phạm khó.

```python
import itertools
chars = 'ab07"{}:, '                                         # grammar as a character machine: { "word" : number }
def step(s, c):                                              # state after reading one character, None = broken
    if s == 0: return 1 if c == '{' else None
    if s == 1: return 2 if c == '"' else 1 if c == ' ' else None
    if s == 2: return 3 if c == '"' else 2
    if s == 3: return 4 if c == ':' else 3 if c == ' ' else None
    if s == 4: return 5 if c in '07' else 4 if c == ' ' else None
    if s == 5: return 5 if c in '07' else 6 if c == '}' else None
def run(s, tok):
    for c in tok:
        s = step(s, c) if s is not None else None
    return s
vocab = [''.join(t) for n in (1, 2, 3, 4) for t in itertools.product(chars, repeat=n)]
groups = {}
for t in vocab: groups.setdefault(tuple(run(s, t) for s in range(6)), []).append(t)     # same effect from every state = interchangeable
rep = {t: min(g, key=len) for g in groups.values() for t in g}
allowed = lambda s: {t for t in vocab if run(s, t) is not None}
fast = lambda s: {t for t, ok in ((t, okay[rep[t]]) for t in vocab) if ok}
for s in range(6):
    okay = {min(g, key=len): run(s, min(g, key=len)) is not None for g in groups.values()}
    assert fast(s) == allowed(s)
print(f"{len(vocab)} tokens, {len(groups)} classes: the grammar checks {len(vocab) // len(groups)} times fewer tokens, same masks in every state")
for g in sorted(groups.values(), key=len)[-3:]: print(len(g), "tokens such as", g[:6])
```

Đoạn code dùng máy trạng thái hữu hạn, nên so được đúng tuyệt đối. Văn phạm phi ngữ cảnh có ngăn xếp nên bài toán đó không quyết định được; CFGzip dùng một cách gom chặt hơn, tính được.

::end::

> **Bẫy:** cú pháp đúng không có nghĩa nội dung đúng. Ép định dạng quá sớm cũng có thể làm suy luận kém đi; hãy để mô hình nghĩ tự do trước rồi mới ép phần kết quả.

::more Che token làm méo phân phối::

Che token sai ở từng bước bảo đảm câu hợp lệ, nhưng không bảo đảm câu được rút **đúng tỉ lệ**: model có thể đi vào ngõ cụt rồi bị ép viết phần cuối mà nó thấy rất vô lý. **SMC steering** ([Lew 2023](https://arxiv.org/abs/2306.03081)) chữa bằng cách sinh nhiều bản song song ("hạt"). Sau mỗi bước, bản nào giữ được nhiều xác suất qua lớp che thì được nhân lên, bản bị ép thì bị loại.

```python
import numpy as np, itertools
P = np.array([[.6, .3, .1], [.2, .5, .3], [.3, .1, .6]]); L, GOAL = 6, 8                       # a tiny LM over the tokens 0, 1, 2; constraint: the six tokens must add up to 8
prob = lambda s: P[0, s[0]] * np.prod([P[a, b] for a, b in zip(s, s[1:])])
exact = {s: prob(s) for s in itertools.product(range(3), repeat=L) if sum(s) == GOAL}; Z = sum(exact.values()); exact = {s: p / Z for s, p in exact.items()}
def sample(n, resample, seed=0):
    rng = np.random.default_rng(seed); X = np.zeros((n, 1), int)                                     # n partial texts ("particles"), all starting from token 0
    for t in range(L):
        rest = GOAL - X.sum(1)[:, None] - np.arange(3); ok = (rest >= 0) & (rest <= 2 * (L - t - 1))        # which next tokens can still satisfy the constraint
        q = P[X[:, -1]] * ok; w = q.sum(1); c = q.cumsum(1) / w[:, None]                               # w = probability mass that survived the mask
        X = np.c_[X, (c < rng.random((n, 1))).sum(1)]
        if resample: X = X[rng.choice(n, n, p=w / w.sum())]                                         # copy texts that kept much mass, drop texts forced into a corner
    return X[:, 1:]
for name, r in (("token masking", False), ("SMC steering", True)):
    X = sample(40000, r); s, k = np.unique(X, axis=0, return_counts=True); f = {tuple(map(int, a)): b / len(X) for a, b in zip(s, k)}
    print(f"{name:14s} all valid: {bool((X.sum(1) == GOAL).all())}, distance from the right distribution: {sum(abs(exact[a] - f.get(a, 0)) for a in exact) / 2:.3f}")
```

Cả hai đều cho 100% câu hợp lệ, nhưng chỉ SMC cho ra gần đúng phân phối có điều kiện. Cái giá là phải chạy nhiều bản cùng lúc. Cách này cũng dùng được với ràng buộc mềm (điểm phong cách, điểm từ reward model).

::end::

## Vì sao $T=0$ vẫn cho kết quả khác nhau?

Cộng số thực trên máy **phụ thuộc thứ tự**: $(a+b)+c\ne a+(b+c)$ ở vài chữ số cuối. Trên máy chủ, số người dùng cùng lúc quyết định kích thước lô; kích thước lô quyết định cách nhân ma trận chia việc và thứ tự cộng. Vậy câu trả lời của bạn phụ thuộc vào **tải của máy chủ**, dù từng phép tính đều tất định. Khi hai token đầu bảng gần bằng điểm nhau, sai số nhỏ đó lật lựa chọn, và mọi token sau đi đường khác.

[Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025) hỏi Qwen3-235B cùng một câu 1.000 lần ở $T=0$: nhận **80 câu trả lời khác nhau**. Cả 1.000 câu giống hệt nhau ở 102 token đầu, rồi tách ở token 103.

```python
import numpy as np
r = np.random.default_rng(0); V, d = 500, 64
A, E, W = r.normal(size=(d, d)) * .2, r.normal(size=(V, d)), r.normal(size=(V, d))
def matvec(M, x, chunk):                                           # add up the products in groups of `chunk`, as a kernel for another batch size would
    P = (M * x).astype(np.float16); return sum(P[:, i:i+chunk].sum(1, dtype=np.float16) for i in range(0, d, chunk)).astype(np.float16)
def greedy(chunk, n=300):
    h, t, out = np.zeros(d, np.float16), 1, []
    for _ in range(n): h = np.tanh(matvec(A, h, chunk) + E[t]).astype(np.float16); t = int(matvec(W, h, chunk).argmax()); out.append(t)
    return out
base = greedy(64)
for c in (64, 32, 16, 8, 1):
    o = greedy(c); k = next((i for i in range(len(o)) if o[i] != base[i]), None); print(f"chunk {c:2d}:", "identical" if k is None else f"first difference at token {k}")
```

::play ndet::

**Cách chữa**: dùng kernel **bất biến theo lô** (batch-invariant), luôn cộng theo một thứ tự cố định; vLLM có biến `VLLM_BATCH_INVARIANT=1`, đổi lại chậm hơn. Đáng dùng khi gỡ lỗi, khi kiểm thử hồi quy, và nhất là trong RL: nếu máy sinh và máy học tính ra xác suất khác nhau thì "on-policy" thật ra đã lệch.

## Khuyến nghị

- Trích xuất, phân loại: $T=0$.
- Trò chuyện: $T\approx0{,}7$–1, top-p 0,9–0,95 hoặc min-p 0,05–0,1.
- Model suy luận: theo khuyến nghị nhà phát hành (thường $T=0{,}6$–1); greedy dễ gây lặp vô tận.
- $T=0$ vẫn có thể không lặp lại được: gộp lô khác nhau làm thứ tự cộng số thực khác nhau.

```quiz
Q: Vì sao top-p thích nghi tốt hơn top-k?
A: Số token giữ lại thay đổi theo độ nhọn của phân phối: chắc chắn thì giữ ít, phân vân thì giữ nhiều.
Q: Min-p=0,1 với $p_{max}=0{,}5$ giữ token nào?
A: Mọi token có xác suất từ 0,05 trở lên.
Q: Vì sao beam search cho văn bản mở lại nhạt?
A: Chuỗi có xác suất cao nhất thường chung chung và lặp; văn bản người viết có độ bất ngờ dao động.
Q: Giải mã có ràng buộc bảo đảm điều gì, không bảo đảm điều gì?
A: Bảo đảm cú pháp hợp lệ. Không bảo đảm giá trị bên trong đúng.
```
