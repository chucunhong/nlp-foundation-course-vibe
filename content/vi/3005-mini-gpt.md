---
id: mini-gpt
title: Ghép lại: một GPT nhỏ tự học trong trình duyệt
part: 3
level: 3
minutes: 55
prereq: khoi-transformer toi-uu
---
Mọi mảnh đã có. Bài này ghép thành một GPT hoàn chỉnh **kèm gradient viết tay**, chỉ dùng NumPy, chạy ngay trên trang này. Mục tiêu là nhìn thấy toàn bộ, không phải tốc độ.

## Dữ liệu đi qua mô hình

| Bước | Hình dạng |
|---|---|
| id token | $(B,T)$ |
| embedding + vị trí | $(B,T,d)$ |
| $L$ khối | $(B,T,d)$, không đổi |
| logit | $(B,T,V)$ |
| nhãn: dịch trái một vị trí | $(B,T)$ |

Mỗi vị trí là một bài tập đoán từ kế, nên một chuỗi 32 token cho 32 bài tập trong một lần chạy.

::play tinylm::

## Một autograd tí hon cho ma trận

Giống lớp `Value` ở [[mang-noron]], nhưng mỗi nút là một mảng. `unbroadcast` cộng gradient về đúng hình dạng khi NumPy đã tự nhân bản chiều.

```python
import numpy as np
rng = np.random.default_rng(0)

def unbroadcast(g, shape):
    while g.ndim > len(shape): g = g.sum(0)
    for i, n in enumerate(shape):
        if n == 1 and g.shape[i] != 1: g = g.sum(i, keepdims=True)
    return g

class T:
    def __init__(s, data, parents=(), back=None): s.d = np.asarray(data, float); s.g = np.zeros_like(s.d); s.p = parents; s.back = back
    def __add__(a, b):
        b = b if isinstance(b, T) else T(b)
        def back(g): a.g += unbroadcast(g, a.d.shape); b.g += unbroadcast(g, b.d.shape)
        return T(a.d + b.d, (a, b), back)
    def __mul__(a, b):
        b = b if isinstance(b, T) else T(b)
        def back(g): a.g += unbroadcast(g * b.d, a.d.shape); b.g += unbroadcast(g * a.d, b.d.shape)
        return T(a.d * b.d, (a, b), back)
    def __matmul__(a, b):
        def back(g): a.g += unbroadcast(g @ b.d.swapaxes(-1, -2), a.d.shape); b.g += unbroadcast(a.d.swapaxes(-1, -2) @ g, b.d.shape)
        return T(a.d @ b.d, (a, b), back)
    def reshape(a, *sh): return T(a.d.reshape(*sh), (a,), lambda g: a.__setattr__("g", a.g + g.reshape(a.d.shape)))
    def swap(a, i, j): return T(a.d.swapaxes(i, j), (a,), lambda g: a.__setattr__("g", a.g + g.swapaxes(i, j)))
    def relu(a): return T(np.maximum(a.d, 0), (a,), lambda g: a.__setattr__("g", a.g + g * (a.d > 0)))
    def take(a, idx):
        def back(g): np.add.at(a.g, idx, g)
        return T(a.d[idx], (a,), back)
    def rmsnorm(a):
        r = np.sqrt((a.d ** 2).mean(-1, keepdims=True) + 1e-6)
        return T(a.d / r, (a,), lambda g: a.__setattr__("g", a.g + g / r - a.d * (g * a.d).mean(-1, keepdims=True) / r ** 3))
    def softmax(a):
        e = np.exp(a.d - a.d.max(-1, keepdims=True)); p = e / e.sum(-1, keepdims=True)
        return T(p, (a,), lambda g: a.__setattr__("g", a.g + p * (g - (g * p).sum(-1, keepdims=True))))
    def xent(a, y):
        e = np.exp(a.d - a.d.max(-1, keepdims=True)); p = e / e.sum(-1, keepdims=True); n = y.size
        q = p.copy(); np.put_along_axis(q, y[..., None], np.take_along_axis(q, y[..., None], -1) - 1, -1)      # p - y
        return T(-np.log(np.take_along_axis(p, y[..., None], -1)).mean(), (a,), lambda g: a.__setattr__("g", a.g + g * q / n))
    def backward(s):
        order, seen = [], set()
        def visit(v):
            if id(v) not in seen: seen.add(id(v)); [visit(p) for p in v.p]; order.append(v)
        visit(s); s.g = np.ones_like(s.d)
        for v in reversed(order):
            if v.back: v.back(v.g)
print("ok")
```

## Mô hình

```python
class GPT:
    def __init__(m, V, d=32, h=4, L=2, ctx=32):
        m.h, m.ctx = h, ctx; w = lambda *s, k=1.0: T(rng.normal(0, .08 * k, s)); r = (2 * L) ** -.5
        m.tok, m.pos, m.head = w(V, d), w(ctx, d), w(d, V)
        m.blocks = [dict(q=w(d, d), k=w(d, d), v=w(d, d), o=w(d, d, k=r), up=w(d, 4*d), down=w(4*d, d, k=r)) for _ in range(L)]
        m.params = [m.tok, m.pos, m.head] + [p for b in m.blocks for p in b.values()]
    def __call__(m, ids):
        B, n = ids.shape; x = m.tok.take(ids) + m.pos.take(np.arange(n))
        causal = np.where(np.tril(np.ones((n, n))), 0., -1e9)
        for b in m.blocks:
            z = x.rmsnorm(); d = z.d.shape[-1]
            q, k, v = ((z @ b[c]).reshape(B, n, m.h, d // m.h).swap(1, 2) for c in "qkv")
            a = ((q @ k.swap(-1, -2)) * (d // m.h) ** -.5 + causal).softmax()
            x = x + (a @ v).swap(1, 2).reshape(B, n, d) @ b["o"]                 # communicate
            x = x + (x.rmsnorm() @ b["up"]).relu() @ b["down"]                   # think
        return x.rmsnorm() @ m.head

text = ("trăm năm trong cõi người ta , chữ tài chữ mệnh khéo là ghét nhau . "
        "trải qua một cuộc bể dâu , những điều trông thấy mà đau đớn lòng . ") * 8
chars = sorted(set(text)); ix = {c: i for i, c in enumerate(chars)}; data = np.array([ix[c] for c in text])
gpt = GPT(len(chars)); print("parameters:", sum(p.d.size for p in gpt.params), " vocab:", len(chars), " ln V =", round(np.log(len(chars)), 2))

# Check one gradient against a finite difference before trusting the code
x, y = data[None, :16], data[None, 1:17]; loss = gpt(x).xent(y); loss.backward()
p = gpt.blocks[0]["q"]; g = p.g[1, 2]; e = 1e-5
p.d[1, 2] += e; up = gpt(x).xent(y).d; p.d[1, 2] -= 2 * e; dn = gpt(x).xent(y).d; p.d[1, 2] += e
print("backprop", g, " finite difference", (up - dn) / (2 * e)); assert np.isclose(g, (up - dn) / (2 * e), rtol=1e-3)
```

## Huấn luyện và sinh chữ

```python
M = [np.zeros_like(p.d) for p in gpt.params]; S = [np.zeros_like(p.d) for p in gpt.params]
for step in range(1, 301):
    i = rng.integers(0, len(data) - 33, 8)
    loss = gpt(np.stack([data[j:j+32] for j in i])).xent(np.stack([data[j+1:j+33] for j in i]))
    for p in gpt.params: p.g = np.zeros_like(p.d)
    loss.backward(); lr = 3e-3 * min(1, step / 30)
    for p, m, s in zip(gpt.params, M, S):                                        # Adam
        m += .1 * (p.g - m); s += .001 * (p.g ** 2 - s)
        p.d -= lr * (m / (1 - .9 ** step)) / (np.sqrt(s / (1 - .999 ** step)) + 1e-8)
    if step in (1, 50, 100, 200, 300): print(step, round(float(loss.d), 3))

out = [ix[c] for c in "trăm năm"]
for _ in range(70): out.append(int(gpt(np.array([out[-32:]])).d[0, -1].argmax()))
print("".join(chars[i] for i in out))
assert loss.d < 0.6
```

Nó thuộc lòng hai câu Kiều. Đó là **học vẹt**, đúng như mong đợi với 134 ký tự lặp lại: mô hình hoạt động, nhưng muốn khái quát phải có nhiều dữ liệu khác nhau.

## Ba phép thử trước khi chạy lâu

Mạng nơ-ron hỏng rất **im lặng**: code sai vẫn chạy, loss vẫn giảm, chỉ là kém hơn đáng lẽ. Ba phép thử dưới đây (theo [công thức của Karpathy](https://karpathy.github.io/2019/04/25/recipe/)) chỉ tốn vài giây:

1. **Loss đầu tiên** phải gần $\ln V$: chưa học gì thì đoán đều mọi token. Cao hơn nhiều là khởi tạo sai.
2. **Không nhìn trộm**: đổi token cuối thì dự đoán ở các vị trí trước phải y nguyên.
3. **Học thuộc một batch nhỏ**: loss phải về gần 0. Không về được thì đừng chạy cả bộ dữ liệu, vì chắc chắn còn lỗi.

```python
fresh = GPT(len(chars)); x, y = data[None, :32].repeat(2, 0), data[None, 1:33].repeat(2, 0)
print("1. first loss", round(float(fresh(x).xent(y).d), 2), " should be near ln V =", round(float(np.log(len(chars))), 2))

def leaks(model, n=16):                                # change ONLY the last token: predictions at earlier positions must not move
    a = data[None, :n].copy(); b = a.copy(); b[0, -1] = (b[0, -1] + 1) % len(chars)
    return float(abs(model(a).d - model(b).d)[0, :-1].max())
peeking = lambda ids: T(fresh(ids).d + fresh(ids[:, ::-1]).d)               # a bug on purpose: also reads the text backwards
print("2. change at earlier positions: correct model", leaks(fresh), " buggy model", round(leaks(peeking), 3))

M = [np.zeros_like(p.d) for p in fresh.params]; S = [np.zeros_like(p.d) for p in fresh.params]
for step in range(1, 151):                             # the same tiny batch over and over
    loss = fresh(x).xent(y)
    for p in fresh.params: p.g = np.zeros_like(p.d)
    loss.backward()
    for p, m, s in zip(fresh.params, M, S): m += .1 * (p.g - m); s += .001 * (p.g ** 2 - s); p.d -= 3e-3 * (m / (1 - .9 ** step)) / (np.sqrt(s / (1 - .999 ** step)) + 1e-8)
print("3. loss on one tiny batch after 150 steps", round(float(loss.d), 4)); assert loss.d < .05 and leaks(fresh) == 0
```

## Thử nghiệm nên làm

1. Bỏ `+ causal`. Loss giảm nhanh bất thường nhưng sinh ra chữ vô nghĩa: mô hình nhìn trộm đáp án.
2. Bỏ `m.pos.take(...)`. Mô hình tệ hơn thế nào?
3. Đặt `L=0`. Còn lại một mô hình bigram; loss dừng ở đâu?
4. Bỏ hệ số `(d // m.h) ** -.5`.
5. Thay argmax bằng lấy mẫu có nhiệt độ ([[giai-ma]]).

## Từ đây tới LLM thật

Khác biệt chủ yếu là **quy mô**: tokenizer thay ký tự, RoPE, SwiGLU, KV cache, hàng nghìn GPU, hàng nghìn tỷ token. Bộ khung vẫn là khoảng 15 dòng trong `__call__`.

```quiz
Q: Vì sao một chuỗi 32 token cho 32 bài tập huấn luyện?
A: Nhờ causal mask, mỗi vị trí chỉ thấy quá khứ nên đều là một bài đoán từ kế hợp lệ, tính cùng lúc.
Q: Bỏ causal mask thì loss giảm nhanh nhưng sinh chữ tệ. Vì sao?
A: Khi huấn luyện, mỗi vị trí nhìn thấy luôn token kế tiếp nên chỉ học cách chép; khi sinh, token đó không tồn tại.
Q: Nhãn được tạo từ đầu vào thế nào?
A: Dịch trái một vị trí: nhãn tại $t$ là token tại $t+1$.
Q: Đặt số khối $L=0$ thì còn lại mô hình gì?
A: Gần như bigram: logit chỉ phụ thuộc token hiện tại (và vị trí của nó).
```
