---
id: kv-cache
title: KV cache, prefill, decode và lập lịch phục vụ
part: 6
level: 2
minutes: 45
prereq: attention-hieu-qua
---
Vì sao chữ đầu tiên hiện chậm còn các chữ sau hiện đều? Vì LLM chạy hai pha rất khác nhau.

## Hai pha

| | Prefill (đọc đề) | Decode (viết) |
|---|---|---|
| Xử lý | cả prompt song song | từng token một |
| Nghẽn ở | **tính toán** (FLOPS) | **băng thông bộ nhớ** |
| Đo bằng | **TTFT**: thời gian tới token đầu | **TPOT/ITL**: thời gian mỗi token |

**Tính tay:** để sinh một token phải đọc toàn bộ trọng số (kích hoạt) từ bộ nhớ. Model 8B ở 4 bit là 4 GB; GPU có băng thông 1.000 GB/s: tối đa khoảng 250 token/s cho **một** người dùng, dù GPU mạnh tới đâu. Phục vụ nhiều người cùng lúc thì chia nhau một lần đọc trọng số: đó là lý do **gộp lô** quan trọng.

::play kvcache::

## KV cache

Token cũ không thay đổi K và V (nhờ causal mask), nên lưu lại. Không cache: sinh $n$ token tốn $O(n^2)$ lần xử lý token; có cache: $O(n)$.

```python
import numpy as np
rng = np.random.default_rng(0); d = 32; WQ, WK, WV = rng.normal(0, d ** -.5, (3, d, d))
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
def full(X): s = X @ WQ @ (X @ WK).T / d ** .5; return softmax(np.where(np.tril(np.ones(s.shape, bool)), s, -np.inf)) @ (X @ WV)

class Cache:
    def __init__(self): self.K, self.V = np.zeros((0, d)), np.zeros((0, d))
    def step(self, x):                                        # x: (m, d) new tokens; prefill if m > 1
        n = len(self.K); self.K = np.vstack([self.K, x @ WK]); self.V = np.vstack([self.V, x @ WV])
        s = x @ WQ @ self.K.T / d ** .5
        s = np.where(np.arange(len(self.K)) <= n + np.arange(len(x))[:, None], s, -np.inf)
        return softmax(s) @ self.V
X = rng.normal(size=(12, d)); c = Cache()
out = [c.step(X[:8])] + [c.step(X[i:i+1]) for i in range(8, 12)]
assert np.allclose(np.vstack(out), full(X)); print("cached decoding equals the full forward pass")
P, N = 1000, 500; print("tokens processed without cache:", sum(P + i for i in range(N)), " with cache:", P + N - 1)
```

## Quản lý bộ nhớ và gộp lô

- **Gộp lô liên tục** (Orca, 2022): yêu cầu nào xong thì thay ngay bằng yêu cầu mới, không chờ cả lô.
- **PagedAttention** (vLLM, 2023): cấp cache theo trang như bộ nhớ ảo; hầu như hết phân mảnh.
- **Prefix caching** (RadixAttention của SGLang): các yêu cầu chung system prompt dùng chung cache. Rẻ và nhanh hơn nhiều lần. Đặt phần cố định lên **đầu** prompt.
- **Chunked prefill**: chia prompt dài thành khúc, xen với decode để người khác không bị khựng.
- **Tách prefill/decode** (DistServe, Mooncake, Dynamo): hai cụm máy riêng, chuyển KV qua mạng.
- **Offload KV** xuống RAM/SSD (LMCache).

```python
def simulate(lengths, slots, continuous):
    queue, active, t, busy = list(lengths), [], 0, 0
    while queue or active:
        if continuous or not active:
            while queue and len(active) < slots: active.append(queue.pop(0))
        t += 1; busy += len(active); active = [a - 1 for a in active if a > 1]
    return t, busy / (t * slots)
L = rng.integers(5, 200, 64).tolist()
for name, c in (("static batching", False), ("continuous batching", True)): t, u = simulate(L, 8, c); print(f"{name:20s} {t:5d} steps, slots busy {u:.0%}")
```

## Khi agent sửa lịch sử

Prefix cache giả định prompt chỉ **dài thêm**. Agent thì hay sửa: bỏ kết quả công cụ cũ, tóm tắt, thử lại bước hỏng. Sửa một chỗ là mọi thứ phía sau phải prefill lại. Có thể cắt đoạn giữa ra rồi **dồn** phần sau lên không? Với RoPE, khóa ở vị trí $p$ là $R(p)\,k$, nên lùi $m$ chỗ chỉ là quay thêm: $R(-m)R(p)k=R(p-m)k$.

```python
import numpy as np
rng = np.random.default_rng(1); d, n, cut = 16, 40, slice(10, 20); m = 10
freq = 10000. ** (-np.arange(0, d, 2) / d)
def rot(X, pos):                                                            # RoPE: rotate each pair of channels by pos * freq
    a = np.asarray(pos)[:, None] * freq; x, y = X[:, ::2], X[:, 1::2]; out = np.empty_like(X)
    out[:, ::2], out[:, 1::2] = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a); return out
Wq, Wk, Wv = rng.normal(size=(3, d, d)) / d ** .5
def layer(X):                                                               # one causal attention layer; returns output and cached keys
    p = np.arange(len(X)); K = rot(X @ Wk, p); A = rot(X @ Wq, p) @ K.T / d ** .5; A[np.triu_indices(len(X), 1)] = -1e9
    A = np.exp(A - A.max(1, keepdims=True)); return X + A / A.sum(1, keepdims=True) @ (X @ Wv), K
X = rng.normal(size=(n, d)); short = np.delete(X, cut, axis=0)              # the agent deletes tokens 10..19
H, K1 = layer(X); _, K2 = layer(H); h, k1 = layer(short); _, k2 = layer(h)  # old cache versus honest recomputation
splice = lambda K: rot(K[20:], np.full(n - 20, -m))                         # keep the tail, rotate it back by m positions
err = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
print(f"layer 1 keys: error {err(splice(K1), k1[10:]):.1e}   without rotation {err(K1[20:], k1[10:]):.2f}")
print(f"layer 2 keys: error {err(splice(K2), k2[10:]):.2f}  <- the tail still remembers the deleted text")
assert err(splice(K1), k1[10:]) < 1e-9
```

Phép quay sửa **vị trí** chính xác, nhưng từ lớp 2 trở đi trạng thái của phần đuôi đã **trộn** nội dung bị xóa. Vì vậy có hai chế độ: *ghép tại chỗ* (nhanh, vẫn nhớ mờ đoạn cũ) và *prefill lại từ chỗ sửa* (chậm, quên thật). **Leyline** (2026) để chương trình agent chọn chế độ; **Callo** (2026) dùng cache đã hỏng để viết **bản nháp** trong lúc chờ prefill, rồi kiểm tra bằng cache đúng ([[speculative]]). Cách rẻ nhất vẫn là thiết kế agent **chỉ thêm vào cuối**, và gom các lần sửa vào một lần nén.

## Nén KV cache

Bốn hướng: kiến trúc ([[attention-hieu-qua]]), bỏ token ([[sparse-attention]]), lượng tử hóa (KIVI, **TurboQuant**, xem [[luong-tu]]), chia sẻ.

> **Bẫy đo đạc:** "token/giây" không rõ nghĩa. Hỏi: mỗi người dùng hay tổng? gồm prompt không? độ dài vào/ra? Dùng **goodput**: số yêu cầu/giây đạt ngưỡng TTFT và TPOT.

```quiz
Q: Vì sao decode nghẽn ở băng thông bộ nhớ?
A: Mỗi token phải đọc toàn bộ trọng số kích hoạt nhưng chỉ làm ít phép tính trên đó.
Q: Điều gì cho phép KV cache cho kết quả chính xác?
A: Causal mask: biểu diễn của token cũ không phụ thuộc token mới nên K, V của chúng không đổi.
Q: Gộp lô liên tục hơn gộp lô tĩnh ở đâu?
A: Chỗ trống được lấp ngay khi một yêu cầu xong, không phải đợi yêu cầu dài nhất trong lô.
Q: Vì sao nên đặt system prompt cố định ở đầu?
A: Prefix cache chỉ dùng lại được phần đầu giống hệt nhau; thay đổi sớm làm mất toàn bộ phần sau.
```
