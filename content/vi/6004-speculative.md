---
id: speculative
title: Speculative decoding: từ bản nháp đến EAGLE, MTP và DFlash
part: 6
level: 3
minutes: 40
prereq: kv-cache giai-ma
---
Decode nghẽn ở đọc trọng số, còn phép tính thì dư. Vậy hãy **đoán trước vài token bằng model nhỏ**, rồi để model lớn **kiểm tra tất cả trong một lần chạy**. Kết quả có phân phối **giống hệt** model lớn.

## Quy tắc chấp nhận

Nháp lấy $x\sim q$. Model lớn cho $p$. Chấp nhận với xác suất $\min(1,p(x)/q(x))$. Nếu từ chối, lấy lại từ phần dư $\propto\max(p-q,0)$ và bỏ các token nháp phía sau.

**Vì sao đúng?** Xác suất ra $x$ là $\min(p,q)$ (đường chấp nhận) cộng $\max(p-q,0)$ (đường từ chối) $=p(x)$.

**Tính tay:** $p=(0.6,0.4)$, $q=(0.9,0.1)$. Tỉ lệ chấp nhận $=\sum\min(p,q)=0.6+0.1=0.7$. Khi từ chối, phần dư là $(0,0.3)$ nên luôn lấy token 2. Tổng: token 1 ra 0,6, token 2 ra $0.1+0.3=0.4$. Khớp $p$.

::play spec::

```python
import numpy as np
rng = np.random.default_rng(0)
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
V = 8; ZT = rng.normal(size=(V, V)) * 1.5; P = softmax(ZT); Q = softmax(ZT + .8 * rng.normal(size=(V, V)))      # toy target and drafter (bigram)

def speculative(n, k):
    out, calls = [0], 0
    while len(out) <= n:
        cur, draft = out[-1], []
        for _ in range(k): cur = rng.choice(V, p=Q[cur]); draft.append(cur)
        calls += 1; prev = out[-1]                                            # ONE target pass scores all k drafts
        for x in draft:
            if rng.random() < min(1, P[prev, x] / Q[prev, x]): out.append(x); prev = x
            else: r = np.maximum(P[prev] - Q[prev], 0); out.append(rng.choice(V, p=r / r.sum())); break
        else: out.append(rng.choice(V, p=P[prev]))                            # all accepted: one bonus token
    return np.array(out[1:n+1]), calls
def empirical(s): M = np.zeros((V, V)); np.add.at(M, (s[:-1], s[1:]), 1); return M / M.sum(1, keepdims=True)
s, calls = speculative(60000, 4)
print(f"tokens per target pass: {60000 / calls:.2f};  max gap to the target distribution: {np.abs(empirical(s) - P).max():.3f} (drafter's own gap {np.abs(Q - P).max():.3f})")
```

## Tăng tốc bao nhiêu?

Với xác suất chấp nhận mỗi token $a$ và $k$ token nháp, số token mỗi lần chạy model lớn là

$$\frac{1-a^{k+1}}{1-a}$$

::math::
**Nghĩa.** Số token trung bình nhận được mỗi lần chạy model lớn. $a$ là xác suất một token nháp được nhận, $k$ là số token nháp.

**Vì sao.** Token nháp thứ $j$ chỉ được giữ nếu nó và mọi token trước đều được nhận: xác suất $a^j$. Cộng thêm 1 token model lớn luôn tự cho. Tổng $1+a+a^2+\dots+a^k$ là cấp số nhân, rút gọn thành phân số trên.

**Ví dụ.** $a=0{,}5$, $k=3$: $1+0{,}5+0{,}25+0{,}125=1{,}875$. Theo công thức: $(1-0{,}0625)/0{,}5=1{,}875$, khớp. Thêm token nháp thứ 4 chỉ được thêm 0,06.
::endmath::

$a=0.8,k=4$: 3,36. Trừ thêm chi phí của bản nháp.

```python
def speedup(a, k, c): return (1 - a ** (k + 1)) / (1 - a) / (1 + k * c)       # c: cost of one draft step relative to a target step
for a in (.5, .7, .9): print(f"accept {a}:", {k: round(speedup(a, k, .05), 2) for k in (1, 2, 4, 8, 16)})
```

Nháp càng dài không phải càng tốt: từ đầu tiên sai trở đi đều phí.

## Các kiểu nháp

| Tên | Bản nháp là gì |
|---|---|
| Model nhỏ (2022–23) | model cùng họ, nhỏ hơn |
| **Prompt lookup**, REST | chép n-gram từ prompt hay kho; rất tốt khi sửa code, tóm tắt |
| Lookahead | tự sinh n-gram bằng lặp Jacobi |
| **Medusa** | nhiều đầu dự đoán $t+1,t+2,..$ gắn trên model |
| **EAGLE 1–3** | đầu nháp nhỏ tự hồi quy trên **đặc trưng** của model lớn, dạng cây; bản 3 bỏ việc đoán đặc trưng, đoán thẳng token từ đặc trưng của nhiều lớp |
| **MTP** | module dự đoán nhiều token học từ lúc pretrain (DeepSeek-V3, Qwen3-Next, GLM) |
| LayerSkip, tự nháp | dùng vài lớp đầu của chính model |
| **DFlash** (2026) | khuếch tán khối: cả khối trong một lần; **DFlare** cho mỗi lớp nháp tự trộn đặc trưng từ nhiều lớp của model lớn ([[diffusion-lm]]) |
| Dạng cây: SpecInfer, Sequoia | kiểm tra nhiều nhánh cùng lúc bằng mặt nạ cây |

::more Nháp không cần model: tra hậu tố::

Agent sửa code, sinh JSON, viết báo cáo theo mẫu: phần lớn đầu ra **đã từng xuất hiện**, trong prompt hoặc trong câu trả lời trước. **Suffix decoding** ([2411.04975](https://arxiv.org/abs/2411.04975)) tìm đoạn đuôi dài nhất của văn bản hiện tại từng xuất hiện trước đó, rồi nháp những gì đã theo sau nó. Khác prompt lookup ở ba điểm: kho gồm cả **câu trả lời cũ**, độ dài khớp **thay đổi**, và nhiều chỗ khớp thì **bỏ phiếu**. Khớp càng dài thì càng dám nháp dài.

```python
def suffix_draft(hist, k=8, longest=24):
    for L in range(min(longest, len(hist) - 1), 0, -1):                     # longest matching suffix first
        tail = hist[-L:]
        for i in range(len(hist) - L - 1, -1, -1):                          # newest occurrence first
            if hist[i:i + L] == tail: return hist[i + L:i + L + k], L
    return [], 0
def run(prompt, target):
    out, steps = [], 0
    while len(out) < len(target):
        d, L = suffix_draft(prompt + out); steps += 1; ok = 0
        while ok < len(d) and len(out) + ok < len(target) and d[ok] == target[len(out) + ok]: ok += 1
        out += target[len(out):len(out) + ok + 1]                           # accepted draft + one token from the big model
    return len(target) / steps
code = "def area ( w , h ) : return w * h \n def volume ( w , h , d ) : return area ( w , h ) * d \n print ( volume ( 2 , 3 , 4 ) )".split(" ")
edited = ["depth" if t == "d" else t for t in code]
print("rename a variable, rewrite the file:", round(run(code, edited), 1), "tokens per step")
print("fresh prose:", round(run(code, "the committee met on tuesday to discuss the new budget and the old bridge".split()), 1), "tokens per step")
```

vLLM 0.34 (11/2026) chạy toàn bộ việc này [trên GPU](https://vllm.ai/blog/2026-11-30-suffix-decoding-mrv2) và **học** nên kiểm bao nhiêu token nháp theo tỉ lệ chấp nhận gần đây: vắng khách thì kiểm nhiều, đông khách thì cắt phần đuôi ít hy vọng.

**Trong RL thì tra hậu tố càng hợp.** Khi sinh bài làm để huấn luyện, cùng một đề được làm đi làm lại, nên bài cũ là nguồn nháp rất tốt. Nháp bằng model nhỏ lại **lỗi thời** vì model chính đổi sau mỗi bước. **DAS** ([Together AI, 2026](https://www.together.ai/blog/distribution-aware-speculative-decoding)) dựng cây hậu tố từ các bài gần nhất, và dành nhiều token nháp hơn cho các bài **dự đoán sẽ dài**, vì cả lô phải chờ bài chậm nhất. Tác giả báo cáo giảm tới 50% thời gian sinh, đầu ra không đổi.

::end::

## Khi nào có lợi?

Lợi nhất khi **lô nhỏ** và văn bản dễ đoán (code, định dạng). Lô lớn thì GPU đã bận tính nên lợi ít hoặc còn chậm đi. Nhiệt độ cao làm giảm tỉ lệ chấp nhận.

```quiz
Q: Speculative decoding có làm giảm chất lượng không?
A: Không, với quy tắc chấp nhận chuẩn: phân phối đầu ra đúng bằng của model lớn. Vài biến thể nới lỏng ("typical acceptance") thì có thay đổi.
Q: Tỉ lệ chấp nhận trung bình của một token bằng gì?
A: $\sum_x\min(p(x),q(x))$, tức 1 trừ khoảng cách total variation giữa $p$ và $q$.
Q: Vì sao lợi ích giảm khi lô lớn?
A: Lô lớn đã tận dụng hết năng lực tính toán; token nháp bị từ chối trở thành phí thật.
Q: MTP có hai vai trò gì?
A: Tín hiệu huấn luyện dày hơn khi pretrain, và bản nháp có sẵn khi suy luận.
```
