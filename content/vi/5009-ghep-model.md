---
id: ghep-model
title: Ghép nhiều model: gộp trọng số, ensemble, định tuyến, xếp tầng
part: 5
level: 2
minutes: 35
prereq: peft
---
Có nhiều model trong tay thì kết hợp ở đâu? Có ba chỗ: **trọng số** (trước khi chạy), **đầu ra** (sau khi chạy), hoặc **chọn một** (trước mỗi câu hỏi).

| Kiểu | Chi phí khi chạy | Cần gì |
|---|---|---|
| Gộp trọng số (merging) | 1 model | cùng kiến trúc, cùng gốc |
| Ensemble đầu ra | $k$ model | gì cũng được |
| Định tuyến (routing) | 1 model + bộ chọn | dữ liệu chấm điểm |
| Xếp tầng (cascade) | 1 đến $k$ | tín hiệu "chưa chắc" |

## Gộp trọng số

- **Model soup**: trung bình nhiều lần fine-tune từ **cùng một gốc**.
- **Phép cộng việc**: vector việc $\tau=\theta_{ft}-\theta_{gốc}$; cộng để thêm kỹ năng, trừ để bỏ.
- **TIES**: bỏ thay đổi nhỏ, bầu dấu, chỉ cộng phần cùng dấu. **DARE**: xóa ngẫu nhiên phần lớn $\tau$ rồi nhân bù. **SLERP**: nội suy theo cung cầu. **Fisher merging**: trọng số theo độ quan trọng.
- **Model Stock**: đo góc giữa các vector việc rồi kéo trung bình về phía model gốc. Các vector càng lệch nhau, kéo càng mạnh. Chỉ cần hai bản fine-tune.
- **Trung bình Karcher, Multi-SLERP**: SLERP cho hơn hai model, tức trung bình đi theo mặt cong. **NearSwap**: chỉ trộn mạnh ở tham số mà hai model vốn gần nhau.
- Tìm tỉ lệ trộn tự động: gộp tiến hóa (Sakana). Công cụ: mergekit.

**Vì sao phải cùng gốc?** Đổi chỗ các nơ-ron ẩn không đổi hàm số, nên hai mạng huấn luyện riêng có thể **giống hệt về chức năng** mà trọng số lệch hẳn. Trung bình chúng là phá cả hai. **Git Re-Basin** tìm phép hoán vị khớp nơ-ron trước khi gộp.

```python
import numpy as np
rng = np.random.default_rng(0); d, h = 10, 64
W, V = rng.normal(size=(d, h)), rng.normal(size=(h, 1)) / h ** .5; X = rng.normal(size=(1000, d))
f = lambda W, V: np.maximum(X @ W, 0) @ V; err = lambda y: float(np.mean((y - f(W, V)) ** 2) / np.var(f(W, V)))
perm = rng.permutation(h); W2, V2 = W[:, perm] + .02 * rng.normal(size=(d, h)), V[perm]                    # same function, neurons shuffled
print(f"model 2 alone          error {err(f(W2, V2)):.4f}"); print(f"naive average          error {err(f((W + W2) / 2, (V + V2) / 2)):.4f}")
u = lambda A: A / np.linalg.norm(A, axis=0); match = (u(W).T @ u(W2)).argmax(1); W3, V3 = W2[:, match], V2[match]                                          # align neurons by cosine
print(f"average after matching error {err(f((W + W3) / 2, (V + V3) / 2)):.4f}")
```

::play ensemble::

::more Chọn tỉ lệ trộn dữ liệu sau khi train: OptiMer::

**Chọn tỉ lệ trộn dữ liệu sau khi train: OptiMer** ([Song 2026](https://arxiv.org/abs/2603.28858), giải Outstanding EMNLP). Pretrain tiếp với bao nhiêu phần tiếng Nhật, bao nhiêu phần toán? Thường phải chốt trước, sai thì mất hàng tuần tính toán. OptiMer train mỗi bộ dữ liệu một bản, lấy hiệu trọng số $\tau_i=\theta_i-\theta_0$, rồi tìm $\alpha_i$ trong $\theta_0+\sum_i\alpha_i\tau_i$ bằng tối ưu Bayes. Đổi mục tiêu thì tìm lại $\alpha$, không train lại. Công thức chính là task arithmetic; cái mới là dùng nó để trả lời câu hỏi về dữ liệu.

::end::

## Ensemble đầu ra

Bỏ phiếu, trung bình xác suất, hoặc xếp hạng rồi hợp nhất (**LLM-Blender**); **Mixture-of-Agents**: nhiều model trả lời, model tổng hợp đọc hết rồi viết lại. Lợi ích đến từ **lỗi khác nhau**, không phải từ số lượng:

```python
def vote(k, rho, acc=.7, n=40000):                                                       # rho: how often a model copies a shared mistake pattern
    shared = rng.random((n, 1)) < acc; own = rng.random((n, k)) < acc; copy = rng.random((n, k)) < rho
    return (np.where(copy, shared, own).mean(1) > .5).mean()
print("models   independent   half-shared errors   mostly shared")
for k in (1, 3, 5, 15): print(f"{k:6d}   {vote(k, 0):11.3f}   {vote(k, .5):18.3f}   {vote(k, .9):13.3f}")
```

Các LLM học từ web giống nhau và chưng cất lẫn nhau nên lỗi trùng nhiều: thêm model thứ 15 gần như vô ích.

## Định tuyến và xếp tầng

- **Xếp tầng** (FrugalGPT): model rẻ trả lời trước; nếu bộ kiểm tra thấy chưa ổn thì chuyển lên model đắt. Chi phí mỗi câu $c_1+q\,c_2$ với $q$ là tỉ lệ phải chuyển.
- **Định tuyến** (RouteLLM): đoán từ câu hỏi xem có cần model mạnh không, chỉ gọi một model.
- Ba mục tiêu khác nhau: trả giá theo lợi ích thêm, ngân sách từng câu, hoặc **ngân sách chung** ([2612.07500](https://arxiv.org/abs/2612.07500)). Chọn sai mục tiêu thì điểm đẹp mà hóa đơn vẫn vỡ.

**Tính tay:** $c_1=1$, $c_2=20$, chuyển 30% câu: $1+0{,}3\cdot20=7$, rẻ gần 3 lần so với luôn dùng model đắt. Nếu phải chuyển trên 95% thì xếp tầng **đắt hơn**.

> **Bẫy, lợi ích ảo:** chấm mỗi model 10 lần mỗi câu rồi chọn "model tốt nhất cho từng câu". Hai model **giống hệt nhau** cũng hiện lợi ích gần 9 điểm, chỉ do nhiễu ([Why LLM Routing Is Hard](https://arxiv.org/abs/2612.26120), 2026). Trong bài đó, không bộ định tuyến nào trong bốn bộ đọc văn bản thắng được việc chọn cố định một model trên 58 câu giữ lại.

```python
def fake_gain(trials, tasks=20000, p=.5):
    a, b = rng.binomial(trials, p, tasks) / trials, rng.binomial(trials, p, tasks) / trials        # two identical models
    pick = a >= b; fresh = rng.binomial(1, p, tasks)                                               # re-measure the "winner" on new runs
    return np.maximum(a, b).mean() - p, fresh.mean() - p
for t in (1, 10, 100): g, r = fake_gain(t); print(f"{t:3d} trials per task: apparent routing gain {100 * g:5.2f} points, on fresh runs {100 * r:5.2f}")
```

## Chọn cách nào?

1. Một model đủ tốt? Dừng ở đó. 2. Nhiều bản fine-tune cùng gốc: thử gộp, gần như miễn phí. 3. Lưu lượng lớn, đa số câu dễ: xếp tầng. 4. Việc hiếm mà quan trọng: ensemble các model **khác họ**. Luôn đo trên câu mới, chưa dùng để chọn.

```quiz
Q: Vì sao không trung bình trọng số hai mạng huấn luyện riêng từ đầu?
A: Nơ-ron của chúng có thứ tự khác nhau (đối xứng hoán vị), nên cộng từng ô là trộn những thứ không tương ứng.
Q: Ensemble có lợi nhờ điều gì?
A: Lỗi của các thành viên khác nhau; nếu lỗi trùng thì thêm model không giúp.
Q: Chi phí xếp tầng khi model rẻ giá 1, đắt giá 20, chuyển 30%?
A: 1 + 0,3·20 = 7 mỗi câu.
Q: Vì sao hai model giống hệt vẫn cho lợi ích định tuyến trên giấy?
A: Lấy giá trị lớn nhất của hai số đo nhiễu luôn lớn hơn trung bình; đo lại trên lần chạy mới thì mất.
```
