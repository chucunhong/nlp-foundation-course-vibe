---
id: hoc-lien-tuc
title: Học liên tục, sửa và xóa tri thức, học lúc chạy
part: 5
level: 3
minutes: 35
prereq: peft
---
Model đóng băng từ ngày huấn luyện xong. Muốn nó biết thêm thì cập nhật cái gì, và làm sao để không quên cái cũ?

## Bốn chỗ có thể cập nhật

| Chỗ | Cách | Tốc độ | Rủi ro |
|---|---|---|---|
| **Ngữ cảnh** | prompt, RAG, bộ nhớ | tức thì | giới hạn độ dài |
| **Trạng thái ẩn** | test-time training, Titans | vài bước | khó kiểm soát |
| **Trọng số một phần** | LoRA, sửa tri thức | phút–giờ | hiệu ứng lan |
| **Toàn bộ trọng số** | pretrain tiếp, fine-tune | ngày | **quên thảm họa** |

Quy tắc: thử từ trên xuống. Đa số nhu cầu "cập nhật kiến thức" giải quyết được bằng ngữ cảnh.

## Quên thảm họa

Học việc B kéo trọng số rời khỏi vùng tốt cho việc A. Ba nhóm cách chống:

- **Ôn lại** (replay): trộn 5–20% dữ liệu cũ hoặc dữ liệu tự sinh. Đơn giản, nên thử đầu tiên.
- **Ràng buộc**: EWC phạt thay đổi ở tham số quan trọng, $\frac\lambda2\sum_iF_i(\theta_i-\theta_i^A)^2$ với $F$ là thông tin Fisher; hoặc chưng cất giữ đầu ra cũ.
- **Tách tham số**: mỗi việc một LoRA; chiếu gradient vuông góc với hướng cũ (O-LoRA).

::math::
**Nghĩa.** $\theta_i^A$ là trọng số sau khi học xong việc cũ A. $F_i$ là mức quan trọng của trọng số $i$ với việc A. Mỗi trọng số được buộc vào chỗ cũ bằng một **lò xo**, lò xo của trọng số quan trọng thì cứng.

**Vì sao.** Quên là do trọng số quan trọng bị kéo đi. Khóa hết thì không học được việc mới; phạt theo $F_i$ thì chỗ không quan trọng vẫn tự do. $F_i$ đo bằng độ nhạy: xê dịch chút mà loss của A đổi nhiều là quan trọng.

**Ví dụ.** $\lambda=2$, hai trọng số cùng dịch 0,5. Trọng số có $F=10$: phạt $10\cdot0{,}25=2{,}5$. Trọng số có $F=0{,}1$: phạt $0{,}025$. Model sẽ học việc mới bằng trọng số thứ hai.
::endmath::

```python
import numpy as np
rng = np.random.default_rng(0); d = 20
def task(dims, seed):
    r = np.random.default_rng(seed); w = np.zeros(d); w[dims] = r.normal(size=len(dims)) * 2; X = r.normal(size=(400, d)) * .1; X[:, dims] = r.normal(size=(400, len(dims)))
    return X, (X @ w > 0) * 1.
A, B = task(range(0, 12), 1), task(range(8, 20), 2); sig = lambda z: 1 / (1 + np.exp(-z)); acc = lambda w, T: ((sig(T[0] @ w) > .5) == T[1]).mean()
def train(w, X, y, pen=lambda w: 0, steps=2000, lr=.3):
    for _ in range(steps): w = w - lr * (X.T @ (sig(X @ w) - y) / len(y) + pen(w))
    return w
wA = train(np.zeros(d), *A); p = sig(A[0] @ wA); F = (A[0] ** 2 * (p * (1 - p))[:, None]).mean(0)                       # diagonal Fisher information
i = rng.choice(400, 60, replace=False)
runs = {"after A": wA, "then B only": train(wA, *B), "B + EWC": train(wA, *B, pen=lambda w: 5 * F * (w - wA)), "B + replay 60 old": train(wA, np.r_[B[0], A[0][i]], np.r_[B[1], A[1][i]])}
for k, w in runs.items(): print(f"{k:18s} task A {acc(w, A):.2f}   task B {acc(w, B):.2f}")
```

::play forget::

Học thẳng B làm A tụt. EWC giữ A tốt nhất nhưng B học kém đi; ôn 60 ví dụ cũ thì ngược lại. Không cách nào miễn phí: $\lambda$ (ở đây là 5) và số ví dụ ôn là **núm chỉnh** giữa nhớ cũ và học mới. Hãy đổi chúng rồi chạy lại. Nên so hai cách ở cùng một mức điểm B, đừng so một điểm lẻ.

## Sửa tri thức

ROME, MEMIT tìm lớp MLP chứa sự thật rồi cập nhật hạng 1. Chấm ba mặt: **đúng** (câu hỏi gốc), **tổng quát** (cách hỏi khác), **khu trú** (không đổi thứ khác). Điểm yếu: suy luận nhiều bước thường không theo kịp (sửa "thủ tướng nước X" nhưng "vợ thủ tướng nước X" vẫn cũ), và sửa hàng nghìn lần làm hỏng model. Với sản phẩm, RAG gần như luôn tốt hơn.

## Xóa tri thức (unlearning)

Vì quyền riêng tư, bản quyền, an toàn. Cách: tăng loss trên dữ liệu cần quên (dễ phá model), **NPO** (bản ổn định hơn dựa trên DPO), làm nhiễu biểu diễn (RMU). Đánh giá: TOFU, MUSE, WMDP. Cảnh báo: phần lớn chỉ **che** đi; fine-tune nhẹ, thậm chí lượng tử hóa, có thể làm kiến thức hiện lại. Chắc chắn nhất vẫn là huấn luyện lại không có dữ liệu đó.

::more Kiểm toán việc quên::

Cách tự nhiên là so đầu ra của model "đã quên" với model huấn luyện lại không có dữ liệu đó. Nhưng hai model huấn luyện lại **trên cùng dữ liệu** cũng khác nhau, nên kiểm định "có khác không" luôn báo động nhầm. [Đề xuất của Google](https://research.google/blog/new-framework-for-auditing-machine-unlearning/) (2026) là hỏi câu **tương đối**: model này gần bản huấn luyện lại hơn, hay gần bản gốc hơn?

::end::

## Học lúc chạy (test-time training)

Lớp **TTT** thay trạng thái ẩn bằng một model nhỏ được cập nhật bằng gradient **trong lúc đọc**. DeltaNet là trường hợp một bước ([[tuyen-tinh]]); **Titans** thêm bộ nhớ học theo mức "bất ngờ". Nhìn chung: attention tuyến tính, TTT và fine-tune là cùng một phổ, khác nhau ở **tần suất cập nhật**.

::more Ngủ để nhớ::

[Sleep framework](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/) (Google, 10/2026) chia đời model thành hai pha. *Thức*: nhận dữ liệu, giữ tạm trong ngữ cảnh và các khối nhớ cập nhật nhanh. *Ngủ*: mở thêm chuyên gia hạng thấp, **chưng cất** trí nhớ ngắn hạn vào đó, xóa phần tạm, rồi "mơ": tự sinh dữ liệu luyện tập, lọc theo gradient và học tiếp. Bốn kỹ thuật cũ (MoE, chưng cất, ôn lại, RL) được xếp thành một chu kỳ. Kết quả là do nhóm tác giả tự báo cáo.

::end::

::more Chiến lược tiến hóa: học mà không cần gradient::

**Evolution strategies (ES)**: thêm nhiễu Gauss vào trọng số để có $N$ bản hơi khác nhau, chấm điểm từng bản, rồi dịch trọng số về phía nhiễu nào cho điểm cao:

$$\theta_{t+1}=\theta_t+\frac{\alpha}{N}\sum_{i=1}^{N}Z_i\,\epsilon_i,\qquad Z_i=\text{điểm đã chuẩn hóa của bản }i$$

::math::
**Nghĩa.** Thử $N$ bản, mỗi bản lệch đi một chút ngẫu nhiên $\epsilon_i$. Bản nào điểm cao ($Z_i>0$) thì đi theo hướng lệch của nó, bản nào điểm thấp thì đi ngược lại.

**Vì sao.** Nếu lệch về một phía mà điểm hay tăng thì phía đó là lên dốc. Lấy trung bình nhiều lần thử là ước lượng được độ dốc mà không cần đạo hàm.

**Ví dụ.** $\theta=1$, hai bản: lệch $+0{,}1$ được $Z=+1$, lệch $-0{,}1$ được $Z=-1$. Với $\alpha=0{,}5$: $\theta=1+\frac{0{,}5}2(0{,}1+0{,}1)=1{,}05$, dịch về phía tốt hơn.
::endmath::

Chỉ cần chạy xuôi, không cần lan truyền ngược, và điểm thưởng có thể là bất cứ thứ gì đo được. Giá phải trả: gradient ước lượng rất nhiễu. Ý này được [OpenAI](https://arxiv.org/abs/1703.03864) thử cho RL năm 2017, và từ 2025 được dùng lại cho cả LLM.

**Phục vụ theo quần thể** ([BAIR](https://bair.berkeley.edu/blog/2026/12/21/population-serving/), 12/2026) đặt ES vào lúc triển khai: mỗi nhóm người dùng gặp một bản hơi khác, phản hồi của họ là điểm, định kỳ gộp lại. Khác GRPO, mỗi câu hỏi chỉ cần **một** câu trả lời. Theo nhóm tác giả, model vẫn học được khi nhiều lời chấm bị lật sai, nhưng quên nhiều (tới 29 điểm ở một benchmark); kéo trọng số 0,5% về bản gốc sau mỗi lần gộp chặn được phần lớn. Đây mới là thí nghiệm mô phỏng, chưa phải hệ thống thật.

::play es::

```python
import numpy as np
rng = np.random.default_rng(0); D, N, B = 20, 40, 60; goal = rng.normal(size=D)                    # a tiny "deployed model": 20 weights, 3 candidate answers per request
def serve(w, g, flip, n=B):
    X = g.normal(size=(n, 3, D)); s = X @ w; p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    a = (p.cumsum(1) > g.random((n, 1))).argmax(1)                                               # sampled decoding, every request answered once
    ok = a == (X @ goal).argmax(1); return np.where(g.random(n) < flip, ~ok, ok).mean()             # thumbs up or down, sometimes wrong
def run(flip, rounds=100, sigma=.1, lr=.12):
    g = np.random.default_rng(1); w = np.zeros(D)
    for _ in range(rounds):
        eps = g.normal(size=(N, D)); r = np.array([serve(w + sigma * e, g, flip) for e in eps])   # N user groups, N slightly different models, N different streams
        w = w + lr * ((r - r.mean()) / (r.std() + 1e-9)) @ eps / N                                       # merge: noise weighted by z-scored reward; no backpropagation anywhere
    return serve(w, np.random.default_rng(9), 0, 20000)
print(f"before: {serve(np.zeros(D), np.random.default_rng(9), 0, 20000):.2f} correct")
for f in (0, .2, .4): print(f"after 100 merges, {f:.0%} of the verdicts flipped: {run(f):.2f}")
```

Lời chấm sai ngẫu nhiên chỉ làm học chậm đi. Lời chấm sai **có hệ thống** (người dùng thích được nịnh) thì khác: ES sẽ học đúng thứ đó.

::end::

## Pretrain tiếp cho miền hoặc ngôn ngữ mới

1. Trộn dữ liệu mới với một phần dữ liệu chung. 2. Tốc độ học nhỏ, khởi động lại chậm. 3. Đo cả năng lực cũ. 4. Làm từ bản **base**, sau đó SFT/RL lại; hoặc chuyển phần "chat" bằng phép cộng vector trọng số ([[peft]]).

```quiz
Q: Ba nhóm cách chống quên thảm họa?
A: Ôn lại dữ liệu cũ, ràng buộc thay đổi trọng số (EWC, chưng cất), tách tham số cho từng việc.
Q: Đánh giá sửa tri thức theo ba mặt nào?
A: Đúng câu gốc, tổng quát sang cách hỏi khác, và khu trú: không làm đổi kiến thức không liên quan.
Q: Vì sao unlearning khó tin cậy?
A: Nhiều phương pháp chỉ che kiến thức; fine-tune nhẹ hoặc thay đổi nhỏ có thể làm nó hiện lại.
```
