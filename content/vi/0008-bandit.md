---
id: bandit
title: Bandit: thử cái mới hay dùng cái đang tốt?
part: 0
level: 2
minutes: 40
prereq: xac-suat
---
Bạn có ba prompt, chưa biết cái nào tốt. Mỗi lượt người dùng chỉ thử được một. Thử đều thì phí lượt vào prompt dở; chốt sớm thì dễ chốt nhầm. Đó là bài toán **multi-armed bandit** (máy đánh bạc nhiều cần): RL đơn giản nhất, không có trạng thái, chỉ có hành động và phần thưởng. Nó nằm bên dưới tìm kiếm cây (MCTS), A/B thích nghi, gợi ý, định tuyến model và chọn dữ liệu huấn luyện.

## Đo bằng hối tiếc

Cần $a$ có phần thưởng trung bình $\mu_a$, cần tốt nhất là $\mu^*$. **Hối tiếc** (regret) sau $T$ lượt là phần đã mất so với người biết trước đáp án:

$$R_T=\sum_{t=1}^{T}\left(\mu^*-\mu_{a_t}\right)$$

Chọn bừa: $R_T$ tăng **thẳng** theo $T$. Thuật toán tốt: tăng theo $\log T$, và không thuật toán "ổn định" nào làm tốt hơn bậc đó (cận dưới Lai–Robbins, 1985).

## Bốn chiến lược

| Chiến lược | Luật chọn | Nhận xét |
|---|---|---|
| Tham lam | cần có trung bình cao nhất | có thể kẹt mãi ở cần dở |
| **ε-greedy** | xác suất ε thì chọn bừa | dễ làm; ε cố định thì hối tiếc vẫn tăng thẳng |
| **UCB1** | $\hat\mu_a+\sqrt{\dfrac{2\ln t}{n_a}}$ | "lạc quan khi chưa chắc": ít thử thì được cộng nhiều |
| **Thompson** | rút $\tilde\mu_a$ từ phân phối hậu nghiệm, chọn cái lớn nhất | thường tốt nhất trong thực tế; hợp với phản hồi đến trễ |

**Tính tay UCB1** ở lượt $t=100$. Cần A: thử 80 lần, trung bình 0,60. Cần B: thử 20 lần, trung bình 0,50. $\ln 100=4{,}605$. Phần cộng của A là $\sqrt{9{,}21/80}=0{,}34$, của B là $\sqrt{9{,}21/20}=0{,}68$. Điểm: A 0,94; B **1,18**. Chọn B, dù trung bình thấp hơn, vì ta biết quá ít về nó.

**Thompson với đúng/sai**: mỗi cần giữ một phân phối Beta. Bắt đầu Beta(1, 1); thành công thì $\alpha$ tăng 1, thất bại thì $\beta$ tăng 1 ([[xac-suat]]). Cần chưa chắc có phân phối rộng nên thỉnh thoảng rút được số cao và được thử lại; cần chắc chắn dở thì gần như không bao giờ.

```python
import numpy as np
mu = np.array([.50, .55, .62]); T, runs = 5000, 200           # three prompts with hidden success rates; 200 runs side by side
def play(rule, seed=0):
    rng = np.random.default_rng(seed); s = (rng.random((runs, 3)) < mu).astype(float); n = np.ones((runs, 3)); row = np.arange(runs)   # try every arm once
    regret = np.zeros((T, runs))
    for t in range(T):
        if rule == "UCB1": score = s / n + np.sqrt(2 * np.log(t + 3) / n)
        elif rule == "Thompson": score = rng.beta(1 + s, 1 + n - s)
        else: score = s / n + 1e-9 * rng.random((runs, 3))
        a = score.argmax(1)
        if rule == "eps 0.1": a = np.where(rng.random(runs) < .1, rng.integers(0, 3, runs), a)
        s[row, a] += rng.random(runs) < mu[a]; n[row, a] += 1; regret[t] = mu.max() - mu[a]
    return regret.cumsum(0)
for rule in ("greedy", "eps 0.1", "UCB1", "Thompson"):
    R = play(rule); print(f"{rule:9s} regret after 500: {R[499].mean():6.1f}   after 5000: {R[-1].mean():6.1f}   worst run: {R[-1].max():6.1f}")
print("random choice after 5000:", round(T * (mu.max() - mu.mean()), 1))
```

Để ý ba điều. Tham lam chỉ khá hơn chọn bừa đôi chút, và **lần tệ nhất** rất tệ: nó kẹt. UCB1 có bảo đảm lý thuyết nhưng thử nhiều khi các cần sát nhau, nên trong 5000 lượt đầu còn thua ε-greedy; bảo đảm của nó là chuyện về lâu dài. Thompson thắng ở đây mà không có tham số nào phải chỉnh.

::play bandit::

## Bandit có ngữ cảnh: định tuyến model

Câu dễ thì model nhỏ đủ, câu khó mới cần model lớn. Cần nào tốt **tùy vào câu hỏi** $x$. **LinUCB** (2010, ban đầu cho gợi ý tin tức) giả sử phần thưởng tuyến tính theo $x$, mỗi cần giữ một hồi quy ridge và cộng phần thưởng cho sự không chắc:

$$\text{điểm}_a=\hat\theta_a^\top x+\alpha\sqrt{x^\top A_a^{-1}x},\qquad A_a=I+\sum x x^\top$$

Căn bậc hai lớn khi $x$ khác những gì cần $a$ đã thấy. Đây là cách tự học một **bộ định tuyến** ([[chon-model]]) ngay khi đang phục vụ, chỉ cần tín hiệu tốt/xấu cho model *đã được chọn*.

```python
rng = np.random.default_rng(0)
cost = np.array([.02, .30])                                                    # small model, large model (in reward units)
p_ok = lambda a, hard: (.95 - .85 * hard) if a == 0 else (.97 - .15 * hard)      # the small model collapses on hard questions
def route(policy, T=6000):
    A = [np.eye(2) for _ in range(2)]; b = [np.zeros(2) for _ in range(2)]; tot = 0; big = []
    for t in range(T):
        hard = rng.random(); x = np.array([1., hard])
        if policy == "LinUCB":
            sc = [np.linalg.solve(A[a], b[a]) @ x + .5 * np.sqrt(x @ np.linalg.solve(A[a], x)) for a in range(2)]; a = int(np.argmax(sc))
        elif policy == "oracle": a = int(np.argmax([p_ok(k, hard) - cost[k] for k in range(2)]))
        else: a = policy
        r = float(rng.random() < p_ok(a, hard)) - cost[a]; tot += r; A[a] += np.outer(x, x); b[a] += r * x; big.append((hard, a))
    late = np.array(big[T // 2:]); return tot / T, late[late[:, 0] < .3, 1].mean(), late[late[:, 0] > .7, 1].mean()
for name, pol in (("always small", 0), ("always large", 1), ("LinUCB", "LinUCB"), ("oracle", "oracle")):
    m, easy, hard = route(pol); print(f"{name:13s} reward per question {m:.3f}   sent to large: easy {easy:4.0%}, hard {hard:4.0%}")
```

## Học từ nhật ký cũ: đánh giá ngoài chính sách

Bạn có nhật ký của bộ định tuyến cũ, muốn biết bộ mới tốt ra sao **mà chưa chạy**. Lấy trung bình phần thưởng ở những lượt hai bên chọn giống nhau thì bị lệch, vì bộ cũ không chọn ngẫu nhiên đều. **Trọng số nghịch xác suất** (IPS) sửa điều đó:

$$\hat V(\pi)=\frac1n\sum_i \frac{\pi(a_i|x_i)}{\pi_0(a_i|x_i)}\,r_i$$

Lượt nào bộ cũ hiếm khi chọn thì được tính nặng hơn. Đúng về trung bình, nhưng phương sai lớn khi $\pi_0$ nhỏ. **SNIPS** chia cho tổng trọng số; **doubly robust** kết hợp với một model đoán phần thưởng. Điều kiện bắt buộc: lúc ghi nhật ký phải có ngẫu nhiên và **phải lưu xác suất đã dùng**.

```python
rng = np.random.default_rng(1); n = 20000
hard = rng.random(n); p0_big = .1 + .8 * hard                                   # the logging router prefers the large model for hard questions
a = (rng.random(n) < p0_big).astype(int); prob = np.where(a == 1, p0_big, 1 - p0_big)
r = (rng.random(n) < np.where(a == 0, p_ok(0, hard), p_ok(1, hard))).astype(float)
truth = p_ok(1, hard).mean(); naive = r[a == 1].mean(); w = (a == 1) / prob      # new policy: always use the large model
print(f"true accuracy of 'always large' {truth:.3f} | naive average {naive:.3f} | IPS {(w * r).mean():.3f} | SNIPS {(w * r).sum() / w.sum():.3f}")
```

Trung bình thô thấp hơn sự thật: model lớn bị giao toàn câu khó. Đây cũng là bẫy khi so hai model bằng nhật ký sản phẩm.

## Gặp lại ở đâu

| Nơi | Cần gạt | Phần thưởng |
|---|---|---|
| **MCTS** (UCT, 2006) | nhánh kế tiếp | thắng/thua; mỗi nút là một UCB |
| Dừng sớm khi dò siêu tham số (successive halving, Hyperband) | cấu hình | điểm sau ít bước; bỏ nửa kém |
| Chọn prompt (APE, OPRO dùng dạng tương tự) | prompt | điểm trên tập nhỏ |
| Xếp hạng trực tuyến ([[do-do-truy-hoi]]) | thứ tự kết quả | cú nhấp |
| RLHF, GRPO ([[rl-suy-luan]]) | cả câu trả lời | điểm; "bandit có ngữ cảnh" nếu coi câu là một hành động |

**A/B hay bandit?** A/B chia đều nên ước lượng hiệu số rõ ràng, dễ giải thích. Bandit mất ít hơn trong lúc thử nhưng cần dở có ít dữ liệu, nên khoảng tin cậy của nó rộng và ước lượng bị lệch. Quyết định lâu dài, cần con số thuyết phục: A/B. Nhiều phương án, đời ngắn: bandit.

> **Bẫy:** phần thưởng trôi theo thời gian (model được cập nhật, mùa vụ). Bandit chuẩn tin quá nhiều vào quá khứ; dùng cửa sổ trượt hoặc giảm dần trọng số dữ liệu cũ.

Đọc thêm: [Lilian Weng, The Multi-Armed Bandit Problem](https://lilianweng.github.io/posts/2018-01-23-multi-armed-bandit/).

```quiz
Q: Vì sao tham lam thuần túy có thể thất bại mãi mãi?
A: Nếu cần tốt nhất xui xẻo vài lượt đầu, trung bình của nó thấp và nó không bao giờ được thử lại để sửa ước lượng.
Q: Trong UCB1, cần ít được thử được ưu tiên nhờ đâu?
A: Nhờ số hạng căn (2 ln t / n): n nhỏ thì phần cộng lớn. Nó giảm dần khi cần được thử nhiều hơn.
Q: Muốn dùng IPS sau này, hệ thống phải ghi lại gì?
A: Ngữ cảnh, hành động đã chọn, phần thưởng, và xác suất hệ thống cũ chọn hành động đó; và mọi hành động cần đánh giá phải có xác suất lớn hơn 0.
Q: Khi nào nên dùng A/B thay vì bandit?
A: Khi cần ước lượng hiệu số đáng tin và dễ giải thích cho một quyết định lâu dài.
```
