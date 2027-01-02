---
id: bandit
title: Bandit: thử cái mới hay dùng cái đang tốt?
part: 0
level: 2
minutes: 45
prereq: xac-suat
---
Bạn có ba prompt, chưa biết cái nào tốt. Mỗi lượt người dùng chỉ thử được một. Thử đều thì phí lượt vào prompt dở; chốt sớm thì dễ chốt nhầm. Đó là bài toán **multi-armed bandit** (máy đánh bạc nhiều cần): RL đơn giản nhất, không có trạng thái, chỉ có hành động và phần thưởng. Nó nằm bên dưới tìm kiếm cây (MCTS), A/B thích nghi, gợi ý, định tuyến model và chọn dữ liệu huấn luyện.

## Đo bằng hối tiếc

Cần $a$ có phần thưởng trung bình $\mu_a$, cần tốt nhất là $\mu^*$. **Hối tiếc** (regret) sau $T$ lượt là phần đã mất so với người biết trước đáp án:

$$R_T=\sum_{t=1}^{T}\left(\mu^*-\mu_{a_t}\right)$$

::math::
**Nghĩa.** Mỗi lượt $t$ bạn kéo cần $a_t$. Hiệu $\mu^*-\mu_{a_t}$ là phần thua thiệt so với kéo cần tốt nhất. Cộng mọi lượt lại là hối tiếc.

**Vì sao.** So với người biết đáp án thì công bằng hơn nhìn tổng thưởng: máy nào cũng tệ thì thưởng thấp không phải lỗi của bạn.

**Ví dụ.** Cần tốt nhất trả 0,6, bạn thử nhầm cần 0,5 trong 10 lượt đầu, rồi chơi đúng 90 lượt: hối tiếc $=10\cdot0{,}1+90\cdot0=1$. Nếu chơi nhầm cả 100 lượt: 10.
::endmath::

Chọn bừa: $R_T$ tăng **thẳng** theo $T$. Thuật toán tốt: tăng theo $\log T$, và không thuật toán "ổn định" nào làm tốt hơn bậc đó (cận dưới Lai–Robbins, 1985).

## Bốn chiến lược

| Chiến lược | Luật chọn | Nhận xét |
|---|---|---|
| Tham lam | cần có trung bình cao nhất | có thể kẹt mãi ở cần dở |
| **ε-greedy** | xác suất ε thì chọn bừa | dễ làm; ε cố định thì hối tiếc vẫn tăng thẳng |
| **UCB1** | $\hat\mu_a+\sqrt{\dfrac{2\ln t}{n_a}}$ | "lạc quan khi chưa chắc": ít thử thì được cộng nhiều |
| **Thompson** | rút $\tilde\mu_a$ từ phân phối hậu nghiệm, chọn cái lớn nhất | thường tốt nhất trong thực tế; hợp với phản hồi đến trễ |

::math::
**Nghĩa.** UCB1: $\hat\mu_a$ là thưởng trung bình đã thấy ở cần $a$, $n_a$ là số lần đã thử nó, $t$ là tổng số lượt. Căn bậc hai là **phần cộng vì còn mù mờ**.

**Vì sao.** Trung bình của $n$ lần thử lệch khoảng $1/\sqrt n$, nên thử càng nhiều, phần cộng càng nhỏ. $\ln t$ tăng rất chậm: nó bảo đảm cần bị bỏ quên lâu sẽ có ngày được thử lại.

**Ví dụ.** $t=100$. Cần A: trung bình 0,6, thử 80 lần, điểm $0{,}6+0{,}34=0{,}94$. Cần B: trung bình 0,5, thử 20 lần, điểm $0{,}5+0{,}68=1{,}18$. Lượt này thử B.
::endmath::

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

::math::
**Nghĩa.** Điểm của model $a$ cho câu hỏi $x$ = **phần thưởng dự đoán** + **phần cộng vì chưa biết rõ**. $A_a$ là cuốn sổ ghi các loại câu hỏi mà $a$ đã gặp; $\alpha$ chỉnh độ tò mò.

**Vì sao.** Đã gặp nhiều câu giống $x$ thì $A_a$ lớn theo hướng đó, nghịch đảo $A_a^{-1}$ nhỏ, phần cộng teo đi. Chưa gặp thì phần cộng lớn: đáng thử một lần cho biết.

**Ví dụ.** Một đặc trưng, $x=1$, $\alpha=1$. Model cũ đã thử 99 lần: $A=100$, điểm $0{,}6+\sqrt{1/100}=0{,}7$. Model mới chưa thử: $A=1$, điểm $0{,}4+1=1{,}4$. Chọn model mới để tìm hiểu.
::endmath::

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

::math::
**Nghĩa.** Mỗi dòng nhật ký có phần thưởng $r_i$, được nhân với tỉ số "bộ mới muốn chọn thế này bao nhiêu / bộ cũ đã chọn thế này bao nhiêu".

**Vì sao.** Nhật ký chứa quá nhiều lượt bộ cũ thích và quá ít lượt nó ít chọn. Nhân tỉ số là cân lại cho giống như bộ mới đã tạo ra nhật ký.

**Ví dụ.** Bộ cũ chọn model lớn 10%, bộ mới 50%. Trong 10 lượt: 1 lượt model lớn thưởng 1, trọng số 5; 9 lượt model nhỏ thưởng trung bình 0,6, trọng số $0{,}5/0{,}9$. Tổng $(5+3)/10=0{,}8$, đúng bằng $0{,}5\cdot1+0{,}5\cdot0{,}6$.
::endmath::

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

::more Thêm trạng thái: MDP, phương trình Bellman, Q-learning::

Bandit chỉ có một bước. Khi hành động hôm nay đổi hoàn cảnh ngày mai, ta có **MDP** (quá trình quyết định Markov): trạng thái $s$, hành động $a$, phần thưởng $r$, và hệ số chiết khấu $\gamma$ (phần thưởng đến muộn thì đáng giá ít hơn). Nếu không thấy hết trạng thái, chẳng hạn agent chỉ đọc được một phần kho code, thì gọi là **POMDP**.

**Giá trị** $V(s)$ là tổng phần thưởng mong đợi từ $s$ về sau nếu chơi tốt nhất. **Phương trình Bellman** nói: giá trị hôm nay = phần thưởng ngay + giá trị đã chiết khấu của chỗ sắp tới.

$$V(s)=\max_a\big[r+\gamma V(s')\big]$$

::math::
**Nghĩa.** Giá trị của chỗ đang đứng = chọn hành động tốt nhất ($\max_a$), tính phần thưởng ngay $r$ cộng giá trị của chỗ sẽ tới $s'$, bớt đi một chút vì phải chờ ($\gamma<1$).

**Vì sao.** Không cần xét cả con đường dài. Nếu đã biết giá trị của các ô kế bên thì chỉ cần nhìn một bước. Lặp đi lặp lại, giá trị lan ngược từ đích về.

**Ví dụ.** Ở ngã ba, $\gamma=0{,}9$. Rẽ trái: được 2 rồi hết, giá trị 2. Rẽ phải: chưa được gì nhưng tới chỗ đáng giá 3, giá trị $0+0{,}9\cdot3=2{,}7$. Chọn rẽ phải, $V=2{,}7$.
::endmath::

**Tính tay**, hành lang 6 ô, giải 1 điểm ở ô cuối, $\gamma=0{,}9$: ô sát giải đáng 1; ô trước đó $0{,}9$; rồi $0{,}81$; $0{,}73$; $0{,}66$. Không biết luật chơi thì dùng **Q-learning**: học $Q(s,a)$ bằng cách thử, mỗi lần kéo ước lượng về phía $r+\gamma\max Q(s',\cdot)$.

```python
S, gamma = 6, .9                                                              # a corridor of 6 cells, the prize is in the last one
step = lambda s, a: min(S - 1, max(0, s + (1 if a else -1)))               # a = 0: left, a = 1: right
reward = lambda s2: 1. if s2 == S - 1 else 0.
V = np.zeros(S)
for _ in range(50):                                                           # Bellman, when the rules are known
    V = np.array([0. if s == S - 1 else max(reward(step(s, a)) + gamma * V[step(s, a)] for a in (0, 1)) for s in range(S)])
print("value of each cell ", V.round(2))
rng = np.random.default_rng(0); Q = np.zeros((S, 2))                           # Q-learning: rules unknown, learn from tries
for _ in range(500):
    s = 0
    while s != S - 1:
        a = rng.integers(2) if rng.random() < .3 or Q[s, 0] == Q[s, 1] else int(Q[s].argmax())
        s2 = step(s, a); Q[s, a] += .5 * (reward(s2) + gamma * Q[s2].max() - Q[s, a]); s = s2
print("learned max Q      ", Q.max(1).round(2)); print("best action        ", ["left" if q[0] > q[1] else "right" for q in Q[:-1]])
assert np.allclose(V, Q.max(1), atol=.01)
```

| Họ | Học gì | Trong LLM |
|---|---|---|
| **Dựa trên giá trị** (Q-learning, DQN) | $Q(s,a)$, rồi chọn lớn nhất | ít dùng, vì có hàng chục nghìn token để chọn |
| **Dựa trên chính sách** (REINFORCE, GRPO) | thẳng xác suất chọn hành động | [[rl-suy-luan]] |
| **Actor–critic** (PPO) | cả hai: critic đoán $V$ để giảm nhiễu cho actor | [[can-chinh]] |

::end::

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
