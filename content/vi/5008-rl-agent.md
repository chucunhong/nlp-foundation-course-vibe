---
id: rl-agent
title: RL cho agent: môi trường, rubric và bài toán gán công
part: 5
level: 3
minutes: 40
prereq: rl-suy-luan agent
---
RL cho toán là một lượt: hỏi, nghĩ, trả lời, chấm. Agent thì làm hàng chục bước, mỗi bước nhìn thấy thứ mới. Đây là chỗ phần lớn công sức huấn luyện 2025–2026 đổ vào.

## Khác gì RL cho suy luận?

| | RL suy luận | RL agent |
|---|---|---|
| Số lượt | 1 | 10–1000 |
| Môi trường | không có | trình duyệt, repo code, công cụ, người dùng giả |
| Quan sát | đủ | **một phần** (POMDP) |
| Phần thưởng | đáp án đúng | cuối nhiệm vụ, **thưa** |
| Nút cổ chai | GPU sinh chữ | cả môi trường và GPU |

## Gán công: bước nào đáng khen?

- **Lợi ích có chiết khấu** $G_t=\sum_{k\ge0}\gamma^kr_{t+k}$ và **GAE**: $\hat A_t=\sum_l(\gamma\lambda)^l\delta_{t+l}$, $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$.
- Rẽ nhánh từ giữa chặng, so kết quả các nhánh (kiểu cây).
- Thưởng theo mốc trung gian; coi chừng agent chỉ kiếm mốc.

::math::
**Nghĩa.** $V(s)$ là dự đoán "từ đây sẽ được bao nhiêu". $\delta_t$ là **độ ngạc nhiên** của một bước: thưởng nhận được cộng dự đoán mới, trừ dự đoán cũ. $\hat A_t$ cộng các ngạc nhiên về sau, càng xa càng nhẹ: hành động này tốt hơn mong đợi bao nhiêu.

**Vì sao.** $\lambda=0$ chỉ tin bước kế tiếp: ít nhiễu, nhưng sai nếu $V$ dở. $\lambda=1$ tin toàn bộ kết quả thật: không lệch, nhưng nhiễu lớn vì gộp may rủi của mọi bước sau. $\lambda$ ở giữa là thỏa hiệp.

**Ví dụ.** Ba bước, thưởng 0, 0, 1; dự đoán 0,5; 0,4; 0,8; $\gamma=1$. Ngạc nhiên: $-0{,}1$; $0{,}4$; $0{,}2$. Bước đầu với $\lambda=0{,}5$: $-0{,}1+0{,}2+0{,}05=0{,}15$. $\lambda=0$: $-0{,}1$. $\lambda=1$: $0{,}5$, đúng bằng kết quả 1 trừ dự đoán 0,5.
::endmath::

**Tính tay:** $\gamma=\lambda=1$, $V=(0.5,0.8,0.2)$, thưởng cuối 0. $\delta=(0.3,-0.6,-0.2)$. Bước 2 bị phạt nặng nhất: chỗ cơ hội tụt từ 0,8 xuống 0,2.

```python
import numpy as np
V = np.array([.5, .8, .2, 0.]); r = np.array([0., 0., 0.]); delta = r + V[1:] - V[:-1]; print("TD errors by hand:", delta.round(2))
rng = np.random.default_rng(0); T = 6                                          # corridor: at each of T steps choose the good tool (1) or not (0)
def rollout(th): a = (rng.random(T) < 1 / (1 + np.exp(-th))).astype(float); return a, float(a.sum() >= T - 1)      # sparse reward, only at the end
def train(credit, steps=1500, lr=.5, batch=16):
    th = np.full(T, -.5)
    for _ in range(steps):
        A, R = map(np.array, zip(*[rollout(th) for _ in range(batch)])); p = 1 / (1 + np.exp(-th))
        adv = (R - R.mean())[:, None] * np.ones((1, T)) if credit == "whole trajectory" else (A - p) * .2 + (R - R.mean())[:, None]      # small dense hint per step
        th = th + lr * ((A - p) * adv).mean(0)
    return np.mean([rollout(th)[1] for _ in range(500)])
print("start success", np.mean([rollout(np.full(T, -.5))[1] for _ in range(2000)]).round(3))
for s in (100, 400): print(f"{s} updates:", {c: round(float(train(c, s)), 2) for c in ("whole trajectory", "with step rewards")})
```

::play gae::

## Phần thưởng đến từ đâu?

1. **Kiểm bằng máy**: test qua, trạng thái cơ sở dữ liệu đúng, đáp án khớp.
2. **Rubric**: danh sách tiêu chí cho từng câu hỏi, LLM chấm từng mục. Mở rộng RL sang việc không có đáp án duy nhất (viết, y tế, nghiên cứu).
3. **Reward model sinh lời giải thích**, giám khảo dạng agent.
4. **So cặp** giữa các lượt chạy.

> **Bẫy lừa thưởng:** agent sửa file test, in thẳng đáp án mong đợi, bắt mọi ngoại lệ. Phòng: giấu test, khóa file, chạy thêm test chưa từng thấy, đọc ngẫu nhiên các lượt điểm cao.

**Rubric thành thưởng** (Rubrics as Rewards, [2507.17746](https://arxiv.org/abs/2507.17746)): mỗi câu hỏi có danh sách tiêu chí $c_i$ kèm trọng số $w_i$. Hai cách gộp:

- *Tường minh*: chấm từng tiêu chí rồi tính $\sum w_ic_i/\sum w_i$. Dễ kiểm tra, dễ biết sai ở đâu, nhưng trọng số phải chỉnh.
- *Ngầm*: đưa cả danh sách cho giám khảo và lấy một điểm chung. Linh hoạt, nhưng khó soi.

RL sẽ tìm ra tiêu chí rẻ nhất để ăn điểm. Vì vậy cần **tiêu chí phạt** cho lỗi nặng ("bịa nguồn: 0 điểm toàn bài"), và rubric phải đổi theo model: tiêu chí nào mọi mẫu đều đạt thì không còn dạy gì.

::more Dự đoán môi trường: tín hiệu dày miễn phí::

RL cho agent thường **vứt** chữ do công cụ trả về: che khỏi loss. Nhưng đó là phần nhiều thông tin nhất: *lệnh này gây ra kết quả gì*. **ECHO** ([2605.24517](https://arxiv.org/abs/2605.24517), 2026) giữ lại, thêm một loss dự đoán token kế tiếp trên phần đó:

$$\mathcal L=\mathcal L_{\text{RL}}(\text{token hành động})+\lambda\,\mathcal L_{\text{CE}}(\text{token quan sát}),\qquad \lambda\in[0{,}01;\,0{,}05]$$

::math::
**Nghĩa.** Loss tổng = học **làm** (RL trên hành động) + một chút học **đoán hậu quả** (dự đoán chữ môi trường trả về). $\lambda$ là trọng lượng của phần thứ hai.

**Vì sao.** Ai đoán được hậu quả thì chọn hành động tốt hơn. $\lambda$ phải nhỏ vì phần này chỉ là bài phụ, mục tiêu chính vẫn là làm xong việc.

**Ví dụ.** Phần RL là 0,5, phần dự đoán là 2, $\lambda=0{,}02$: tổng $0{,}5+0{,}04=0{,}54$. Bài phụ chỉ góp khoảng 7%.
::endmath::

Agent trở thành cả người làm lẫn **mô hình thế giới** của môi trường. Gần như không tốn thêm: xác suất của các token đó đã được tính trong lượt đi. Nhìn cách khác, đây là RL trong đó token quan sát có lợi thế cố định bằng $\lambda$. Lượt **thất bại** vẫn dạy được, vì môi trường vẫn trả lời.

```python
import numpy as np
rng = np.random.default_rng(0); act = rng.random(900) < .15; logp = np.where(act, rng.normal(-.4, .2, 900), rng.normal(-1.6, .8, 900)).clip(max=-.001)   # one rollout: 15% action tokens, the rest is tool output
def losses(adv, lam):
    rl = -(adv * logp[act]).mean(); wm = -logp[~act].mean()                      # normalised separately
    naive = -(np.where(act, adv, lam) * logp).mean(); return rl + 0., lam * wm, naive
for adv in (1., 0.):
    rl, wm, naive = losses(adv, .03); print(f"advantage {adv:+.0f}: RL part {rl:.3f}, world-model part {wm:.3f}, one shared average {naive:.3f}")
print("share of tokens that carry a signal: RL only", f"{act.mean():.0%},", "with world modelling 100%")
```

Phải chuẩn hóa hai phần **riêng**: token quan sát đông gấp nhiều lần nên lấy trung bình chung sẽ pha loãng phần RL. Theo tác giả, ECHO tăng gấp đôi tỉ lệ đạt trên Terminal-Bench 2.0 so với GRPO với các model Qwen3 họ thử. Giới hạn: khi đầu ra công cụ **học thuộc được** (trang web, tài liệu), model quá khớp chỉ sau một lượt dữ liệu. Chỉ nên áp dụng cho công cụ có quy luật, như chạy code.

::end::

## Môi trường là dữ liệu mới

Một môi trường = **nhiệm vụ + trạng thái khởi đầu + công cụ + bộ chấm**, cô lập trong container, đặt lại được. Nguồn: kho code thật kèm test (SWE-Gym, SWE-smith), web dựng sẵn (WebArena), nhiệm vụ do LLM sinh, người dùng giả (τ-bench). Chọn độ khó sao cho tỉ lệ thành công ở khoảng giữa: 0% hoặc 100% đều không dạy gì ([[rl-suy-luan]]).

::more Mô phỏng cả công cụ tìm kiếm::

Agent nghiên cứu sâu có thể tìm hơn 100 lần cho một câu hỏi, nên huấn luyện trên web thật tốn tiền và chờ lâu. [DR Tulu 2](https://allenai.org/blog/dr-tulu2) (Ai2, 12/2026) gom sẵn trang web vào kho cục bộ rồi tìm bằng BM25: phí tìm kiếm còn khoảng 17,5 USD thay vì 4.548 USD, mỗi lượt chờ 0,8 giây thay vì 186 giây. Hai chi tiết đáng nhớ: phải trộn cả trang **nhiễu**, vì kho chỉ có trang đúng thì quá dễ; và bộ tìm kiếm **yếu hơn** lại dạy agent biết đặt câu truy vấn tốt hơn. Nhóm tác giả báo cáo không thấy điểm giảm khi chuyển ra web thật.

::end::

## Hệ thống

- **Bất đồng bộ**: máy sinh và máy học tách riêng; mẫu hơi cũ, phải sửa bằng tỉ số quan trọng và giới hạn độ trễ.
- **Che token công cụ**: chỉ tính loss trên token do model viết, không trên kết quả công cụ.
- **Token phải khớp tuyệt đối** giữa lúc sinh và lúc học: tách token lại từ chuỗi chữ có thể ra id khác và làm hỏng gradient.
- Khung: verl, OpenRLHF, SkyRL, slime, prime-rl, TRL.

::more Vì sao không bắt mọi máy đợi nhau?::

Các bài làm của agent dài ngắn rất khác nhau: cái xong trong mười giây, cái chạy cả chục phút. Nếu cả lô phải xong mới được học, mọi máy ngồi chờ bài **chậm nhất**. Cách bất đồng bộ: chỗ nào xong thì bắt đầu bài mới ngay, và máy học lấy những bài đã xong.

```python
import heapq, random
def rollouts(slots=64, batch=64, learn=20, steps=60, wait=True, seed=0):                    # minutes-long episodes with a long tail; one learning step takes 20 seconds
    r = random.Random(seed); length = lambda: r.lognormvariate(4, 1); now = busy = 0.; version = 0; lag = []
    if wait:                                                                                # everyone waits for the slowest episode, then for the learner
        for _ in range(steps):
            d = [length() for _ in range(slots)]; now += max(d) + learn; busy += sum(d)
        return steps * batch / now * 60, busy / (now * slots), 0.
    run = [(length(), 0) for _ in range(slots)]; heapq.heapify(run); ready = []; free = 0.  # a finished slot starts a new episode at once
    while version < steps:
        now, born = heapq.heappop(run); d = length(); heapq.heappush(run, (now + d, version)); ready.append(born)
        if len(ready) >= batch and now >= free:
            lag += [version - b for b in ready[:batch]]; ready = ready[batch:]; version += 1; free = now + learn
    return steps * batch / now * 60, 1., sum(lag) / len(lag)
for name, w in (("wait for everyone", True), ("never wait", False)):
    a, b, c = rollouts(wait=w); print(f"{name:18s} {a:4.0f} episodes a minute, generation machines busy {b:4.0%}, episodes are {c:.1f} model versions old")
```

Nhanh hơn nhiều, cái giá là bài làm do model **cũ hơn** viết ra. Ở đây trung bình chỉ cũ một phiên bản; máy học càng nhanh thì bài càng cũ. Có ba cách giữ cho nó không hại: bỏ bài quá cũ, giới hạn độ dài hàng đợi, hoặc sửa bằng tỉ số quan trọng ([[rl-suy-luan]]). Một điểm dễ bỏ sót: **bài ngắn xong trước**, nên những lô đầu tiên nghiêng về bài ngắn. [Bài khảo sát của Hugging Face](https://huggingface.co/blog/async-rl-training-landscape) so 16 thư viện mã nguồn mở, và gần như tất cả đi tới cùng thiết kế này.

::end::

::more Máy sinh và máy học không cùng một model::

Bài làm được sinh bằng vLLM (có thể 8 bit), gradient tính bằng PyTorch 16 bit. Trọng số như nhau nhưng xác suất từng token lệch chút ít, nên RL *tưởng* là on-policy lại hóa ra off-policy, và có thể sụp. **TIS** (truncated importance sampling, 2025) nhân gradient với tỉ số đã chặn trên:

$$w=\min\!\left(\frac{\pi_{\text{học}}(y)}{\pi_{\text{sinh}}(y)},\ \rho\right)$$

::math::
**Nghĩa.** Token do máy sinh viết ra, nhưng máy học mới là người cần học. Tỉ số hai xác suất là hệ số bù cho sự khác nhau đó; $\min$ với $\rho$ là đặt trần.

**Vì sao.** Token mà máy học coi là dễ gặp hơn máy sinh nghĩ thì bị lấy mẫu quá ít, nên tính nặng hơn. Đặt trần vì một tỉ số khổng lồ sẽ khiến cả lô học theo đúng một token.

**Ví dụ.** $\rho=2$. Máy học 0,30, máy sinh 0,20: $w=1{,}5$. Máy học 0,30, máy sinh 0,01: tỉ số 30, bị chặn còn 2.
::endmath::

Chặn một phía: tỉ số lớn bị cắt để một token không lấn át cả batch, tỉ số nhỏ để nguyên. Khác phép cắt của PPO ([[rl-suy-luan]]), vốn đo model *mới* so với model *cũ*; TIS đo hai **bộ máy**.

```python
import numpy as np
rng = np.random.default_rng(0); sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum(); V = 200
z = rng.normal(0, 1.5, V); p = sm(z); r = (rng.random(V) < .3).astype(float); A = r - p @ r             # learner's policy, reward and advantage of each possible token
true = p * A - p * (p @ A)                                                                         # exact policy gradient
def quality(mismatch, rho, trials=300, batch=256):
    err = []
    for k in range(trials):
        g = np.random.default_rng(k); q = sm(z + mismatch * g.normal(size=V)); y = g.choice(V, batch, p=q)   # the sampling engine has slightly different logits
        w = np.ones(batch) if rho is None else np.minimum(p[y] / q[y], rho); c = np.bincount(y, w * A[y] / batch, V)
        err.append(np.linalg.norm(c - p * c.sum() - true) / np.linalg.norm(true))
    return np.mean(err)
print("relative error of the gradient estimate, by engine mismatch (std of the logit difference)")
for m in (0., .1, .5, 1.): print(f"mismatch {m}:  no correction {quality(m, None):.2f}   full ratio {quality(m, 1e9):.2f}   TIS, rho = 2 {quality(m, 2.):.2f}")
```

Không lệch thì cả ba cột như nhau. Lệch càng lớn, bỏ mặc càng sai; dùng tỉ số đầy đủ thì đúng về trung bình nhưng nhiễu; chặn trên chịu lệch một chút để bớt nhiễu và cho sai số nhỏ nhất.

::end::

::more Che theo tỉ số hay theo hiệu?::

Cách khác là bỏ hẳn các token lệch nhiều. IcePop bỏ khi *tỉ số* $\pi_{\text{học}}/\pi_{\text{sinh}}$ ra khỏi một khoảng; IPO của [prime-rl](https://www.primeintellect.ai/blog/prime-rl-0-10-verifiers-0-4) (10/2026) bỏ khi *hiệu* $|\pi_{\text{học}}-\pi_{\text{sinh}}|>\epsilon$. Khác nhau ở đâu:

| Token | Tỉ số | Hiệu | Nhận xét |
|---|---|---|---|
| 0,01 → 0,06 | 6 lần: bị bỏ | 0,05: giữ | token hiếm, thật ra gần như không đổi |
| 0,90 → 0,20 | 0,22 lần: giữ | 0,70: bị bỏ | model đã đổi ý hẳn |

Trong một thí nghiệm cố ý khắc nghiệt của họ (mẫu cũ tới 64 bước), IcePop sụp còn IPO chạy tiếp; ở cấu hình thường thì IcePop vẫn ổn. Đừng nhầm với **IPO** của căn chỉnh sở thích ([[can-chinh]]): trùng tên, khác hẳn.

::end::

## Môi trường gồm ba mảnh rời

Trước đây mỗi môi trường RL là một khối: đề bài, vòng lặp agent và hộp cát dính vào nhau. Đổi agent là viết lại hết. [verifiers v1](https://www.primeintellect.ai/blog/verifiers-v1) (Prime Intellect, 2026) tách làm ba:

| Mảnh | Trả lời câu hỏi | Ví dụ |
|---|---|---|
| **Taskset** | làm việc gì, chấm thế nào? | đề, công cụ, bộ chấm |
| **Harness** | ai làm, theo vòng lặp nào? | vòng ReAct, Codex, agent của bạn |
| **Runtime** | chạy ở đâu? | tiến trình con, Docker, hộp cát từ xa |

Mười bộ đề và năm harness cho 50 tổ hợp mà chỉ phải viết 15 mảnh. Mẹo để ghép được với agent bất kỳ: đặt một **máy chủ đứng giữa** agent và model. Agent tưởng đang gọi API bình thường; máy chủ này dịch qua lại giữa các kiểu API, ghi đúng từng token cùng xác suất để train, và có thể chặn mẹo gian lận.

::more Harness adapter: LoRA học cách dùng một harness::

Cùng một model, đổi harness là đổi điểm, vì prompt, công cụ và vòng lặp khác nhau. [Harness adapter](https://huggingface.co/blog/harness-adapters-for-all) (Hugging Face, 11–12/2026) là một LoRA ([[peft]]) huấn luyện bằng GRPO **ngay trong harness thật**: harness chạy như thường, một proxy ghi lại đúng token model sinh ra, bộ kiểm chạy test, và chỉ LoRA được cập nhật.

Ba bài học dùng được cho mọi RL agent:

- **Chỉ nhóm lẫn lộn mới dạy.** Bốn lượt đều đúng hoặc đều sai thì lợi thế bằng 0. Với một model tham chiếu họ dùng, 17% nhiệm vụ toàn sai, 37% toàn đúng, chỉ 46% có tín hiệu. Phải chấm độ khó lại cho **từng model**.
- **Thưởng hiệu quả sau khi đúng.** Lượt đúng được cộng thêm khi ít lời gọi công cụ: $0{,}1\cdot\text{clip}(1-n/30,\,0,\,1)$. Lượt sai không được gì, để model không học cách bỏ cuộc cho nhanh.
- **Điểm phụ thuộc thời hạn.** Với hạn một giờ, adapter hơn hẳn model gốc (70,8% và 56,2% số bài giải được ít nhất một lần trong ba); với hạn bốn giờ hai bên gần bằng nhau, adapter chỉ còn lợi về token. Luôn hỏi hạn giờ khi đọc điểm agent.

```python
rng = np.random.default_rng(0); p = rng.beta(.6, .5, 4000)                      # pass rate of each task for this model: many near 0 or 1
for k in (2, 4, 8, 16): print(f"{k:2d} attempts per task: {np.mean(1 - p**k - (1 - p)**k):4.0%} of tasks give a mixed group")
reward = lambda ok, calls: ok * (1 + .1 * np.clip(1 - calls / 30, 0, 1))
print("solved with 6 calls", reward(1, 6), "| solved with 45 calls", reward(1, 45), "| failed fast", reward(0, 2))
```

::end::

## Chưng cất trên chính bài làm

**On-policy distillation**: trò tự làm, thầy chấm từng token ([[chung-cat]]). Tín hiệu dày hơn RL rất nhiều. **Tự chưng cất**: "thầy" chính là model đó nhưng được xem thêm gợi ý hoặc đáp án. Nhiều công thức 2026 xen kẽ RL và OPD.

```quiz
Q: Vì sao RL cho agent khó gán công?
A: Phần thưởng chỉ đến ở cuối, sau hàng chục hành động; khó biết bước nào quyết định.
Q: Vì sao phải che token trả về từ công cụ khi tính loss?
A: Model không sinh ra chúng; tối ưu trên đó là học dự đoán môi trường thay vì cải thiện hành động.
Q: Rubric giúp RL mở rộng sang đâu?
A: Những việc không có đáp án kiểm bằng máy, như viết hay nghiên cứu, nhờ chấm từng tiêu chí cụ thể.
```
