---
id: rl-suy-luan
title: RL có kiểm chứng và mô hình suy luận: GRPO, DAPO, GSPO
part: 5
level: 3
minutes: 60
prereq: can-chinh
---
Từ o1 (9/2024) và DeepSeek-R1 (1/2025), model học **suy nghĩ dài** trước khi trả lời. Phần thưởng không còn là sở thích con người mà là **đúng hay sai, máy kiểm tra được**: đáp án toán, bộ test code. Đó là **RLVR**.

## Từ REINFORCE đến PPO

Muốn tăng xác suất của câu trả lời tốt:

$$\nabla J=\mathbb E_{y\sim\pi}\big[A(y)\,\nabla\log\pi(y)\big],\qquad A=R-\text{baseline}$$

::math::
**Nghĩa.** $\nabla\log\pi(y)$ là hướng chỉnh tham số để câu $y$ dễ xuất hiện hơn. $A(y)$ là lực đẩy: dương thì kéo câu đó lên, âm thì dìm xuống. $\mathbb E$ là trung bình trên các câu model tự viết.

**Vì sao.** Câu hay gặp được lấy mẫu nhiều nên dễ được thưởng nhiều lần. $\nabla\log\pi=\nabla\pi/\pi$ có phép chia cho $\pi$, vừa đủ bù lại điều đó. Trừ baseline vì cái đáng học là "tốt hơn mọi khi", không phải "được điểm".

**Ví dụ.** Một câu hỏi model thường đúng 60%. Bài đúng: $A=1-0{,}6=+0{,}4$. Bài sai: $A=0-0{,}6=-0{,}6$. Câu hỏi dễ (đúng 90%): bài đúng chỉ được $+0{,}1$, vì chẳng có gì mới để học.
::endmath::

Trừ baseline không làm lệch gradient nhưng giảm phương sai: thưởng khi **tốt hơn mong đợi**, không phải khi điểm dương.

**PPO** dùng lại một lô mẫu cho nhiều bước cập nhật, nên cần hệ số hiệu chỉnh $\rho=\pi/\pi_{old}$ và chặn nó: $\min(\rho A,\ \text{clip}(\rho,1-\epsilon,1+\epsilon)A)$. Baseline của PPO là một mạng value lớn ngang model.

## GRPO: baseline là chính các bạn cùng nhóm

Với mỗi câu hỏi, lấy $G$ câu trả lời, chấm điểm, rồi chuẩn hóa **trong nhóm**:

$$A_i=\frac{R_i-\text{mean}(R)}{\text{std}(R)}$$

::math::
**Nghĩa.** So mỗi câu trả lời với **các câu cùng nhóm** cho cùng một đề: hơn trung bình thì dương, kém thì âm.

**Vì sao.** Trừ trung bình để đề dễ hay khó đều công bằng. Chia độ lệch chuẩn (std) để đề nào cũng tạo lực đẩy cùng cỡ.

**Ví dụ.** Đề khó, 4 câu chỉ một câu đúng: $(1,0,0,0)$, trung bình 0,25, std 0,433. Câu đúng được $+1{,}73$, mỗi câu sai $-0{,}58$. Càng hiếm câu đúng, câu đúng càng được đẩy mạnh.
::endmath::

Không cần mạng value.

**Tính tay:** 4 câu trả lời, điểm $(1,0,0,1)$: trung bình 0,5, độ lệch chuẩn 0,5, nên $A=(+1,-1,-1,+1)$. Nếu cả 4 đều đúng thì $A=0$: câu quá dễ (hoặc quá khó) **không dạy được gì**.

::play grpo::

```python
import numpy as np
rng = np.random.default_rng(0)
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
# Task: write 4 digits that sum to 18. The policy is a table of logits per position; the reward is checked by a program.
def verify(y): return (y.sum(1) == 18).astype(float)

def train(algo, G=16, iters=400, lr=.5, eps=.2, inner=2):
    Z = np.zeros((4, 10)); hist = []
    for it in range(iters):
        old = softmax(Z); Y = np.stack([rng.choice(10, G, p=old[t]) for t in range(4)], 1); R = verify(Y); hist.append(R.mean())
        A = R - R.mean()
        if algo != "reinforce": A = A / (R.std() + 1e-6)
        for _ in range(inner if algo != "reinforce" else 1):
            P = softmax(Z); lp, lo = (np.log(np.stack([Q[t, Y[:, t]] for t in range(4)], 1)) for Q in (P, old))
            if algo == "gspo": rho = np.exp((lp - lo).mean(1, keepdims=True)) * np.ones((1, 4))        # one ratio per sequence
            else: rho = np.exp(lp - lo)                                                                # one ratio per token
            a = np.broadcast_to(A[:, None], rho.shape)
            live = ~((a > 0) & (rho > 1 + eps) | (a < 0) & (rho < 1 - eps))                            # clipped terms give no gradient
            w = a * rho * live / Y.size * 4; g = np.zeros_like(Z)
            for t in range(4): np.add.at(g[t], Y[:, t], w[:, t]); g[t] -= w[:, t].sum() * P[t]
            Z += lr * g
    return np.mean(hist[:20]), np.mean(hist[-20:])
for a in ("reinforce", "grpo", "gspo"): s, e = train(a); print(f"{a:9s} success rate {s:.2f} -> {e:.2f}")
```

REINFORCE ở đây gần như đứng yên vì dùng advantage thô (rất nhỏ khi hiếm câu đúng) và chỉ cập nhật một lần mỗi lô. Nó không bất lực: tăng `iters` lên 4000 hoặc `lr` lên 5 thì cũng đạt gần 100%. GRPO chuẩn hóa thang tín hiệu nên đỡ phải dò learning rate.

## Dòng tiến hóa sau GRPO

| Tên | Sửa điều gì |
|---|---|
| **Dr. GRPO** (2025) | bỏ chia std và chia độ dài; hai phép này thiên vị câu quá dễ/khó và khuyến khích câu sai dài dòng |
| **DAPO** (2025) | chặn trên nới rộng hơn chặn dưới (0,28 và 0,2) để giữ entropy; bỏ nhóm toàn đúng/toàn sai; loss tính theo token; phạt mềm khi quá dài |
| **GSPO** (Qwen, 2025) | tỉ số $\rho$ cho **cả chuỗi** thay vì từng token: $\left(\pi/\pi_{old}\right)^{1/|y|}$. Ổn định hẳn với MoE |
| VAPO, VinePPO | đem mạng value hoặc ước lượng Monte Carlo trở lại |
| CISPO (MiniMax) | cắt hệ số nhưng vẫn giữ gradient |
| GVPO, SPO, RLOO, REINFORCE++ | baseline và phương sai khác |
| Tree/segment GRPO | chia nhánh để biết bước nào có công |
| SDPG, OPSD (2026) | thêm tín hiệu dày từ tự chưng cất ([[chung-cat]]) |

```python
A = lambda R: (np.array(R, float) - np.mean(R)) / (np.std(R) + 1e-6)
for R in ([1, 0, 0, 1], [1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]): print(R, "GRPO", A(R).round(2), " Dr.GRPO", (np.array(R) - np.mean(R)).round(2))
```

Nhìn dòng 2 và 3: chia std thổi phồng tín hiệu ở nhóm lệch.

## Sụp entropy: khi model hết tò mò

RL thưởng cho lời giải đúng, xác suất của nó tăng, lần sau nó lại được lấy mẫu nhiều hơn. Vòng này làm entropy của chính sách tụt nhanh; các câu trong nhóm giống nhau hết, advantage về 0 và **việc học dừng lại**. Một token làm entropy đổi bao nhiêu tùy vào chỗ nó đang đứng:

```python
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()
def H(p): return -(p * np.log(p + 1e-12)).sum()
z = np.log(np.array([.70, .20, .08, .02])); p = softmax(z)
print("start: entropy", H(p).round(3))
for i in range(4):
    for adv in (+1, -1):
        q = softmax(z + .5 * adv * (np.eye(4)[i] - p)); print(f"token with p={p[i]:.2f}  advantage {adv:+d}:  entropy change {H(q) - H(p):+.3f}")
```

Thưởng cho token **vốn đã chắc** thì entropy giảm; thưởng cho token **hiếm** thì tăng. Cách giữ:

- **Cộng thưởng entropy** vào loss: đơn giản, nhưng tăng cả ở chỗ chỉ có một chữ đúng, dễ sinh chữ lộn xộn.
- Chặn trên rộng hơn (DAPO), hoặc giảm nhẹ các token làm entropy tụt nhiều. STEER (ACL 2026, 2510.10150) ước lượng mức đổi entropy của từng token rồi đặt trọng số theo đó.
- **Theo dõi**: entropy trung bình, tỉ lệ nhóm toàn đúng hoặc toàn sai, số lời giải khác nhau thật sự mỗi nhóm.

::more Cam kết $q$: một nút nối SFT với RL::

Vì sao công thức chuẩn là SFT **trước**, RL sau? [Commitment tuning](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/) (Google, 12/2026) trả lời bằng một họ loss có một tham số $q\in[0,1]$. Gọi $p$ là xác suất model trả lời đúng một câu. Mọi loss trong họ có **cùng hướng gradient**, chỉ khác hệ số nhân:

$$\nabla J_q = p^{-q}\,\nabla p$$

::math::
**Nghĩa.** Mọi loss trong họ kéo model về **cùng một hướng** $\nabla p$; $q$ chỉ quyết định kéo **mạnh bao nhiêu** khi $p$ còn nhỏ.

**Vì sao.** Đạo hàm của $\ln p$ là $\frac1p\nabla p$: SFT tự nhân lực với $1/p$. RL tối đa hóa chính $p$ nên không nhân gì. Viết thành $p^{-q}$ thì hai cách là hai đầu của một thanh trượt.

**Ví dụ.** Câu khó có $p=0{,}01$. $q=0$: hệ số 1. $q=0{,}5$: hệ số 10. $q=1$: hệ số 100.
::endmath::

- $q=0$: tối đa hóa $p$, tức RL với thưởng đúng/sai.
- $q=1$: tối đa hóa $\ln p$, tức log-likelihood của đáp án, giống SFT.

Câu có $p=10^{-9}$: ở $q=1$ gradient được khuếch đại một tỷ lần, ở $q=0$ thì gần như bằng 0. Đó là **khởi động lạnh**: GRPO đứng yên khi mọi mẫu đều sai. Đổi lại, $q$ cao **thuộc luôn nhãn sai**. Nếu một câu có các nhãn với tần suất $r_y$, giải bài toán tối ưu (nhân tử Lagrange) cho ra $p_y\propto r_y^{1/q}$: $q=1$ chép đúng tần suất nhiễu, $q\to0$ dồn hết vào nhãn phổ biến nhất.

```python
def escape_time(q, p0, lr=.05, target=.5, limit=10**6):
    th = np.log(p0 / (1 - p0)); t = 0
    while t < limit:
        p = 1 / (1 + np.exp(-th))
        if p >= target: return t
        th += lr * p ** -q * p * (1 - p); t += 1          # d p / d theta = p(1-p) for a sigmoid
    return None
for p0 in (1e-2, 1e-4):
    print(f"start p = {p0:g}: steps to reach 50% ->", {q: escape_time(q, p0) for q in (0, .5, .75, 1)})
r = np.array([.7, .2, .1])                                 # noisy labels: 70% say the right answer
for q in (.25, .5, 1): w = r ** (1 / q); print(f"q = {q:4}: final probabilities {(w / w.sum()).round(3)}")
```

::play commit::

Vậy SFT rồi RL chính là đi từ $q=1$ xuống $q=0$. Một giá trị ở giữa có thể gộp hai giai đoạn: thuật toán **GARL** lấy suy luận do chính model sinh ra, nhân gradient theo hệ số trên, học thẳng từ cặp hỏi–đáp mà không cần lời giải mẫu. Theo tác giả, từ khởi động lạnh, GRPO đạt 0 điểm trên cả ba bộ dữ liệu họ thử, còn GARL thoát được khi $q$ vượt một ngưỡng tùy model (khoảng 0,5–0,85).

::end::

## Công thức R1

1. **R1-Zero**: chỉ RL từ model base, phần thưởng = đúng đáp án + đúng định dạng. Độ dài suy nghĩ tự tăng, xuất hiện tự kiểm tra lại.
2. **R1**: SFT nhẹ → RL → lọc mẫu tốt → SFT → RL lần cuối.
3. **Chưng cất**: SFT model nhỏ trên lời giải của R1; rẻ hơn RL trực tiếp nhiều.

Tương tự: Kimi k1.5, QwQ, Qwen3 (bật/tắt suy nghĩ), Magistral. **s1** (2025): 1.000 ví dụ và "budget forcing" (chèn chữ "Wait").

::more Định luật quy mô của RL: đường chữ S::

Pretrain theo lũy thừa, càng thêm càng giảm đều ([[pretrain]]). RL thì khác: đứng yên, tăng nhanh, rồi **chạm trần**. [ScaleRL](https://arxiv.org/abs/2510.13786) (2025, hơn 400.000 giờ GPU thí nghiệm) khớp mỗi lần chạy bằng:

$$R(C)=R_0+\frac{A-R_0}{1+(C_{\text{mid}}/C)^{B}}$$

::math::
**Nghĩa.** $R_0$ là điểm lúc đầu, $A$ là trần, $C$ là lượng tính toán, $C_{\text{mid}}$ là chỗ đi được **nửa đường**, $B$ cho biết đoạn dốc gắt hay thoải.

**Vì sao.** Khi $C$ rất nhỏ, mẫu số khổng lồ nên $R\approx R_0$. Khi $C$ rất lớn, $(C_{\text{mid}}/C)^B$ về 0 nên $R\approx A$. Ở giữa là đoạn tăng nhanh: đúng hình chữ S.

**Ví dụ.** $R_0=0{,}2$, $A=0{,}8$, $C_{\text{mid}}=100$, $B=1$. $C=100$: 0,5. $C=300$: 0,65. $C=900$: 0,74. Tính toán gấp ba từ 300 lên 900 chỉ thêm 0,09.
::endmath::

$A$ là **trần**, $B$ và $C_{\text{mid}}$ cho biết tới trần nhanh hay chậm. Khớp trên phần đầu rồi ngoại suy phần sau, nên so được hai công thức mà không phải chạy hết. Phát hiện đáng nhớ: loại loss và batch lớn đổi được **trần**; còn cách gộp loss, chuẩn hóa lợi thế, lịch dữ liệu chủ yếu đổi **tốc độ**. Khi hai thứ mâu thuẫn, chọn trần cao.

```python
def curve(C, R0, A, mid, B): return R0 + (A - R0) / (1 + (mid / C) ** B)
rng = np.random.default_rng(0); C = np.linspace(.25, 16, 64); recipes = {"fast": (.2, .55, 1.5, 1.6), "slow, high ceiling": (.2, .70, 5., 1.3)}   # C in thousand GPU-hours
def fit(c, r):
    best = (9, None)
    for A in np.arange(.3, .96, .01):                                          # small grid search: ceiling, midpoint, steepness
        for mid in np.geomspace(.3, 20, 40):
            for B in np.arange(.8, 2.6, .1):
                e = ((curve(c, .2, A, mid, B) - r) ** 2).mean()
                if e < best[0]: best = (e, (A, mid, B))
    return best[1]
for name, p in recipes.items():
    r = curve(C, *p) + rng.normal(0, .006, len(C)); early = C <= 6; A, mid, B = fit(C[early], r[early])
    print(f"{name:19s} at 2k h {curve(2, *p):.2f} | at 16k h: true {curve(16, *p):.2f}, predicted from the first 6k h {curve(16, .2, A, mid, B):.2f} | fitted ceiling {A:.2f} (true {p[1]})")
```

::play rlscale::

Ngoại suy tốt khi đã thấy **chỗ cong**; chưa qua điểm giữa thì trần đoán ra rất bấp bênh. Khác biệt lớn với pretrain: đường này là của **một công thức** trên **một bộ đo**, không chuyển sang model khác được.

::end::

## Suy luận mà không cần huấn luyện

Dùng thêm tính toán khi chạy (**test-time compute**):

- **Chain-of-thought** (2022), zero-shot "hãy nghĩ từng bước".
- **Self-consistency**: lấy nhiều lời giải, bỏ phiếu.
- **Best-of-N với verifier**; **PRM** chấm từng bước, ORM chỉ chấm kết quả.
- **Tree of Thoughts, MCTS**: tìm kiếm trên cây.
- **Self-refine, Reflexion**: tự sửa; chỉ đáng tin khi có phản hồi bên ngoài.

```python
from math import comb
def majority(p, n): return sum(comb(n, k) * p**k * (1-p)**(n-k) for k in range(n // 2 + 1, n + 1))
for p in (.4, .6, .8): print(f"single-sample accuracy {p}: vote of 5 -> {majority(p, 5):.2f}, 25 -> {majority(p, 25):.2f}   best-of-5 with a perfect verifier -> {1-(1-p)**5:.2f}")
```

Bỏ phiếu chỉ giúp khi đáp án đúng đã **phổ biến hơn** đáp án sai. (Bảng trên tính cho trường hợp hai đáp án, các mẫu độc lập.)

**Trộn mọi mảng hay lần lượt?** Bài toán, code, công cụ khác nhau về độ dài và thời gian chấm, nên trộn chung một lượt RL làm mảng nhanh phải chờ mảng chậm. **Nemotron-Cascade** (giải bài báo hay nhất NeurIPS 2026) huấn luyện **từng mảng một**: RLHF trước, rồi tới các mảng có kiểm chứng. Điều bất ngờ là mảng học trước hiếm khi bị quên. Bản 14B vượt chính model thầy đã dạy nó ở bước SFT (DeepSeek-R1-0528) trên LiveCodeBench.

## Bảng khám sức khỏe khi chạy RL

| Theo dõi | Khỏe | Báo động |
|---|---|---|
| Thưởng huấn luyện | tăng đều | răng cưa; hoặc tăng mà tập kiểm định đứng yên (gian lận, quá khớp) |
| Độ dài câu trả lời | tăng từ từ khi học suy luận | vọt tới giới hạn token; nhiều câu bị cắt cụt |
| Entropy | giữ trong khoảng | về 0 (hết khám phá) hoặc vọt lên (nói nhảm) |
| Nhóm lẫn đúng–sai | nhiều nhóm mỗi bước | chỉ 1–3 nhóm: gradient rất nhiễu, tăng tích lũy gradient |
| Lệch xác suất máy sinh và máy học | nhỏ và ổn định | giá trị **lớn nhất** tăng; xem TIS ở [[rl-agent]] |

Hai lỗi thường gặp nhất không nằm ở thuật toán: **batch quá nhỏ**, và dữ liệu có câu **đoán mò cũng trúng** (trắc nghiệm).

## Điều cần cảnh giác

- **Hack phần thưởng**: sửa file test, viết cứng đáp án.
- **Chuỗi suy nghĩ không trung thực**: lời giải viết ra không nhất thiết là lý do thật.
- **Nghĩ quá nhiều** ở câu dễ; tốn token. Cách chữa: ngân sách suy nghĩ, thưởng độ ngắn, chế độ lai.
- **RL thêm được gì?** Có nghiên cứu cho rằng RLVR chủ yếu khuếch đại lời giải model base đã có khả năng lấy mẫu ra; câu hỏi này còn mở.

```quiz
Q: GRPO thay mạng value bằng gì?
A: Trung bình (và độ lệch chuẩn) phần thưởng của nhóm câu trả lời cho cùng câu hỏi.
Q: Nhóm toàn đúng cho gradient thế nào? DAPO xử lý ra sao?
A: Advantage bằng 0 nên không học được gì; DAPO bỏ các nhóm đó và lấy mẫu tiếp cho đủ lô.
Q: GSPO đổi điều gì và vì sao tốt cho MoE?
A: Dùng tỉ số xác suất ở mức cả chuỗi. Với MoE, định tuyến thay đổi giữa hai policy làm tỉ số từng token rất nhiễu; mức chuỗi ổn định hơn.
Q: Khi nào bỏ phiếu đa số làm kết quả tệ đi?
A: Khi xác suất đúng của một mẫu thấp hơn đáp án sai phổ biến nhất: thêm mẫu chỉ khẳng định cái sai.
Q: PRM khác ORM thế nào?
A: PRM chấm từng bước suy luận, ORM chỉ chấm kết quả cuối.
```
