---
id: tuyen-tinh
title: Attention tuyến tính, SSM, Mamba, DeltaNet và KDA
part: 4
level: 3
minutes: 60
prereq: lstm attention-hieu-qua
---
Có thể đọc chuỗi dài với **bộ nhớ cố định** như RNN mà vẫn huấn luyện song song như Transformer không? Các câu trả lời từ 2020 đến nay dẫn tới các mô hình lai năm 2026.

## Bỏ softmax, đổi thứ tự nhân

Softmax buộc phải tính $QK^\top$ ($n\times n$) trước. Thay nó bằng hàm đặc trưng $\phi$ thì nhân kết hợp được:

$$\underbrace{(\phi(Q)\phi(K)^\top)}_{n\times n}V=\phi(Q)\underbrace{(\phi(K)^\top V)}_{d\times d}$$

::math::
**Nghĩa.** Hai vế là cùng một phép nhân ba ma trận, chỉ khác **nhân cặp nào trước**. $\phi$ là một hàm làm các số thành dương, đứng thay cho softmax. Số dưới ngoặc là cỡ của bảng phải tạo ra.

**Vì sao.** Phép nhân ma trận cho phép đổi chỗ dấu ngoặc: $(AB)C=A(BC)$. Softmax thì không cho, vì phải có đủ cả hàng $n$ điểm mới chia được. Bỏ softmax là để được đặt ngoặc bên phải.

**Ví dụ.** $n=10.000$ token, $d=100$. Ngoặc trái: khoảng $2n^2d=2\cdot10^{10}$ phép nhân. Ngoặc phải: $2nd^2=2\cdot10^8$. Kết quả y hệt, rẻ hơn 100 lần.
::endmath::

Viết theo thời gian, đó là một RNN có **trạng thái ma trận**:

$$S_t=S_{t-1}+k_tv_t^\top,\qquad o_t=S_t^\top q_t$$

::math::
**Nghĩa.** $S$ là một cuốn sổ cỡ cố định. $k_tv_t^\top$ ghi vào sổ "khóa $k_t$ ứng với giá trị $v_t$". $S_t^\top q_t$ lật sổ bằng câu hỏi $q_t$.

**Vì sao.** Khai triển ra: $S^\top q=\sum_i v_i\,(k_i\cdot q)$. Giá trị nào có khóa giống câu hỏi thì được lấy nhiều. Vậy nó vẫn là attention, chỉ thiếu bước softmax.

**Ví dụ.** Ghi khóa $(1,0)$ với giá trị 5, rồi khóa $(0{,}6;0{,}8)$ với giá trị 10. Hỏi $(1,0)$: được $5\cdot1+10\cdot0{,}6=11$, trong khi ta muốn 5. Hai khóa na ná đã lẫn vào nhau: đây là điểm yếu mà các bản sau đi sửa.
::endmath::

$S$ giống một bảng băm mềm: ghi cặp $(k,v)$ bằng tích ngoài, đọc bằng query. Kích thước không đổi dù đọc bao nhiêu token.

**Tính tay:** ghi $k_1=(1,0)\to v_1=(5,0)$, rồi $k_2=(0,1)\to v_2=(0,7)$. $S=\begin{pmatrix}5&0\\0&7\end{pmatrix}$. Đọc $q=(1,0)$ ra $(5,0)$. Giờ ghi lại $k=(1,0)\to(9,0)$: đọc ra $(14,0)$, **sai**. Cộng dồn không biết ghi đè. Cả dòng tiến hóa dưới đây là đi sửa lỗi này.

::play delta::

## Dòng tiến hóa của quy tắc cập nhật

| Mô hình | $S_t=$ | Thêm gì |
|---|---|---|
| Linear attention (2020) | $S_{t-1}+k_tv_t^\top$ | gốc |
| RetNet (2023) | $\gamma S_{t-1}+k_tv_t^\top$ | quên đều, hằng số |
| Mamba-2, GLA | $\alpha_tS_{t-1}+k_tv_t^\top$ | quên tùy đầu vào |
| DeltaNet | $(I-\beta_tk_tk_t^\top)S_{t-1}+\beta_tk_tv_t^\top$ | **xóa đúng địa chỉ** rồi ghi |
| Gated DeltaNet | $\alpha_t(I-\beta_tk_tk_t^\top)S_{t-1}+\beta_tk_tv_t^\top$ | cả hai |
| **KDA** (Kimi, 2025) | $(I-\beta_tk_tk_t^\top)D_tS_{t-1}+\beta_tk_tv_t^\top$ | mỗi kênh quên một tốc độ |
| Gated DeltaNet-2 (2026) | $(I-k_t(b_t\odot k_t)^\top)D_tS_{t-1}+k_t(w_t\odot v_t)^\top$ | tách cổng xóa và cổng ghi |
| **Gated DeltaProduct** (Dory2.0, Mistral 5; 12/2026) | áp quy tắc delta **nhiều lần liền** cho mỗi token (Dory2.0: 3), rồi đọc một lần | tích của nhiều phép phản xạ: biểu diễn được phép quay, hoán vị |

::math::
**Nghĩa.** $S$ là cuốn sổ tra: khóa $k_t$ là địa chỉ, $v_t$ là nội dung ghi vào. $k_tk_t^\top S$ là "thứ đang nằm ở địa chỉ $k_t$". $\beta_t$ là mức xóa rồi ghi, $\alpha_t$ hoặc $D_t$ là mức phai của cả cuốn sổ.

**Vì sao.** Chỉ cộng thì địa chỉ dùng lại sẽ chứa cả cũ lẫn mới. $I-\beta_tk_tk_t^\top$ trừ đúng nội dung ở địa chỉ đó và không đụng địa chỉ khác, nên ghi đè mới sạch. Cách này xóa trọn vẹn khi $\|k_t\|=1$ và $\beta_t=1$.

**Ví dụ.** Địa chỉ 1 đang chứa 5, giờ ghi 9. Chỉ cộng: đọc ra 14, sai. Quy tắc delta với $\beta=1$: $5-5+9=9$, đúng. Với $\beta=0{,}5$: $5-2{,}5+4{,}5=7$, đổi ý một nửa.
::endmath::

Quy tắc delta có cách hiểu đẹp: $\beta_tk_t(v_t-S_{t-1}^\top k_t)^\top$ là **một bước gradient descent** trên lỗi $\frac12\|S^\top k_t-v_t\|^2$. Mô hình đang học ngay trong lúc đọc. **Titans, TTT** đi xa hơn: trạng thái là cả một mạng nhỏ được huấn luyện khi chạy.

```python
import numpy as np
def run(keys, vals, rule, a=1.0, b=1.0):
    S = np.zeros((keys.shape[1], vals.shape[1]))
    for k, v in zip(keys, vals):
        if rule == "add":   S = a * S + np.outer(k, v)
        if rule == "delta": S = a * (S - b * np.outer(k, k @ S)) + b * np.outer(k, v)
    return S
E2 = np.eye(2)
K, V = np.array([E2[0], E2[1], E2[0]]), np.array([[5., 0], [0, 7], [9, 0]])         # the last pair overwrites the first
for r in ("add", "delta"): print(f"{r:6s} read k1 -> {run(K, V, r).T @ E2[0]}   read k2 -> {run(K, V, r).T @ E2[1]}")
assert np.allclose(run(K, V, "delta").T @ E2[0], [9, 0])

rng = np.random.default_rng(0); d = 64                                              # how capacity limits recall
for n in (8, 32, 64, 256):
    k = rng.normal(size=(n, d)); k /= np.linalg.norm(k, axis=1, keepdims=True); v = np.sign(rng.normal(size=(n, 16)))
    acc = {r: (np.sign(k @ run(k, v, r)) == v).mean() for r in ("add", "delta")}
    print(f"{n:4d} pairs in a {d}-row state: recall add {acc['add']:.2f}, delta {acc['delta']:.2f}")
```

Khi số cặp vượt số chiều, trí nhớ nhòe đi. Đó là **giới hạn dung lượng**, và là lý do mô hình lai vẫn giữ vài lớp attention thật.

::more Vì sao lặp phép delta?::

**Vì sao lặp phép delta?** Với $\beta=2$ và $k$ đơn vị, $I-2kk^\top$ là một phép **phản xạ** (định thức $-1$). Một bước chỉ phản xạ được một lần nên không thể xoay vòng ba món đồ $a\to b\to c\to a$ (hoán vị vòng có định thức $+1$ và khác đơn vị). Hai phản xạ nối tiếp thì được. Nhờ đó mô hình **theo dõi trạng thái** tốt hơn, ví dụ ai đang giữ quả bóng.

```python
refl = lambda k: np.eye(3) - 2 * np.outer(k, k) / (k @ k)
swap = lambda i, j: refl(np.eye(3)[i] - np.eye(3)[j])                              # one delta step with beta = 2 swaps two slots
cycle = swap(0, 1) @ swap(1, 2); print("two reflections make a 3-cycle:\n", cycle.round().astype(int))
best = min(np.linalg.norm(np.eye(3) - b * np.outer(k, k) - cycle) for k in (lambda z: z / np.linalg.norm(z, axis=1, keepdims=True))(rng.normal(size=(4000, 3))) for b in (.5, 1., 1.5, 2.))
print(f"closest single delta step is still {best:.2f} away"); assert np.allclose(np.linalg.matrix_power(cycle.round().astype(int), 3), np.eye(3)) and best > .5
```

::end::

::more Sửa lúc đọc thay vì lúc ghi (CCQ, giải bài báo hay nhất EMNLP 2026)::

GLA, DeltaNet và Gated DeltaNet đều sửa cách **ghi** vào trạng thái. **Curvature-Conditioned Query** ([Le 2026](https://arxiv.org/abs/2606.01294)) sửa cách **đọc**. Softmax có mẫu số, nên các khóa phải tranh nhau một tổng bằng 1. Attention tuyến tính bỏ mẫu số, nên các khóa giống nhau cộng dồn thành tiếng ồn nền và nhấn chìm thứ cần tìm.

Khai triển Taylor log của mẫu số quanh $q=0$, số hạng bậc hai chính là **hiệp phương sai của các khóa đã ghi**, $\Sigma_t$. Nó tính dồn được như trạng thái. Trước khi đọc, co câu truy vấn lại theo những hướng mà các khóa trải rộng nhất:

$$q^{\text{sạch}}=(I-\lambda_t\Sigma_t)\,q,\qquad o=S_t^\top q^{\text{sạch}}$$

::math::
**Nghĩa.** $\Sigma_t$ cho biết các khóa đã ghi dồn về hướng nào. $I$ là "giữ nguyên". $(I-\lambda\Sigma)q$ là câu hỏi sau khi **bớt đi phần nằm ở hướng đông đúc**.

**Vì sao.** Hướng có quá nhiều khóa trùng nhau thì đọc ra toàn tiếng ồn. Hỏi nhẹ hơn ở hướng đó, tín hiệu ở hướng vắng sẽ nổi lên.

**Ví dụ.** Hướng 1 đông (0,9), hướng 2 vắng (0,1), $\lambda=0{,}8$. Câu hỏi $(1,1)$ thành $(1-0{,}72;\ 1-0{,}08)=(0{,}28;\ 0{,}92)$: từ ngang nhau thành nghiêng hẳn về hướng ít nhiễu.
::endmath::

$\lambda_t\in(0,1)$ do model học. Giá phải trả: thêm một ma trận $d\times d$ và một vector mỗi đầu.

```python
import numpy as np
rng = np.random.default_rng(0)
def recall(lam, bulk, d=64, n=200, trials=200):              # keys crowd along one shared direction u; one needle is asked for
    hit = 0
    for _ in range(trials):
        u = rng.normal(size=d); u /= np.linalg.norm(u)
        K = rng.normal(size=(n, d)) / np.sqrt(d) + bulk * rng.normal(size=(n, 1)) * u
        j = rng.integers(n); K[j] = rng.normal(size=d) / np.sqrt(d); q = K[j] + .3 * u           # needle off the crowd, query slightly on it
        S = K.T @ np.eye(n)                                                                       # write side: untouched
        C = np.cov(K.T, bias=True); q = q - lam / np.linalg.eigvalsh(C)[-1] * C @ q               # read side: contract along the crowded directions
        hit += (q @ S).argmax() == j
    return hit / trials
for bulk in (0, 1, 3): print(f"crowding {bulk}: needle found {recall(0, bulk):.2f} plain read, {recall(.9, bulk):.2f} with CCQ")
```

Đây là trường hợp thuận lợi nhất: đám đông nằm trên một hướng, thứ cần tìm nằm ngoài hướng đó. Nếu chính nó cũng nằm trên hướng đông đúc thì cách này không giúp.

::end::

## Các ngả khác quanh ma trận $n\times n$

- **Linformer** (2020): chiếu $K,V$ từ $n$ hàng xuống $k$ hàng cố định vì ma trận attention gần như hạng thấp. Hạn chế: độ dài cố định, khó làm nhân quả.
- **Performer** (2020): giữ đúng softmax **về kỳ vọng** nhờ đặc trưng ngẫu nhiên dương (FAVOR+). Với $w\sim\mathcal N(0,I)$: $e^{q\cdot k}=\mathbb E_w\big[e^{w\cdot q-\|q\|^2/2}\,e^{w\cdot k-\|k\|^2/2}\big]$.
- **Nyströmformer**: xấp xỉ bằng vài điểm mốc. **Reformer**: băm LSH để chỉ so các cặp gần nhau.
- **Hyena** (2023): bỏ hẳn attention, dùng **tích chập dài** (tính bằng FFT, $O(n\log n)$) xen với cổng nhân theo phần tử.

::math::
**Nghĩa.** Bên trái là điểm attention thật. Bên phải: rút nhiều hướng ngẫu nhiên $w$, mỗi hướng cho một số từ riêng $q$ và một số từ riêng $k$, nhân lại rồi lấy trung bình ($\mathbb E_w$).

**Vì sao.** $q$ và $k$ giờ **tách rời nhau**, nên có thể cộng dồn phần của mọi $k$ một lần rồi dùng cho mọi $q$: chi phí tăng theo $n$ thay vì $n^2$. Phần trừ $\|q\|^2/2$ bù đúng cho việc trung bình của $e^{w\cdot a}$ là $e^{\|a\|^2/2}$.

**Ví dụ.** Một chiều, $q=k=1$, đáp án $e=2{,}72$. Rút $w=0$ được $0{,}37$; $w=1$ được $2{,}72$; $w=2$ được $20{,}1$. Trung bình rất nhiều lần thì ra 2,72, nhưng từng lần dao động mạnh, nên cần nhiều hướng.
::endmath::

```python
def phi(X, W): return np.exp(X @ W.T - (X ** 2).sum(1, keepdims=True) / 2) / np.sqrt(len(W))    # positive random features
n, d = 64, 8
for scale in (.5, 1.):
    Q, K = rng.normal(size=(2, n, d)) * scale; exact = np.exp(Q @ K.T); exact /= exact.sum(1, keepdims=True)
    for m in (16, 256, 4096):
        err = []
        for _ in range(10): W = rng.normal(size=(m, d)); A = phi(Q, W) @ phi(K, W).T; err.append(np.abs(A / A.sum(1, keepdims=True) - exact).sum(1).mean() / 2)
        print(f"vector scale {scale}: {m:4d} random features, attention mass misplaced {np.mean(err):.3f}")
```

Vector càng dài (attention càng nhọn) thì sai số càng lớn: xấp xỉ tệ nhất đúng ở chỗ cần nhìn chính xác một token. Đó là lý do nhóm này không thay được attention trong LLM, còn cải tiến phần cứng như FlashAttention thì thắng.

## SSM và Mamba

Nhánh thứ hai xuất phát từ hệ động lực liên tục: $h'(t)=Ah(t)+Bx(t)$. Rời rạc hóa được $h_t=\bar Ah_{t-1}+\bar Bx_t$.

- **S4** (2021): chọn $A$ đặc biệt (HiPPO) để nhớ lâu; hệ số cố định nên tính bằng tích chập.
- **Mamba** (2023): cho $\bar A,\bar B$ **phụ thuộc đầu vào** (chọn lọc). Không còn là tích chập, nên dùng quét song song.
- **Mamba-2** (2024): chứng minh SSM chọn lọc chính là attention tuyến tính có quên (**đối ngẫu SSM–Transformer**), nhanh hơn nhiều trên GPU.
- **Mamba-3** (ICLR 2026): rời rạc hóa tốt hơn, trạng thái số phức, nhiều đầu vào nhiều đầu ra.
- **RWKV, Griffin/Hawk (RG-LRU), xLSTM, HGRN, LFM**: các anh em khác.

::more Vì sao Mamba-3 cần số phức?::

([Lahoti 2026](https://arxiv.org/abs/2603.15569)) Mamba-2 nhân trạng thái với một số thực trong khoảng 0 đến 1, tức là chỉ biết **quên dần**. Có những việc cần **xoay vòng**, như đếm chẵn lẻ: gặp số 1 thì lật, gặp số 0 thì giữ. Số phức $e^{i\theta}$ xoay được mà không làm trạng thái nhỏ đi.

```python
import numpy as np
rng = np.random.default_rng(0)
bits = rng.integers(0, 2, size=(500, 40)); parity = bits.sum(1) % 2
def final(decay_1):                                          # h <- a(x) h, with a(0)=1 and a(1)=decay_1
    h = np.ones(500, complex)
    for t in range(40): h *= np.where(bits[:, t] == 1, decay_1, 1)
    return h
def best_threshold(s): return max(max(((s > c) == parity).mean(), ((s <= c) == parity).mean()) for c in np.unique(s))
print("real decay in (0,1), e.g. 0.9:", best_threshold(final(.9).real))
print("complex a(1) = exp(i*pi)    :", best_threshold(final(np.exp(1j * np.pi)).real.round(6)))
```

Hai thay đổi còn lại nhắm vào tốc độ sinh. Khi sinh từng token, GPU phần lớn chờ bộ nhớ, nên mỗi lần đọc trạng thái Mamba-3 đưa vào và lấy ra nhiều vector cùng lúc (**MIMO**): nhiều phép tính hơn tới 4 lần mà thời gian gần như không đổi. Ở cỡ 1,5B, tác giả báo cáo hơn Mamba-2 khoảng 1,9 điểm.

::end::

**Vì sao RNN này song song được?** Phép $h_t=a_th_{t-1}+b_t$ có tính kết hợp: gộp hai bước $(a_1,b_1),(a_2,b_2)$ thành $(a_2a_1,\ a_2b_1+b_2)$. Có tính kết hợp thì chạy theo cây, $O(\log n)$ độ sâu.

```python
def scan(a, b):                                              # Blelloch-style recursion: depth log2(n)
    n = len(a)
    if n == 1: return b.copy()
    m = n // 2 * 2
    A, B = a[1:m:2] * a[0:m:2], a[1:m:2] * b[0:m:2] + b[1:m:2]       # merge neighbours, all in parallel
    odd = scan(A, B); out = np.empty(n)
    out[1:m:2] = odd; out[0] = b[0]
    out[2::2] = a[2::2] * odd[:len(out[2::2])] + b[2::2]
    return out
a, b = rng.uniform(.5, 1, 1000), rng.normal(size=1000)
h, seq = 0., []
for x, y in zip(a, b): h = x * h + y; seq.append(h)
assert np.allclose(scan(a, b), seq); print("parallel scan equals the sequential loop on", len(a), "steps")
```

## Mô hình lai: kết luận tạm thời của năm 2026

Trộn khoảng 3 lớp tuyến tính với 1 lớp attention: lớp tuyến tính lo nén và ngữ cảnh chung, lớp attention lo **tra chính xác**.

| Model | Tỉ lệ |
|---|---|
| Jamba (2024) | 7 Mamba : 1 attention |
| Qwen3-Next, Qwen3.5 → Qwen4 | 3 Gated DeltaNet : 1 gated attention hoặc QSA |
| Kimi Linear, Kimi K3 | 3 KDA : 1 MLA |
| Nemotron 3 | phần lớn Mamba-2, vài lớp GQA |
| Ling 3.x | 7 KDA : 1 MLA hoặc CSA |
| Mistral 5 Flash; Nano | 40 Gated DeltaProduct + 12 MQA thưa; 32 + 8 |

Phe còn lại (DeepSeek, GLM, MiniMax M3) chọn attention thưa thay vì tuyến tính. MiniMax từng dùng Lightning Attention ở M1 rồi bỏ ở M2.

::more Trộn ở mức nào: lớp, đầu, nhánh hay token?::

**Trộn ở mức nào?** Khảo sát [2609.39661](https://arxiv.org/abs/2609.39661) chia bốn mức, từ thô tới mịn:

| Mức | Cách trộn | Ví dụ |
|---|---|---|
| Lớp | mỗi lớp một cơ chế, theo nhịp cố định hoặc chọn lớp nào giữ attention | Jamba, Samba, các model ở bảng trên; Jet-Nemotron (tìm kiếm), LightTransfer (đổi các lớp "lười") |
| Đầu | trong một lớp, vài đầu nhìn đủ, số còn lại dùng trạng thái hoặc cửa sổ | Hymba, Falcon-H1; DuoAttention, HydraHead (tìm **đầu truy hồi** rồi chỉ giữ chúng) |
| Nhánh | hai bộ nhớ chạy song song rồi gộp bằng cổng | Infini-attention, Titans ([[tri-nho-dai]]), DART |
| Token | token gần giữ KV; token cũ vào trạng thái, trừ token quan trọng | LoLCATs, LoLA, STILL |

Trong 58 kiến trúc công bố mà khảo sát phân loại được, bản lai chiếm 0/6 ở 2022–2023, 9/25 ở 2024–2025 và 17/27 năm 2026 (tới 22/9). Nhưng cả 11 model mở mạnh nhất họ xét **đều còn một đường tra token trực tiếp**: trạng thái nén bổ sung cho attention, chưa thay được nó.

::end::

```quiz
Q: Vì sao bỏ softmax thì chi phí giảm từ $O(n^2)$ xuống $O(n)$?
A: Phép nhân ma trận có tính kết hợp: tính $\phi(K)^\top V$ cỡ $d\times d$ trước, không bao giờ tạo ma trận $n\times n$.
Q: Quy tắc delta sửa lỗi gì của attention tuyến tính?
A: Cộng dồn không ghi đè được. Delta đọc giá trị cũ tại khóa đó, trừ đi, rồi mới ghi giá trị mới.
Q: KDA khác Gated DeltaNet ở đâu?
A: Hệ số quên là vector theo từng kênh ($D_t$ chéo) thay vì một số cho cả đầu.
Q: Vì sao model lai vẫn cần vài lớp attention đầy đủ?
A: Trạng thái cố định có dung lượng hữu hạn nên tra cứu chính xác bị nhòe; attention truy cập được từng token gốc.
Q: Điều kiện nào cho phép tính một phép đệ quy song song?
A: Phép gộp có tính kết hợp, nên có thể tính theo cây với độ sâu $O(\log n)$.
```
