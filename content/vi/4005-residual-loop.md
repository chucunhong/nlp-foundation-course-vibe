---
id: residual-loop
title: Ngoài residual: Hyper-Connections, mHC, Attention Residuals và Transformer lặp
part: 4
level: 3
minutes: 45
prereq: khoi-transformer moe
---
Phép cộng $x+f(x)$ đứng yên suốt 10 năm từ ResNet. Năm 2025–2026 nó bị xem xét lại theo hai hướng: **nối các lớp thế nào**, và **có cần mỗi lớp một bộ trọng số không**.

## Hyper-Connections (HC): nhiều dòng song song

Thay một dòng $d$ chiều bằng $n$ dòng (thường 4). Lớp vẫn nhận đầu vào $d$ chiều:

$$X_{l+1}=B_lX_l+C_l\,F_l(A_lX_l)$$

::math::
**Nghĩa.** $X_l$ là $n$ dòng thông tin chạy song song. Lớp $F$ đọc một hỗn hợp của chúng ($A$), làm việc, rồi ghi kết quả trở lại các dòng ($C$). $B$ quyết định các dòng cũ trộn với nhau ra sao.

**Vì sao.** Nếu chỉ có một dòng và $A=B=C=1$ thì ta được lại $x+F(x)$ quen thuộc. Nhiều dòng cho phép lớp này để dành tin nhắn cho một lớp ở xa mà không bị lớp giữa ghi lẫn vào.

**Ví dụ.** Hai dòng $(4,2)$, $A=(0{,}5;0{,}5)$: lớp đọc 3, giả sử trả ra 1, $C=(1,0)$ ghi vào dòng đầu. $B$ giữ 90% và trộn 10%: $(3{,}8;2{,}2)$. Kết quả $(4{,}8;2{,}2)$.
::endmath::

$A$ (1×n) gộp các dòng thành đầu vào, $C$ (n×1) phát đầu ra về các dòng, $B$ (n×n) trộn các dòng với nhau.

**Vấn đề:** qua $L$ lớp, tín hiệu bị nhân $B_LB_{L-1}\cdots B_1$. Nếu $B$ tự do, tích này bùng nổ hoặc tắt, đúng căn bệnh residual từng chữa.

## mHC: ép B lên một đa tạp (DeepSeek, 12/2025)

Bắt $B$ là ma trận **ngẫu nhiên kép**: không âm, mọi hàng và mọi cột có tổng bằng 1. Khi đó:

- Chuẩn phổ không vượt 1: không bùng nổ.
- Tích của hai ma trận như vậy vẫn là ma trận như vậy: an toàn ở mọi độ sâu.
- Trung bình của các dòng được bảo toàn.

Phép chiếu dùng **Sinkhorn–Knopp**: lấy $\exp$, rồi luân phiên chuẩn hóa cột và hàng (DeepSeek-V4 lặp 20 lần). $A$ và $C$ đi qua sigmoid để không âm và bị chặn.

::play sinkhorn::

```python
import numpy as np
rng = np.random.default_rng(0)
def sinkhorn(M, steps=20):
    P = np.exp(M)
    for _ in range(steps): P /= P.sum(0, keepdims=True); P /= P.sum(1, keepdims=True)
    return P
B = sinkhorn(rng.normal(size=(4, 4)))
print(B.round(2), "\nrows", B.sum(1).round(4), "cols", B.sum(0).round(4), "spectral norm", np.linalg.norm(B, 2).round(4))

free = mhc = np.eye(4)
for _ in range(60):
    raw = np.eye(4) + .3 * rng.normal(size=(4, 4)); free = raw @ free; mhc = sinkhorn(raw) @ mhc
print(f"after 60 layers: unconstrained HC gain {np.linalg.norm(free, 2):.3g}, mHC gain {np.linalg.norm(mhc, 2):.3g}")
assert np.linalg.norm(mhc, 2) < 1.01
```

Các hướng tiếp: **KromHC** (tích Kronecker, tránh vòng lặp Sinkhorn), **sHC** (ràng buộc theo chuẩn phổ), **Gated Residuals** của Qwen (4 dòng, đọc và ghi bằng cổng, không cần ma trận trộn).

## Attention Residuals (Kimi, 3/2026)

Residual thường cộng mọi đầu ra trước đó với trọng số 1: $h_l=\sum_{i<l}v_i$. Càng sâu, tổng càng lớn và đóng góp của từng lớp càng loãng. **AttnRes** đổi sang attention **theo chiều sâu**:

$$h_l=\sum_{i<l}\alpha_{i\to l}\,v_i,\qquad \alpha_{\cdot\to l}=\text{softmax}_i\big(w_l\cdot\text{RMSNorm}(v_i)\big)$$

::math::
**Nghĩa.** Đầu vào của lớp $l$ là **trung bình có trọng số** của đầu ra mọi lớp trước ($v_i$). Trọng số $\alpha$ do attention tính: lớp $l$ hỏi "lớp nào đang có thứ tôi cần?".

**Vì sao.** Cộng tất cả với trọng số 1 thì càng sâu tổng càng lớn, mỗi lớp càng chìm. Softmax giữ tổng trọng số bằng 1, và cho phép lấy hẳn từ một lớp ở xa.

**Ví dụ.** Ba lớp trước có điểm $(0,0,2)$: trọng số 11%, 11%, 79%. Lớp này gần như chỉ nghe lớp thứ ba. Điểm $(0,0,0)$ thì mỗi lớp 33%.
::endmath::

$w_l$ là "truy vấn giả" học được của từng lớp. Khởi tạo $w_l=0$ nghĩa là lấy trung bình đều. **Block AttnRes** chỉ chú ý theo khối lớp để tiết kiệm bộ nhớ. Kimi K3 dùng cách này.

Sự đối xứng đáng nhớ: RNN → attention thay thế việc nén tuần tự theo **thời gian**; residual → AttnRes thay thế việc cộng dồn theo **độ sâu**.

```python
def depth_run(L, d, attnres):
    outs = [rng.normal(size=d)]; Ws = rng.normal(0, d ** -.5, (L, d, d)); norms = []
    for l in range(L):
        V = np.stack(outs)
        if attnres:
            key = V / np.sqrt((V ** 2).mean(1, keepdims=True)); s = key @ np.zeros(d)      # w_l = 0 at initialization
            a = np.exp(s - s.max()); h = (a / a.sum()) @ V
        else: h = V.sum(0)
        norms.append(np.sqrt((h ** 2).mean())); outs.append(np.tanh(h / norms[-1] @ Ws[l]) * 1.5)
    return norms
for name, flag in (("plain residual", 0), ("AttnRes", 1)):
    r = depth_run(48, 64, flag); print(f"{name:15s} rms of layer input: layer 1 {r[0]:.2f}, 12 {r[11]:.2f}, 48 {r[47]:.2f}")
```

## Transformer lặp: thêm độ sâu, không thêm tham số

Chạy **cùng một nhóm lớp nhiều lần**. Lịch sử:

- **Universal Transformer** (2018): lặp một lớp, tự quyết khi nào dừng (ACT).
- **Thoát sớm** (early exit: DeeBERT 2020, CALM 2022, LayerSkip 2024): chiều ngược lại, token dễ dừng ở lớp giữa khi model đã đủ chắc. Khó ghép lô vì mỗi token dừng một chỗ; LayerSkip dùng các lớp đầu để **đoán** rồi cả model kiểm ([[speculative]]).
- **ALBERT** (2019): chia sẻ trọng số để tiết kiệm tham số.
- **Huginn / recurrent depth** (2025): lặp để "nghĩ" nhiều hơn khi chạy.
- **Mixture-of-Recursions, Ouro** (2025): mỗi token một số vòng; LoopLM.
- **GLM-5.4** (12/2026): model lớn đầu tiên của Z.ai theo kiểu này. 26 lớp chạy một lần, **28 lớp chạy hai lần**, 24 lớp chạy một lần: 78 lớp lưu trữ, 106 lần áp dụng lớp.
- **Inkling 2 Mini** (11/2026): 24 lớp lưu trữ, 12 lớp giữa chạy **3 lần**, thành 48 lần áp dụng. Đo trên một máy DGX Spark (theo [Raschka](https://magazine.sebastianraschka.com/p/roundup-looped-transformers-qwen4)): 1, 2, 3 vòng cho 68; 48,6; 37,8 token/giây, tức mỗi vòng thêm khoảng 6 ms.

**Lặp hay xếp thêm lớp?** Saunshi 2025 so cùng lượng phép tính: 12 lớp chạy hai lần đạt 34,3% ở toán đố, còn 24 lớp thường đạt 29,3%, dù bản lặp có perplexity **kém hơn** (7,90 so với 7,40) và thua ở hỏi đáp kiến thức. Độ sâu giúp **suy luận**; tham số giúp **nhớ**.

**Được gì:** suy luận nhiều bước ngay trong trạng thái ẩn thay vì viết ra chữ. **Mất gì:** phép tính tăng theo số vòng; KV cache có thể tăng theo vòng nếu không khéo (GLM-5.4 dùng cửa sổ 128 token ở vòng hai và dùng lại danh sách token đã chọn); chuỗi suy nghĩ viết ra có thể không còn phản ánh hết phép tính bên trong, một vấn đề cho giám sát an toàn.

```python
def looped(x, prelude, loop, coda, rounds):
    calls = 0
    for f in prelude: x = x + f(x); calls += 1
    for _ in range(rounds):
        for f in loop: x = x + f(x); calls += 1            # the same weights again
    for f in coda: x = x + f(x); calls += 1
    return x, calls
layer = lambda: (lambda W: lambda x: .1 * np.tanh(x @ W))(rng.normal(0, .125, (64, 64)))
stack = [[layer() for _ in range(n)] for n in (26, 28, 24)]
for r in (1, 2): print(f"rounds={r}: stored layers {sum(map(len, stack))}, applied {looped(rng.normal(size=64), *stack, r)[1]}")
```

::more Vì sao model lặp hay nổ khi huấn luyện?::

Bỏ qua phần phi tuyến, mỗi vòng là $h\leftarrow Ah+Be$. Lặp $T$ vòng thì có $A^T$: trị riêng lớn nhất từ 1 trở lên là trạng thái phình mãi. **Parcae** ([Together AI, 4/2026](https://www.together.ai/blog/parcae)) ràng buộc để trị riêng luôn dưới 1, và báo cáo model 770M ngang model thường 1,3B học cùng dữ liệu. Đây là cùng một bài toán với RNN ở [[rnn]], chỉ khác là lặp theo **độ sâu** thay vì theo thời gian.

```python
import numpy as np
rng = np.random.default_rng(0); d = 16; R = rng.normal(size=(d, d)); R /= np.abs(np.linalg.eigvals(R)).max(); W = rng.normal(size=(d, d)) / d ** .5; e = rng.normal(size=d)
def loop(rho, rounds):                                                         # h <- A h + e + (a bounded stand-in for the transformer blocks)
    h = np.zeros(d); size = []
    for _ in range(rounds): h = rho * R @ h + e + np.tanh(W @ h); size.append(np.linalg.norm(h))
    return size
for rho in (.5, .9, 1., 1.1): s = loop(rho, 64); print(f"largest eigenvalue {rho:.1f}: size of the state after 4, 16, 64 loops: {s[3]:8.1f} {s[15]:8.1f} {s[63]:10.1f}")
```

::end::

```quiz
Q: Vì sao mHC cần ma trận ngẫu nhiên kép?
A: Chuẩn phổ không vượt 1 và tập này đóng với phép nhân, nên tích qua mọi lớp không bùng nổ.
Q: Sinkhorn–Knopp làm gì?
A: Luân phiên chuẩn hóa cột và hàng của một ma trận dương cho tới khi mọi tổng hàng và cột bằng 1.
Q: AttnRes thay đổi phép cộng residual thế nào?
A: Thay trọng số cố định 1 bằng trọng số softmax trên đầu ra của các lớp trước, phụ thuộc nội dung.
Q: GLM-5.4 có 78 lớp lưu trữ nhưng 106 lần chạy lớp. Tính lại xem.
A: $26+28\cdot2+24=106$.
Q: Transformer lặp có giảm chi phí tính toán không?
A: Không. Nó tiết kiệm tham số (bộ nhớ trọng số), còn phép tính tăng theo số vòng.
```
