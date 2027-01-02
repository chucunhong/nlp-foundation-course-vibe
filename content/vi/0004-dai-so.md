---
id: dai-so
title: Đại số tuyến tính cho NLP: vector, chiếu, SVD, hạng thấp
part: 0
level: 1
minutes: 30
---
Bốn ý trong bài này xuất hiện lại khắp khóa học: tích vô hướng đo độ giống, nhân ma trận là biến đổi, SVD tìm hướng quan trọng, và hạng thấp cho phép nén.

## Tích vô hướng và cosine

$a\cdot b=\sum_i a_ib_i=\|a\|\|b\|\cos\theta$. Nó lớn khi hai vector cùng hướng, bằng 0 khi vuông góc. **Cosine similarity** bỏ độ dài: $\cos\theta=\frac{a\cdot b}{\|a\|\|b\|}$. Nếu mọi vector đã chuẩn hóa về độ dài 1 thì ba cách xếp hạng (dot, cosine, khoảng cách Euclid) cho cùng thứ tự, vì $\|a-b\|^2=2-2a\cdot b$.

::math::
**Nghĩa.** $\|a\|$ là độ dài của $a$, $\theta$ là góc giữa hai vector. Cosine bằng 1 khi cùng hướng, 0 khi vuông góc, $-1$ khi ngược hướng.

**Vì sao.** Vector dài cho tích vô hướng lớn dù hướng không hợp lắm. Chia cho hai độ dài là bỏ phần "to nhỏ", chỉ còn hỏi hướng. Tài liệu dài và tài liệu ngắn nhờ vậy so được với nhau.

**Ví dụ.** $a=(3,4)$ dài 5. Với $b=(6,8)$ dài 10: $\frac{50}{5\cdot10}=1$, cùng hướng dù to gấp đôi. Với $(4,3)$: $\frac{24}{25}=0{,}96$. Với $(4,-3)$: $0$.
::endmath::

Attention, tìm kiếm dense, CLIP, reward của contrastive learning: tất cả đều là tích vô hướng.

## Nhân ma trận: ba cách nhìn

Với $C=AB$:

1. $C_{ij}$ là tích vô hướng của hàng $i$ và cột $j$: bảng độ giống. ($QK^\top$ trong attention.)
2. Mỗi hàng của $C$ là **tổng có trọng số** các hàng của $B$: trộn thông tin. ($\text{softmax}(\cdot)V$.)
3. $C=\sum_k a_kb_k^\top$: tổng các ma trận hạng 1. (LoRA, FFN như bộ nhớ key–value.)

```python
import numpy as np
A = np.array([[.9, .1, 0.], [0., .5, .5]])          # mixing weights, each row sums to 1
B = np.array([[1., 0.], [0., 1.], [2., 2.]])        # three row vectors to be mixed
by_dot   = np.array([[A[i] @ B[:, j] for j in range(2)] for i in range(2)])
by_mix   = np.array([sum(A[i, k] * B[k] for k in range(3)) for i in range(2)])
by_rank1 = sum(np.outer(A[:, k], B[k]) for k in range(3))
print(A @ B)
assert np.allclose(by_dot, A @ B) and np.allclose(by_mix, A @ B) and np.allclose(by_rank1, A @ B)
```

::play lowrank::

## SVD và hạng thấp

Mọi ma trận viết được thành $M=U\Sigma V^\top$: xoay, co giãn theo từng trục, rồi xoay. Giữ $r$ giá trị kỳ dị lớn nhất cho **xấp xỉ hạng $r$ tốt nhất** (định lý Eckart–Young).

::math::
**Nghĩa.** Đọc từ phải sang trái: $V^\top$ xoay đầu vào, $\Sigma$ kéo dãn từng trục (các số trên đường chéo là **giá trị kỳ dị**), $U$ xoay kết quả ra vị trí cuối.

**Vì sao.** Tách như vậy thì thấy ngay trục nào quan trọng: số kéo dãn lớn là hướng chứa nhiều thông tin, số gần 0 là hướng bỏ đi cũng không ai biết. Xoay không làm đổi độ dài, nên sai số khi bỏ một trục chính là số kéo dãn của nó.

**Ví dụ.** $M=\begin{pmatrix}3&0\\0&0{,}1\end{pmatrix}$ kéo trục ngang 3 lần, trục dọc 0,1 lần. Giữ hạng 1 là bỏ số 0,1: sai số đúng 0,1, trong khi phần chính vẫn còn nguyên.
::endmath::

Một ma trận $d\times d$ có $d^2$ số; dạng hạng $r$ là $AB$ với $2dr$ số. Với $d=4096, r=16$: 16,8 triệu còn 131 nghìn, ít hơn 128 lần. Đây là toàn bộ lý do LoRA rẻ.

```python
rng = np.random.default_rng(0)
true = rng.normal(size=(60, 3)) @ rng.normal(size=(3, 40))     # hidden rank 3
M = true + 0.1 * rng.normal(size=(60, 40))
U, S, Vt = np.linalg.svd(M, full_matrices=False)
for r in (1, 2, 3, 10):
    approx = U[:, :r] * S[:r] @ Vt[:r]
    print(f"rank {r:2d}: error to data {np.linalg.norm(M - approx):6.2f}, error to hidden truth {np.linalg.norm(true - approx):6.2f}")
```

Hạng 3 gần sự thật nhất: thêm hạng chỉ học thêm nhiễu.

## Không gian nhiều chiều cư xử lạ

- Hai vector ngẫu nhiên trong $d$ chiều gần như **vuông góc**: cosine có độ lệch chuẩn khoảng $1/\sqrt d$. Nhờ vậy một dòng residual $d$ chiều chứa được rất nhiều đặc trưng gần trực giao (**superposition**).
- Tích vô hướng của hai vector có thành phần phương sai 1 có phương sai $d$. Đó là lý do attention chia $\sqrt{d_k}$.
- **Johnson–Lindenstrauss**: chiếu ngẫu nhiên xuống $O(\log n/\epsilon^2)$ chiều vẫn giữ khoảng cách giữa $n$ điểm. Nền tảng của LSH, RaBitQ, TurboQuant.

```python
for d in (4, 64, 4096):
    a, b = rng.normal(size=(2, 2000, d))
    dot = (a * b).sum(1); cos = dot / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    print(f"d={d:5d}  var(dot)={dot.var():8.1f}  std(cos)={cos.std():.4f}  1/sqrt(d)={d ** -.5:.4f}")
```

```quiz
Q: Khi nào xếp hạng theo dot, cosine và khoảng cách Euclid cho cùng thứ tự?
A: Khi mọi vector có cùng độ dài, ví dụ đã chuẩn hóa về 1: $\|a-b\|^2=2-2a\cdot b$.
Q: Trong $\text{softmax}(QK^\top)V$, phép nhân nào là "bảng độ giống", phép nào là "trộn"?
A: $QK^\top$ là bảng độ giống; nhân với $V$ là tổng có trọng số các hàng của $V$.
Q: Ma trận 4096×4096 viết dạng hạng 16 cần bao nhiêu số?
A: $2\cdot4096\cdot16=131.072$, ít hơn 128 lần.
Q: Vì sao mô hình nhét được nhiều đặc trưng hơn số chiều?
A: Trong không gian nhiều chiều, các hướng ngẫu nhiên gần như vuông góc nên chỉ nhiễu nhẹ lẫn nhau (superposition).
```
