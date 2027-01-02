---
id: ky-hieu
title: Đọc ký hiệu toán: bộ chữ cái cho cả khóa học
part: 0
level: 1
minutes: 30
prereq: ban-do
---
Công thức toán là một câu văn viết tắt. Không hiểu nó thường không phải vì kém toán, mà vì chưa ai dạy **cách đọc**. Bài này dạy đúng bấy nhiêu ký hiệu dùng trong khóa. Không cần học thuộc: đọc một lần, rồi quay lại tra khi cần.

## Ba câu hỏi trước mọi công thức

1. **Nghĩa:** vế trái là đại lượng gì, mỗi chữ cái là gì?
2. **Vì sao:** vì sao lại nhân chứ không cộng, vì sao có $\log$, vì sao phải chia?
3. **Ví dụ:** thay vài số nhỏ vào, ra bao nhiêu? Nếu tăng một số thì kết quả tăng hay giảm?

Từ đây về sau, dưới mỗi công thức lớn có một khung **Hiểu công thức** trả lời đúng ba câu này.

## Cộng dồn và nhân dồn

| Viết | Đọc | Ví dụ |
|---|---|---|
| $\sum_i x_i$ | cộng mọi $x_i$ lại | $x=(2,3,5)$ cho $10$ |
| $\prod_i x_i$ | nhân mọi $x_i$ với nhau | $(2,3,5)$ cho $30$ |
| $\frac1n\sum_i x_i$ hoặc $\bar x$ | trung bình cộng | $10/3\approx3{,}33$ |
| $\mathbb E[x]$ hoặc $E[x]$ | trung bình có trọng số là xác suất | trúng 10 đồng với xác suất 0,2: $E=2$ |
| $\max_i x_i$ | số lớn nhất | $5$ |
| $\arg\max_i x_i$ | số lớn nhất nằm **ở đâu** | vị trí thứ 3 |

Chữ nhỏ bên dưới ($i$, $t$, $x\in V$) chỉ nói "chạy qua những cái nào". Đó là vòng lặp `for`.

```python
x = [2, 3, 5]
total = 0
for v in x: total += v                                  # the sum sign: add up in a loop
prod = 1
for v in x: prod *= v                                   # the product sign: multiply in a loop
print("sum", total, " product", prod, " mean", round(total / len(x), 2), " max", max(x), " argmax", x.index(max(x)))
values, probs = [10, 0], [0.2, 0.8]
print("expected value", sum(p * v for p, v in zip(probs, values)))
```

## Hàm mũ và logarit: hai phép ngược nhau

$e^x$ biến mọi số thành số **dương**; tăng $x$ thêm 1 thì kết quả gấp $e\approx2{,}718$ lần. $\log$ làm ngược lại: hỏi "phải mũ bao nhiêu?". Ví dụ $\log_2 8=3$ vì $2^3=8$. $\ln$ là $\log$ cơ số $e$; trong khóa, $\log$ không ghi cơ số thường là $\ln$, và khi nói "bit" thì là $\log_2$.

Tính chất quan trọng nhất của $\log$:

$$\log(a\cdot b)=\log a+\log b$$

::math::
**Nghĩa.** Logarit của một **tích** bằng **tổng** các logarit.

**Vì sao.** Mũ thì cộng khi nhân: $2^3\cdot2^2=2^{3+2}$. $\log$ đọc ra chính số mũ, nên nó cũng cộng.

**Ví dụ.** $\log_2(8\cdot4)=\log_2 32=5$, và $\log_2 8+\log_2 4=3+2=5$. Lợi ích thật: xác suất của câu 100 từ là tích 100 số nhỏ, cỡ $10^{-200}$, máy tính dùng số 32 bit sẽ làm tròn thành 0. Cộng 100 logarit thì chỉ ra khoảng $-460$, rất dễ xử lý.
::endmath::

```python
import math
p = [0.01] * 200                                        # 200 words, each with probability 1%
product = 1.0
for q in p: product *= q
print("product of probabilities:", product, "  sum of logs:", round(sum(math.log(q) for q in p), 1))
```

Tích đã thành 0 dù xác suất thật không phải 0. Vì vậy hầu như mọi loss trong khóa đều có $\log$.

## Xác suất

- $P(A)$: xác suất $A$ xảy ra, từ 0 đến 1.
- $P(A\mid B)$: xác suất của $A$ **khi đã biết** $B$. Trong 10 ngày có mây thì 6 ngày mưa: $P(\text{mưa}\mid\text{mây})=0{,}6$.
- $x\sim p$: $x$ được **rút ngẫu nhiên** theo phân phối $p$.
- $\propto$: "tỉ lệ với". $P\propto(2,3,5)$ nghĩa là chia cho tổng 10, được $0{,}2;0{,}3;0{,}5$.
- Dấu mũ trên đầu, $\hat y$: giá trị **ước lượng** hay **dự đoán**, khác với $y$ thật.

## Vector và ma trận

**Vector** là một danh sách số, ví dụ $q=(1,2)$. **Ma trận** là một bảng số.

**Tích vô hướng** nhân từng cặp rồi cộng lại, đo hai vector có cùng hướng không:

$$q\cdot k=\sum_i q_ik_i$$

::math::
**Nghĩa.** Hai danh sách dài bằng nhau: nhân số thứ nhất với số thứ nhất, thứ hai với thứ hai, rồi cộng hết. Còn viết là $q^\top k$.

**Vì sao.** Hai số cùng dấu thì tích dương, trái dấu thì tích âm. Hai vector giống nhau ở nhiều chỗ sẽ gom được tổng lớn, nên con số này đo độ hợp.

**Ví dụ.** $q=(1,2)$, $k=(3,1)$: $1\cdot3+2\cdot1=5$, khá hợp. $k=(-3,-1)$: $-5$, ngược hẳn. $k=(2,-1)$: $0$, không liên quan.
::endmath::

| Viết | Đọc |
|---|---|
| $A^\top$ | xoay bảng: hàng thành cột |
| $AB$ | mỗi hàng của $A$ tích vô hướng với mỗi cột của $B$ |
| $A\in\mathbb R^{3\times2}$ | bảng số thực có 3 hàng, 2 cột |
| $a\odot b$ | nhân **từng ô**, không cộng lại |
| $\lVert x\rVert$ | độ dài của vector: căn của tổng bình phương |
| $I$ | ma trận đơn vị: nhân vào không đổi gì |

```python
import numpy as np
q, k = np.array([1, 2]), np.array([3, 1])
print("dot", q @ k, "  elementwise", q * k, "  length of k", round(float(np.linalg.norm(k)), 2))
A, B = np.array([[1, 2], [3, 4], [5, 6]]), np.array([[1, 0, 2], [0, 1, 1]])
print("shapes", A.shape, "times", B.shape, "gives", (A @ B).shape); print(A @ B)      # inner sizes must match: 2 and 2
```

Mẹo kiểm tra: nhân $(3\times\mathbf2)$ với $(\mathbf2\times3)$ thì hai số ở giữa phải bằng nhau, kết quả lấy hai số ở ngoài.

## Hàm $\sigma$: từ điểm số đến xác suất

$$\sigma(x)=\frac{1}{1+e^{-x}}$$

::math::
**Nghĩa.** Biến một điểm số bất kỳ thành số nằm giữa 0 và 1, đọc được như xác suất.

**Vì sao.** Điểm rất lớn thì $e^{-x}$ gần 0, kết quả gần 1. Điểm rất âm thì $e^{-x}$ khổng lồ, kết quả gần 0. Điểm 0 thì $e^0=1$, ra đúng một nửa: chưa nghiêng về đâu.

**Ví dụ.** $\sigma(0)=0{,}5$; $\sigma(2)=0{,}88$; $\sigma(-2)=0{,}12$. Hai số cuối cộng lại bằng 1, vì $\sigma(-x)=1-\sigma(x)$.
::endmath::

Khi có nhiều lựa chọn thay vì hai, bản mở rộng của nó là softmax ([[xac-suat]]).

## Đạo hàm và gradient: nên đi hướng nào?

$\frac{\partial L}{\partial w}$ trả lời: **tăng $w$ một chút thì $L$ đổi bao nhiêu lần chút ấy?** Dương là $L$ tăng theo, âm là $L$ giảm. $\nabla L$ là danh sách đạo hàm theo mọi tham số, tức hướng dốc lên mạnh nhất. Muốn loss giảm thì đi ngược lại:

$$w\leftarrow w-\eta\,\frac{\partial L}{\partial w}$$

::math::
**Nghĩa.** $\leftarrow$ là "thay bằng". $\eta$ là cỡ bước chân (tốc độ học). Mỗi lần, dịch $w$ một bước ngược chiều dốc.

**Vì sao.** Dấu trừ vì đạo hàm chỉ lên dốc, còn ta muốn xuống. $\eta$ nhỏ vì đạo hàm chỉ đúng ở ngay quanh chỗ đang đứng; bước quá dài sẽ nhảy qua đáy.

**Ví dụ.** $L=(w-3)^2$, đáy ở $w=3$. Đang ở $w=0$: đạo hàm $2(0-3)=-6$. Với $\eta=0{,}1$: $w=0+0{,}6=0{,}6$. Bước sau: đạo hàm $-4{,}8$, $w=1{,}08$. Tiến dần về 3.
::endmath::

```python
w, eta = 0.0, 0.1
for step in range(1, 21):
    h = 1e-6; slope = (((w + h) - 3) ** 2 - (w - 3) ** 2) / h      # the derivative, measured by nudging w a little
    w -= eta * slope
    if step in (1, 2, 5, 10, 20): print(f"step {step:2d}  slope {slope:6.2f}  w = {w:.3f}")
```

## Bảng tra nhanh

| Chữ | Thường dùng cho |
|---|---|
| $\theta$, $w$, $W$ | tham số model học được |
| $\eta$ | tốc độ học |
| $L$, $\mathcal L$ | loss, càng nhỏ càng tốt |
| $\pi$ | chính sách: model xem như người ra quyết định |
| $d$, $n$, $V$ | số chiều, độ dài chuỗi, cỡ từ vựng |
| $T$, $\tau$ | nhiệt độ (có lúc $T$ là độ dài hay số bước, xem câu văn quanh đó) |
| $\lambda$, $\beta$, $\alpha$ | núm chỉnh: cân giữa hai phần |
| $\epsilon$ | một số rất nhỏ |
| $\lvert A\rvert$ | số phần tử của tập $A$, hoặc trị tuyệt đối nếu là số |
| $[\ldots]$ quanh một điều kiện | 1 nếu đúng, 0 nếu sai |
| $O(n^2)$ | công việc tăng cỡ $n^2$: $n$ gấp đôi, việc gấp bốn |

```quiz
Q: $\sum_{i=1}^{3} i^2$ bằng bao nhiêu?
A: $1+4+9=14$.
Q: $\max$ và $\arg\max$ khác nhau thế nào?
A: $\max$ cho giá trị lớn nhất, $\arg\max$ cho vị trí của nó.
Q: Vì sao người ta cộng log xác suất thay vì nhân xác suất?
A: Tích của nhiều số nhỏ bị máy làm tròn thành 0. Log biến tích thành tổng, nên con số vẫn dễ xử lý và thứ tự hơn kém không đổi.
Q: $(1,2)\cdot(4,-2)$ bằng bao nhiêu, và nói lên điều gì?
A: $4-4=0$: hai vector vuông góc, không liên quan.
Q: Đạo hàm của loss theo $w$ là $+5$. Nên tăng hay giảm $w$?
A: Giảm, vì tăng $w$ làm loss tăng.
Q: $P\propto(1,1,2)$ thì xác suất thứ ba là bao nhiêu?
A: $2/(1+1+2)=0{,}5$.
```
