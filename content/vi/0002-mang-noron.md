---
id: mang-noron
title: Mạng nơ-ron và lan truyền ngược
part: 0
level: 1
minutes: 45
prereq: xac-suat
---
Transformer có hàng tỷ tham số, nhưng cách học của nó vẫn là quy tắc đạo hàm hàm hợp. Hiểu chắc bài này thì mọi "loss.backward()" về sau không còn bí ẩn.

## Một nơ-ron, một lớp

Một lớp tuyến tính nhận vector $x$ và trả về $z = Wx + b$. Mỗi hàng của $W$ là một "mẫu" được so khớp với $x$ bằng tích vô hướng. Chồng nhiều lớp tuyến tính vẫn chỉ là một lớp tuyến tính, nên giữa chúng phải có **hàm kích hoạt** phi tuyến.

| Hàm | Công thức | Ghi chú |
|---|---|---|
| Sigmoid | $1/(1+e^{-z})$ | dùng làm cổng (LSTM, GLU); bão hòa nên gradient nhỏ |
| Tanh | $(e^z-e^{-z})/(e^z+e^{-z})$ | tâm tại 0, dùng trong RNN |
| ReLU | $\max(0,z)$ | rẻ, có thể "chết" khi luôn âm |
| GELU | $z\,\Phi(z)$ | BERT, GPT-2 |
| SiLU/Swish | $z\,\sigma(z)$ | nhánh cổng của SwiGLU trong LLaMA |

## Lan truyền ngược là kế toán

Xét $L = (wx + b - y)^2$ với $w=2, x=3, b=1, y=5$.

- Đi xuôi: $u=wx=6$, $v=u+b=7$, $e=v-y=2$, $L=e^2=4$.
- Đi ngược: $\frac{\partial L}{\partial e}=2e=4$; $e$ cộng từ $v$ nên $\frac{\partial L}{\partial v}=4$; suy ra $\frac{\partial L}{\partial b}=4$, $\frac{\partial L}{\partial w}=4\cdot x=12$.

Mỗi phép tính chỉ cần biết đạo hàm **cục bộ** của nó. Đạo hàm toàn phần là tích các đạo hàm cục bộ dọc đường đi; nếu một biến đi theo nhiều đường thì **cộng** lại.

```python
import math

class Value:
    """A number that remembers how it was computed, so gradients can flow back."""
    def __init__(self, data, parents=(), backward=lambda: None):
        self.data, self.grad, self.parents, self._backward = data, 0.0, parents, backward

    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o); out = Value(self.data + o.data, (self, o))
        def back(): self.grad += out.grad; o.grad += out.grad
        out._backward = back; return out

    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o); out = Value(self.data * o.data, (self, o))
        def back(): self.grad += o.data * out.grad; o.grad += self.data * out.grad
        out._backward = back; return out

    def tanh(self):
        t = math.tanh(self.data); out = Value(t, (self,))
        def back(): self.grad += (1 - t * t) * out.grad
        out._backward = back; return out

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if v not in seen:
                seen.add(v); [visit(p) for p in v.parents]; order.append(v)
        visit(self); self.grad = 1.0
        for v in reversed(order): v._backward()

w, b = Value(2.0), Value(1.0)
e = w * 3.0 + b + (-5.0)
L = e * e
L.backward()
print("L =", L.data, " dL/dw =", w.grad, " dL/db =", b.grad)
assert (L.data, w.grad, b.grad) == (4, 12, 4)
```

::play xor::

PyTorch làm đúng điều này, chỉ khác là mỗi nút là một tensor.

## Mạng hai lớp học XOR

XOR không tách được bằng một đường thẳng, nên một lớp tuyến tính bất lực. Đây là phiên bản ma trận, tự viết gradient:

```python
import numpy as np
rng = np.random.default_rng(1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float); Y = np.array([0, 1, 1, 0])
W1, b1 = rng.normal(size=(2, 8)), np.zeros(8)
W2, b2 = rng.normal(size=(8, 2)) * .1, np.zeros(2)

for step in range(2000):
    H = np.tanh(X @ W1 + b1)                       # forward, (4, 8)
    Z = H @ W2 + b2
    P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    loss = -np.log(P[range(4), Y]).mean()
    dZ = P.copy(); dZ[range(4), Y] -= 1; dZ /= 4   # softmax + cross-entropy: gradient is (p - y)
    dH = dZ @ W2.T * (1 - H ** 2)
    for param, grad in ((W2, H.T @ dZ), (b2, dZ.sum(0)), (W1, X.T @ dH), (b1, dH.sum(0))):
        param -= 0.5 * grad
print("loss", round(loss, 4), "predictions", P.argmax(1))
assert (P.argmax(1) == Y).all()
```

> **Công thức đáng nhớ nhất:** gradient của softmax + cross-entropy theo logit là $p - y$. Mô hình đẩy logit đúng lên và kéo các logit khác xuống, tỉ lệ với xác suất nó đang gán sai.

## Kiểm tra gradient

Khi tự viết backward, hãy so với sai phân số: $\frac{f(w+h)-f(w-h)}{2h}$ với $h\approx10^{-5}$. Lệch tương đối dưới $10^{-6}$ là đúng.

## Khởi tạo và chuẩn hóa

Nếu trọng số quá lớn, tín hiệu phình ra qua từng lớp; quá nhỏ thì tắt dần.

- **Xavier/Glorot**: phương sai $\frac{2}{n_{in}+n_{out}}$, hợp với tanh.
- **He/Kaiming**: phương sai $\frac{2}{n_{in}}$, hợp với ReLU vì nửa đầu ra bị cắt.
- **GPT-2**: chia thêm $\sqrt{2L}$ ở các phép chiếu ghi vào dòng residual, vì có $2L$ lần cộng.
- **muP**: chọn thang khởi tạo và learning rate theo bề rộng để siêu tham số chuyển được từ model nhỏ sang lớn.

## Chống học vẹt

**Dropout** tắt ngẫu nhiên một phần nơ-ron khi huấn luyện. **Weight decay** kéo trọng số về 0. **Early stopping** dừng khi loss validation tăng. LLM pretrain thường bỏ dropout vì dữ liệu gần như chỉ đi qua một lần.

```quiz
Q: Vì sao cần hàm kích hoạt phi tuyến giữa các lớp?
A: Vì tích các ma trận vẫn là một ma trận: không có phi tuyến thì mạng sâu chỉ tương đương một lớp tuyến tính.
Q: Gradient của softmax + cross-entropy theo logit bằng gì?
A: $p-y$: xác suất dự đoán trừ nhãn one-hot.
Q: Một biến được dùng ở hai nơi trong đồ thị. Gradient của nó tính thế nào?
A: Cộng gradient từ cả hai đường. Đó là lý do code dùng `+=` và phải xóa gradient trước mỗi bước.
Q: Vì sao GPT-2 chia thêm $\sqrt{2L}$ khi khởi tạo?
A: Dòng residual nhận $2L$ lần cộng; chia như vậy giữ phương sai tổng không tăng theo độ sâu.
```
