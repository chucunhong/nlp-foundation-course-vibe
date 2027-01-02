---
id: khai-quat
title: Vì sao mạng lớn khái quát được: double descent, grokking, NTK, muP
part: 0
level: 3
minutes: 40
prereq: toi-uu dai-so
---
Sách thống kê cũ nói: nhiều tham số hơn dữ liệu thì học vẹt. LLM có hàng trăm tỷ tham số mà vẫn khái quát. Bài này gom các mảnh giải thích, và nói rõ mảnh nào đã chắc, mảnh nào còn tranh cãi.

## Lệch và phương sai

$$E[(y-\hat f)^2]=\underbrace{(\text{lệch})^2}_{\text{quá đơn giản}}+\underbrace{\text{phương sai}}_{\text{quá nhạy với mẫu}}+\text{nhiễu}$$

::math::
**Nghĩa.** $\hat f$ là dự đoán của model, $y$ là đáp án. Lỗi trung bình gồm ba phần: **đoán lệch hẳn về một phía**, **đoán thay đổi theo mẫu học được**, và nhiễu không ai tránh được.

**Vì sao.** Hình dung ngắm bắn: lệch là cả chùm đạn nằm xa tâm, phương sai là đạn tản rộng. Hai lỗi độc lập nên bình phương của chúng cộng được với nhau.

**Ví dụ.** Đáp án là 10. Học trên ba bộ dữ liệu khác nhau, model đoán 7, 8, 9. Trung bình 8 nên lệch² $=4$; các lần đoán tản quanh 8 với phương sai 0,67. Thêm nhiễu 1: tổng 5,67.
::endmath::

Hình chữ U kinh điển: tăng độ phức tạp thì lệch giảm, phương sai tăng. Đúng, nhưng chỉ là **nửa bên trái** của bức tranh.

## Cận khái quát: từ mẫu tới sự thật

**Hoeffding**: đo tỉ lệ đúng $\hat p$ trên $n$ mẫu độc lập thì $P(|\hat p-p|>\varepsilon)\le2e^{-2n\varepsilon^2}$. Nếu **chọn** mô hình tốt nhất trong $|\mathcal H|$ mô hình bằng chính dữ liệu đó, phải bảo đảm cho mọi mô hình cùng lúc:

$$\varepsilon=\sqrt{\frac{\ln(2|\mathcal H|/\delta)}{2n}}$$

::math::
**Nghĩa.** $\varepsilon$ là khoảng cách lớn nhất giữa điểm đo và điểm thật, đúng với xác suất $1-\delta$. $n$ là số mẫu, $|\mathcal H|$ là số mô hình đem ra chọn.

**Vì sao.** Theo Hoeffding, mỗi mô hình có xác suất bị đo sai nhiều là $2e^{-2n\varepsilon^2}$. Có $|\mathcal H|$ mô hình thì cộng lại tối đa $|\mathcal H|$ lần. Đặt tổng đó bằng $\delta$ rồi giải ra $\varepsilon$.

**Ví dụ.** Một mô hình, $\delta=0{,}05$: $n=100$ cho $\varepsilon=0{,}136$; $n=400$ cho $0{,}068$. Muốn sai số giảm một nửa phải có gấp **bốn** lần mẫu.
::endmath::

**Tính tay:** $n=1000,\delta=0{,}05$. Một mô hình: $\varepsilon=\sqrt{\ln40/2000}=0{,}043$. Chọn trong 20: $\sqrt{\ln800/2000}=0{,}058$. Giá của việc chọn chỉ tăng theo **log**.

- Lớp vô hạn: thay $\ln|\mathcal H|$ bằng **chiều VC** (số điểm lớn nhất gán nhãn kiểu gì cũng khớp được; đường thẳng trong mặt phẳng: 3) hoặc **độ phức tạp Rademacher** (khớp nhiễu ngẫu nhiên giỏi tới đâu). Khung này gọi là **PAC**: *có lẽ* (xác suất $1-\delta$) *gần đúng* (sai số $\varepsilon$).
- Với mạng sâu, các cận này **rỗng**: Zhang 2016 cho mạng học thuộc nhãn ngẫu nhiên đạt 100%, nên lớp hàm quá giàu và cận vượt 1. Thứ quyết định không phải lớp hàm mà là nghiệm nào được chọn. **PAC-Bayes** và cận theo độ nén (model nén được càng nhỏ thì cận càng chặt) cho con số có nghĩa hơn.

## Double descent

Tăng tiếp số tham số $p$ qua điểm **vừa khít** ($p=n$, sai số huấn luyện vừa chạm 0), sai số kiểm tra vọt lên rồi **giảm lần hai**. Tại $p=n$ chỉ có đúng một nghiệm khớp mọi điểm, kể cả nhiễu, nên trọng số khổng lồ. Khi $p>n$ có vô số nghiệm khớp; gradient descent từ 0 chọn nghiệm **chuẩn nhỏ nhất**, mượt hơn.

```python
import numpy as np
rng = np.random.default_rng(0); n, d = 60, 12
def trial(p, ridge=0.):
    w = rng.normal(size=d); F = rng.normal(size=(d, p)) / d ** .5
    X, Xt = rng.normal(size=(n, d)), rng.normal(size=(500, d)); phi = lambda X: np.maximum(X @ F, 0) / p ** .5       # random ReLU features
    y = X @ w / d ** .5 + .3 * rng.normal(size=n); A = phi(X)
    c = np.linalg.pinv(A) @ y if not ridge else A.T @ np.linalg.solve(A @ A.T + ridge * np.eye(n), y)                 # pinv = minimum-norm solution; ridge in its small n x n form
    return np.mean((A @ c - y) ** 2), np.mean((phi(Xt) @ c - Xt @ w / d ** .5) ** 2), np.linalg.norm(c)
print("  p    train    test   |weights|   test with ridge")
for p in (5, 20, 40, 60, 80, 150, 600, 2000):
    tr, te, nm = np.median([trial(p) for _ in range(9)], 0); r = np.median([trial(p, .02)[1] for _ in range(9)])
    print(f"{p:4d}  {tr:6.3f}  {te:7.3f}  {nm:8.1f}   {r:7.3f}")
```

::play descent::

Nhìn cột chuẩn trọng số: đỉnh sai số trùng đỉnh chuẩn. Một chút điều chuẩn (ridge) **xóa** cái đỉnh. Nên bài học không phải "to luôn tốt" mà là "độ phức tạp thật đo bằng chuẩn, không bằng số tham số".

## Grokking

Trên phép cộng modulo, model đạt 100% tập huấn luyện sớm, còn tập kiểm tra nằm im rất lâu rồi **bỗng** lên 100% (Power 2022). Mổ mạng ra (Nanda 2023) thấy model học dần một thuật toán lượng giác **trong khi** vẫn dùng bản học vẹt; weight decay cuối cùng xóa bản học vẹt vì nó tốn chuẩn hơn. Bước nhảy trên đồ thị là phần nổi của một quá trình đều đặn.

## NTK: mạng rộng vô hạn là hồi quy kernel

Nếu mạng cực rộng (với cách khởi tạo chuẩn), mỗi trọng số gần như không đổi khi học, nên mạng hành xử như model **tuyến tính** quanh điểm khởi tạo với kernel $K(x,x')=\langle\nabla_\theta f(x),\nabla_\theta f(x')\rangle$. Đẹp vì chứng minh được hội tụ. Hạn chế: trong chế độ này **đặc trưng không được học**, trong khi học đặc trưng mới là điểm mạnh của mạng thật.

::math::
**Nghĩa.** $\nabla_\theta f(x)$ là danh sách "mỗi trọng số ảnh hưởng tới đầu ra tại $x$ bao nhiêu". $K(x,x')$ là tích vô hướng của hai danh sách đó: học ở $x'$ thì đầu ra tại $x$ đổi theo bao nhiêu.

**Vì sao.** Một bước gradient tại $x'$ dịch trọng số theo $\nabla f(x')$; đầu ra tại $x$ đổi theo $\nabla f(x)$ nhân với bước dịch ấy. Nhân hai thứ thì ra $K$. Hai câu dùng chung nhiều trọng số sẽ học lẫn nhau nhiều.

**Ví dụ.** Model $f=wx$: gradient theo $w$ là $x$, nên $K(2,3)=2\cdot3=6$. Đầu ra tại 3 thiếu 1, tốc độ học 0,01: đầu ra tại 2 tăng $0{,}01\cdot6=0{,}06$ dù chưa hề học ở đó.
::endmath::

## muP: chỉnh siêu tham số ở model nhỏ, dùng cho model lớn

Với Adam, mỗi bước mỗi trọng số dịch cỡ $\eta$ bất kể kích thước. Lớp ẩn có $n$ đầu vào thì đầu ra dịch cỡ $\eta n$: model càng rộng, cùng tốc độ học càng **quá tay**. **muP** đặt tốc độ học lớp ẩn $\propto1/n$ (và chỉnh lại lớp ra, khởi tạo) để mức thay đổi giữ nguyên; nhờ đó tốc độ học tối ưu ở model nhỏ dùng lại được.

```python
def shift(n, lr):                                                    # relative change of a hidden layer's output after one Adam-like step
    x = rng.normal(size=n); W = rng.normal(size=(n, n)) / n ** .5; g = np.outer(rng.normal(size=n), x)
    return np.linalg.norm(lr * np.sign(g) @ x) / np.linalg.norm(W @ x)
print("width   same lr   muP lr ~ 1/width")
for n in (64, 256, 1024): print(f"{n:5d}   {np.mean([shift(n, 1e-3) for _ in range(5)]):7.3f}   {np.mean([shift(n, 1e-3 * 64 / n) for _ in range(5)]):7.3f}")
```

## Bên trong lớp cuối: sụp đổ nơ-ron và nút thắt thông tin

- **Neural collapse** (Papyan 2020): huấn luyện bộ phân loại tiếp sau khi đã đúng 100%, các vector lớp cuối của cùng một nhãn **dồn về một điểm**, và các điểm trung bình của $C$ nhãn tản đều nhau hết mức (mọi cặp có cosine $-\frac1{C-1}$). Hệ quả thực tế: đặc trưng quá gọn cho nhãn cũ thì kém cho **việc mới**. LLM có hàng chục nghìn "nhãn" (token) trong vài nghìn chiều, không đủ chỗ để tản đều như vậy.
- **Nút thắt thông tin** (Tishby 1999): tìm bản nén $Z$ của $X$ giữ điều cần cho $Y$: cực tiểu $I(X;Z)-\beta I(Z;Y)$. Là khung nghĩ hay cho "nén nhưng không mất ý". Giả thuyết rằng mạng sâu *luôn* qua một pha nén khi học thì còn bị tranh cãi: kết quả phụ thuộc hàm kích hoạt và cách đo.

## Các mảnh khác

- **Thiên kiến ngầm**: SGD chọn nghiệm đơn giản trong vô số nghiệm khớp dữ liệu. Vùng "phẳng" thường khái quát tốt hơn (cơ sở của SAM), nhưng độ phẳng phụ thuộc cách viết tham số nên không phải lời giải đủ.
- **Vé số**: trong mạng lớn có mạng con thưa, huấn luyện riêng từ **đúng khởi tạo cũ** vẫn đạt điểm tương đương.
- **Học trong ngữ cảnh**: được xem như suy luận Bayes ngầm về "đang làm việc gì", hoặc như Transformer chạy gradient descent trong lượt tiến (chứng minh được cho hồi quy tuyến tính). Với LLM thật, đây vẫn là giả thuyết.
- **Năng lực trỗi dậy**: một phần do độ đo ([[pretrain]]).

| Mức chắc chắn | Nội dung |
|---|---|
| Chứng minh được | double descent ở hồi quy, NTK, nghiệm chuẩn nhỏ nhất |
| Lặp lại được | grokking trên bài toán nhỏ, muP, định luật tỉ lệ |
| Còn tranh luận | vì sao LLM khái quát, "phẳng = tốt", cơ chế ICL thật |

```quiz
Q: Vì sao sai số vọt lên đúng ở p = n?
A: Chỉ có một nghiệm khớp mọi điểm kể cả nhiễu, nên trọng số rất lớn và dự đoán rất nhạy.
Q: Khi p > n, gradient descent từ 0 chọn nghiệm nào?
A: Với model tuyến tính, nghiệm có chuẩn nhỏ nhất trong các nghiệm khớp dữ liệu.
Q: Grokking có thật là học "đột ngột"?
A: Bên trong, mạch tổng quát hình thành dần; điểm kiểm tra chỉ nhảy khi bản học vẹt bị weight decay loại bỏ.
Q: Vì sao với Adam, tốc độ học lớp ẩn nên giảm theo bề rộng?
A: Mỗi trọng số dịch cỡ cố định, n đầu vào cộng dồn nên đầu ra dịch cỡ n lần; chia cho n để giữ nguyên.
```
