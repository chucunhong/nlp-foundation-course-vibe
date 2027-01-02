---
id: quy-nguon
title: Truy nguồn dữ liệu và hình học của biểu diễn
part: 8
level: 3
minutes: 45
prereq: giai-thich dai-so
---
[[giai-thich]] hỏi "bên trong model đang tính gì". Bài này hỏi hai câu bên cạnh: **câu trả lời này đến từ mẫu huấn luyện nào**, và **không gian vector của model có hình dạng gì**.

## Nếu bỏ mẫu này thì sao?

Cách chắc chắn nhất là bỏ mẫu $i$, huấn luyện lại, đo thay đổi (**leave-one-out**). Quá đắt. **Hàm ảnh hưởng** (Koh & Liang 2017) xấp xỉ bằng một bước Newton:

$$\Delta L_{test}\approx\frac1n\,\nabla L_{test}^\top H^{-1}\nabla L_i$$

::math::
**Nghĩa.** Lỗi ở câu kiểm tra sẽ đổi bao nhiêu nếu **bỏ mẫu $i$**? $\nabla L_i$ là hướng mẫu $i$ kéo trọng số, $H^{-1}$ là chỗ đó dễ hay khó xê dịch, $\nabla L_{test}$ là câu kiểm tra nhạy với hướng nào.

**Vì sao.** Bỏ một mẫu trong $n$ mẫu chỉ làm trọng số nhúc nhích chút ít, nên xấp xỉ bằng một đường thẳng là đủ. Thung lũng dốc đứng ($H$ lớn) thì trọng số khó xê dịch, ảnh hưởng nhỏ.

**Ví dụ.** Dùng số đơn: $\nabla L_i=2$, $H=4$, $\nabla L_{test}=3$, $n=100$: $\frac{3\cdot2}{4\cdot100}=+0{,}015$. Bỏ mẫu này thì lỗi tăng, vậy nó có ích. Số âm nghĩa là mẫu gây hại.
::endmath::

Đọc từ phải sang: mẫu $i$ kéo trọng số về hướng nào, độ cong $H$ của loss cho phép đi xa bao nhiêu, và hướng đó làm lỗi của câu kiểm tra tăng hay giảm.

```python
import numpy as np
rng = np.random.default_rng(0); n, d, lam = 60, 5, 1.
X = rng.normal(size=(n, d)); w0 = rng.normal(size=d); y = X @ w0 + .3 * rng.normal(size=n); y[7] += 6              # example 7 is mislabelled
xt = rng.normal(size=d); yt = xt @ w0
fit = lambda X, y: np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)
w = fit(X, y); loss = lambda w: (xt @ w - yt) ** 2 / 2
true = np.array([loss(fit(np.delete(X, i, 0), np.delete(y, i))) - loss(w) for i in range(n)])                       # really retrain n times
H = X.T @ X + lam * np.eye(d); g_test = (xt @ w - yt) * xt; g = (X @ w - y)[:, None] * X
approx = g @ np.linalg.solve(H, g_test)                                                                             # one linear solve
print("correlation with real retraining:", np.corrcoef(true, approx)[0, 1].round(3))
print("largest effect if removed: retraining says", np.abs(true).argmax(), ", influence says", np.abs(approx).argmax())
```

::play influence::

Với mạng lớn, $H$ khổng lồ và loss không lồi, nên phép xấp xỉ yếu đi nhiều. Các hướng thay thế:

| Cách | Ý | Giá |
|---|---|---|
| **TracIn** (2020) | cộng tích vô hướng gradient của mẫu và câu kiểm tra ở nhiều checkpoint | cần giữ checkpoint |
| **EK-FAC** (Anthropic 2023) | xấp xỉ $H$ theo khối, dùng cho LLM tới 52 tỷ tham số | đắt, nhưng làm được |
| **Datamodels** (2022) | huấn luyện rất nhiều model trên tập con ngẫu nhiên, hồi quy đầu ra theo "có mặt hay không" | cực đắt, chính xác nhất |
| **TRAK** (2023) | chiếu gradient ngẫu nhiên, dùng vài model | thỏa hiệp tốt |
| **Tìm nguyên văn** | dò n-gram của câu trả lời trong kho huấn luyện | chỉ bắt được chép lại |

## Chia công: Data Shapley

Leave-one-out có lỗ hổng: hai mẫu **giống hệt nhau** thì bỏ một mẫu chẳng đổi gì, nên cả hai được 0 điểm. **Shapley** lấy trung bình phần đóng góp thêm của mẫu trên **mọi thứ tự** gia nhập, nên hai bản sao chia đều công.

```python
from itertools import permutations
info = {"A": {1, 2}, "A copy": {1, 2}, "B": {3}}                                       # value of a set = number of distinct facts it covers
value = lambda S: len(set().union(*(info[s] for s in S))) if S else 0
names = list(info); shap = dict.fromkeys(names, 0.); orders = list(permutations(names))
for o in orders:
    for i, s in enumerate(o): shap[s] += (value(o[:i + 1]) - value(o[:i])) / len(orders)
for s in names: print(f"{s:7s} leave-one-out {value(names) - value([x for x in names if x != s])}   Shapley {shap[s]:.1f}")
print("Shapley values add up to the total value:", sum(shap.values()), "=", value(names))
```

Ứng dụng: tìm nhãn sai, trả tiền cho người góp dữ liệu, lọc dữ liệu, và câu hỏi bản quyền. Với kho lớn phải ước lượng bằng lấy mẫu.

## Không gian embedding méo ra sao

- **Dị hướng** (anisotropy): vector của BERT, GPT-2 dồn vào một hình nón hẹp, nên hai từ **bất kỳ** cũng có cosine cao (Ethayarajh 2019). Hậu quả: cosine 0,8 chưa chắc là giống. Cách chữa: trừ trung bình, **làm trắng** (whitening), hoặc học đối lập ([[dense-retrieval]]).
- **Trục nhiễu loạn**: vài chiều có độ lớn khổng lồ chi phối cosine; cũng chính chúng gây khó cho lượng tử hóa ([[luong-tu]]).
- **Điểm trung tâm** (hubness): ở nhiều chiều, vài điểm trở thành láng giềng gần nhất của rất nhiều điểm khác, nên một tài liệu cứ hiện ra cho mọi câu hỏi.

```python
def mean_cos(E): U = E / np.linalg.norm(E, axis=1, keepdims=True); C = U @ U.T; return (C.sum() - len(E)) / len(E) / (len(E) - 1)
topic = rng.integers(0, 10, 800); centers = rng.normal(size=(10, 64)); E = centers[topic] * .8 + rng.normal(size=(800, 64))
E = E + 2 * rng.normal(size=64); E[:, :4] = 40 * rng.normal(size=(800, 4)) + 60          # a shared offset and four huge, meaningless dimensions
def whiten(E): Z = E - E.mean(0); U, s, Vt = np.linalg.svd(Z, full_matrices=False); return U * np.sqrt(len(E))
def hit(E): U = E / np.linalg.norm(E, axis=1, keepdims=True); C = U @ U.T; np.fill_diagonal(C, -9); return (topic[C.argmax(1)] == topic).mean()
for name, Z in (("raw", E), ("minus the mean", E - E.mean(0)), ("each axis / std", (E - E.mean(0)) / E.std(0)), ("fully whitened", whiten(E))): print(f"{name:15s} average cosine {mean_cos(Z):6.3f}   nearest neighbour shares the topic {hit(Z):.2f}")
```

Dòng hai: trừ trung bình đưa cosine trung bình về 0 mà láng giềng vẫn tệ, vì các trục nhiễu loạn còn đó. Con số đẹp chưa phải là không gian tốt. Dòng cuối: làm trắng **toàn bộ** lại kém hơn chỉ chia độ lệch chuẩn từng trục, vì nó phóng to cả những hướng chỉ có nhiễu. Người ta thường chỉ giữ các hướng mạnh nhất.

**Hình học khác.** Cây phân cấp (động vật → chó → chó săn) có số lá tăng theo hàm mũ, trong khi thể tích không gian phẳng chỉ tăng theo lũy thừa. **Embedding hyperbolic** (Poincaré, 2017) có thể tích tăng theo hàm mũ nên chứa cây trong rất ít chiều. **Retrofitting** kéo vector từ về gần từ đồng nghĩa trong WordNet sau khi đã học xong.

## Khái niệm là hướng

**Giả thuyết biểu diễn tuyến tính**: nhiều khái niệm (giới tính, ngôn ngữ, đúng/sai) ứng với một **hướng** trong không gian ẩn, đọc được bằng probe và lái được bằng phép cộng. Các hướng có tên riêng:

- **Vector tác vụ / vector hàm** (2023): trung bình đầu ra vài đầu attention khi model làm mẫu "nóng → lạnh"; cộng nó vào ngữ cảnh khác, model làm luôn tác vụ "từ trái nghĩa".
- **Vector tính cách** (persona vectors, 2025): hướng của "nịnh", "bịa", "ác ý"; dùng để theo dõi model đổi tính khi fine-tune và để lọc dữ liệu gây ra điều đó.

Đây là giả thuyết, không phải định luật: một số khái niệm nằm trên **vòng tròn** (ngày trong tuần, tháng) chứ không phải một hướng ([2405.14860](https://arxiv.org/abs/2405.14860)).

## Hai model có nghĩ giống nhau không?

Không so trực tiếp được vì trục tọa độ khác nhau. **CKA tuyến tính** so **bảng độ giống** giữa các mẫu, nên không đổi khi xoay:

$$\text{CKA}(X,Y)=\frac{\|Y^\top X\|_F^2}{\|X^\top X\|_F\,\|Y^\top Y\|_F}\quad(X,Y\text{ đã trừ trung bình})$$

::math::
**Nghĩa.** $X,Y$ là biểu diễn của cùng một loạt câu trong hai model. CKA từ 0 (không liên quan) đến 1 (cùng hình dạng). $\|\cdot\|_F$ là căn của tổng bình phương mọi ô.

**Vì sao.** Hai model đặt trục tọa độ khác nhau nên không so từng số được. Nhưng nếu câu 1 và 2 gần nhau trong cả hai model thì chúng "nghĩ giống nhau". Mẫu số để việc phóng to vector không làm đổi điểm.

**Ví dụ.** Mỗi câu một số, đã trừ trung bình. $X=(1,-1)$, $Y=(2,-2)$: $\frac{4^2}{2\cdot8}=1$, cùng hình dạng dù $Y$ to gấp đôi. $X=(1,0,-1)$, $Y=(1,-2,1)$: $Y^\top X=0$, CKA bằng 0.
::endmath::

```python
def cka(X, Y): X, Y = X - X.mean(0), Y - Y.mean(0); return np.linalg.norm(Y.T @ X) ** 2 / np.linalg.norm(X.T @ X) / np.linalg.norm(Y.T @ Y)
A = rng.normal(size=(500, 20)) * np.linspace(2, .2, 20); Q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
print("same space, rotated :", cka(A, A @ Q).round(3)); print("rotated plus noise  :", cka(A, A @ Q + rng.normal(size=A.shape)).round(3)); print("unrelated           :", cka(A, rng.normal(size=(500, 20))).round(3))
```

**Giả thuyết Platonic** (Huh 2024): model càng lớn, dù học ảnh hay chữ, biểu diễn càng giống nhau, có lẽ vì cùng mô tả một thế giới. Bằng chứng là xu hướng tăng; mức giống tuyệt đối vẫn thấp.

**Nối liền các cực tiểu** (mode connectivity, 2018): hai mạng huấn luyện riêng thường được nối bằng một **đường cong** có loss thấp suốt dọc đường, dù đường thẳng giữa chúng thì cao. Đó là nền của trung bình trọng số và gộp model ([[ghep-model]]).

## Từ can thiệp tới bằng chứng mạch

[[giai-thich]] đã nói về activation patching. Hai bước chặt hơn: **path patching** chỉ thay tín hiệu trên **một đường** giữa hai thành phần; **causal scrubbing** thay mọi thứ mà giả thuyết bảo là không quan trọng: nếu kết quả hỏng thì giả thuyết sai. Mạch được mổ xẻ kỹ nhất là **IOI** trên GPT-2 small ("Mary và John đi chợ, John đưa sữa cho …"): 26 đầu attention thuộc 7 nhóm chia vai tìm tên lặp, loại nó đi, rồi chép tên còn lại.

```quiz
Q: Hàm ảnh hưởng xấp xỉ điều gì, và vì sao yếu với mạng sâu?
A: Thay đổi của loss kiểm tra khi bỏ một mẫu rồi huấn luyện lại. Loss của mạng sâu không lồi và Hessian quá lớn nên phải xấp xỉ nhiều tầng.
Q: Hai mẫu trùng nhau được chấm khác nhau thế nào ở leave-one-out và Shapley?
A: Leave-one-out cho cả hai 0 vì bỏ một vẫn còn bản kia; Shapley chia đều công cho hai mẫu.
Q: Cosine 0,85 giữa hai vector có chắc là giống nghĩa không?
A: Không. Không gian dị hướng khiến cặp bất kỳ cũng có cosine cao; phải so với mức trung bình của cặp ngẫu nhiên.
Q: Vì sao CKA hợp để so hai model khác nhau?
A: Nó so quan hệ giữa các mẫu chứ không so từng chiều, nên không đổi khi xoay không gian.
```
