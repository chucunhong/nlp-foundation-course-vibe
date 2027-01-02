---
id: giai-thich
title: Nhìn vào bên trong: từ probing đến mạch và SAE
part: 8
level: 3
minutes: 45
prereq: khoi-transformer
---
Biết mô hình **làm được gì** chưa cho biết nó **làm thế nào**. Lĩnh vực diễn giải tìm câu trả lời bằng cách nhìn, rồi can thiệp vào các con số bên trong.

## Từ quan sát đến can thiệp

| Phương pháp | Câu hỏi | Mức bằng chứng |
|---|---|---|
| Xem attention | nhìn vào đâu? | yếu: attention không phải lời giải thích |
| Gradient, Integrated Gradients, SHAP | đầu vào nào ảnh hưởng? | tương quan |
| **Probing** | thông tin X có trong lớp này? | có mặt ≠ được dùng |
| **Logit lens**, tuned lens | nếu dừng ở lớp này thì đoán gì? | mô tả |
| **Activation patching** | thay giá trị này thì kết quả có đổi? | **nhân quả** |
| **SAE**, transcoder | mô hình dùng những khái niệm nào? | mô tả + can thiệp |
| **Attribution graph** | các khái niệm nối nhau ra sao? | giả thuyết về mạch |

## Residual stream là dòng tin chung

Mỗi lớp đọc và **cộng thêm** vào cùng một vector, nên logit cuối tách được thành tổng đóng góp của từng thành phần ([[khoi-transformer]]).

## Mạch: induction head

Mẫu `[A][B] ... [A] → [B]`. Hai đầu attention phối hợp: đầu "token trước" ghi vào mỗi vị trí token đứng ngay trước nó; đầu "induction" ở lớp sau tìm nơi có token trước = token hiện tại, rồi chép. Chúng hình thành đột ngột khi huấn luyện, cùng lúc năng lực học trong ngữ cảnh tăng vọt.

```python
import numpy as np
V, T = 12, 9; E = np.eye(V); seq = np.array([3, 7, 1, 9, 5, 2, 3, 7, 1])                      # A B C ... A B C: what follows "1"?
soft = lambda s: np.exp(s - s.max(-1, keepdims=True)) / np.exp(s - s.max(-1, keepdims=True)).sum(-1, keepdims=True)
causal = np.where(np.tril(np.ones((T, T))) > 0, 0, -1e9)
def model(seq, patch=None):
    x = E[seq]; prev = np.where(np.eye(T, k=-1) > 0, 30., 0) + causal                            # layer 1: attend to position i-1
    head1 = soft(prev) @ x; head1[0] = 0
    if patch is not None: head1 = patch
    A = soft(30 * x @ head1.T + causal); return A @ x, A, head1                                  # layer 2: query = current token, key = previous token
out, A, h1 = model(seq)
print("last token:", seq[-1], " attends to position", A[-1].argmax(), " predicts", out[-1].argmax(), "(1 was followed by 9)")
print("ablate head 1 ->", "attention becomes uniform, max", model(seq, np.zeros_like(h1))[1][-1].max().round(2))
other = np.array([3, 7, 1, 9, 5, 1, 3, 7, 1]); h_other = model(other)[2]; mix = h1.copy(); mix[4] = E[1]; mix[3] = 0
print("patch one activation -> prediction moves to", model(seq, mix)[0][-1].argmax(), "(causal evidence)")
```

## Chồng chập và SAE

Mô hình có nhiều khái niệm hơn số chiều, nên các khái niệm **chồng chập** thành những hướng gần vuông góc. Một nơ-ron vì thế phản ứng với nhiều thứ không liên quan.

**Sparse autoencoder** gỡ ra: phóng lên hàng nghìn chiều, ép chỉ vài chiều sáng.

$$z=\text{TopK}(W_{enc}(x-b)),\quad \hat x=W_{dec}z+b,\quad \mathcal L=\|x-\hat x\|^2$$

::math::
**Nghĩa.** $x$ là trạng thái bên trong model. $W_{enc}$ hỏi hàng nghìn khái niệm "có mặt không?", TopK chỉ giữ $k$ câu trả lời mạnh nhất, $W_{dec}$ dựng lại $x$ từ chúng. Loss là độ sai khi dựng lại.

**Vì sao.** Nếu dựng lại được $x$ chỉ từ vài khái niệm thì mấy khái niệm đó đã tóm được nội dung của nó. Ép ít khái niệm sáng (thưa) để mỗi cái có nghĩa riêng, người đọc được.

**Ví dụ.** Độ khớp với 4 khái niệm là $(0{,}2;3;0{,}1;1{,}5)$, $k=2$: còn $(0;3;0;1{,}5)$. Đọc là: "chủ yếu khái niệm 2, có một chút khái niệm 4".
::endmath::

Biến thể: ReLU+L1 (bị co giá trị), Gated, **TopK**, **JumpReLU**, Matryoshka; **transcoder** thay luôn MLP; **crosscoder** nối nhiều lớp/model.

::play superposition::

```python
rng = np.random.default_rng(0); F, d, n = 24, 12, 4000
D = rng.normal(size=(F, d)); D /= np.linalg.norm(D, axis=1, keepdims=True)                       # 24 true concepts squeezed into 12 dimensions
S = (rng.random((n, F)) < .06) * rng.uniform(.5, 1.5, (n, F)); X = S @ D
print("one neuron responds to", (abs(D[:, 0]) > .25).sum(), "of", F, "concepts")
def sae(k, M=48, steps=3000):                                                                     # TopK SAE, tied weights, Adam
    W = X[rng.choice(np.flatnonzero(S.sum(1)), M)].copy(); W /= np.linalg.norm(W, axis=1, keepdims=True); m, v = np.zeros_like(W), np.zeros_like(W)
    def enc(x): z = np.maximum(x @ W.T, 0); z[z < np.sort(z, 1)[:, [-k]]] = 0; return z
    for t in range(1, steps + 1):
        x = X[rng.choice(n, 256)]; z = enc(x); e = z @ W - x
        g = (z.T @ e + ((e @ W.T) * (z > 0)).T @ x) / 256; m = .9 * m + .1 * g; v = .999 * v + .001 * g * g
        W -= .003 * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8); W /= np.linalg.norm(W, axis=1, keepdims=True)
    return ((D @ W.T).max(1) > .9).sum(), 1 - ((X - enc(X) @ W) ** 2).sum() / (X ** 2).sum()
print("active concepts per sample:", (S > 0).sum(1).mean().round(2))
for k in (1, 3): found, ev = sae(k); print(f"k={k}: recovers {found} of {F} true concepts, variance explained {ev:.2f}")
```

Hai SAE tái tạo tốt gần như nhau, nhưng chỉ một cái tìm đúng khái niệm thật. **Tái tạo tốt không chứng minh đã tìm đúng khái niệm**, và `k` quá lớn làm các khái niệm trộn vào nhau. Với mô hình thật ta không biết đáp án để đối chiếu.

::more Neuron Rosetta: model khác nhau có học cùng một thứ?::

Cho hai model đọc cùng văn bản, tính tương quan giữa mọi cặp neuron MLP, giữ các cặp **gần nhau nhất từ cả hai phía**. Những neuron tìm được như vậy gọi là Rosetta. Nghiên cứu ở NeurIPS 2026 ([bài kể lại](https://bair.berkeley.edu/blog/2026/12/14/rosetta-neuron-scaling/)) thấy: model càng to thì số neuron Rosetta càng nhiều, nhưng **tỉ lệ** càng nhỏ; chúng ngày càng chuyên một nghĩa (ví dụ thuật ngữ y khoa), trong khi phần còn lại vẫn đa nghĩa. Vậy đọc từng neuron vẫn có ích ở một phần nhỏ, còn phần lớn cần công cụ như SAE.

::end::

## Lái mô hình

Lấy trung bình trạng thái ẩn của hai nhóm câu, trừ nhau được **vector hướng**. Cộng vào khi chạy thì đổi hành vi (activation steering, CAA). **Hướng từ chối**: xóa một hướng duy nhất có thể làm model thôi từ chối; lời nhắc rằng lớp an toàn khá mỏng. **Sửa tri thức**: ROME, MEMIT ghi đè một sự thật trong MLP, nhưng hiệu ứng lan không đều.

::more Lái ở mức neuron::

Cộng vector mạnh tay thì model nói lảm nhảm. **Contrastive Neuron Attribution** ([Nous Research](https://nousresearch.com/neuron-steering), 2026) so hai nhóm câu để tìm vài trăm neuron MLP gắn với một hành vi, rồi chỉ chỉnh các neuron đó; tác giả báo cáo điểm MMLU không đổi khi tắt chúng. Cùng phép tắt ấy lại ít tác dụng ở model **base**, gợi ý rằng việc từ chối được nối vào ở giai đoạn căn chỉnh. Hạn chế họ tự nêu: *khuếch đại* neuron vẫn làm hỏng câu chữ, và chưa thử trên MoE.

::end::

## Lời suy luận có thật không?

Chuỗi suy luận viết ra **không chắc phản ánh** tính toán thật. Thử: chèn gợi ý sai rồi xem model có thú nhận dùng nó không; cắt bớt suy luận rồi xem đáp án có đổi không. Vẫn hữu ích để giám sát, nhưng RL ép lên chuỗi suy luận có thể khiến model học cách giấu.

## Giới hạn

SAE khác hạt giống cho khái niệm khác nhau; tái tạo không hoàn hảo; một số nghiên cứu cho thấy probe tuyến tính đơn giản vượt SAE ở tác vụ thực tế. Coi kết quả là **giả thuyết**, và luôn kiểm bằng can thiệp cùng đối chứng ngẫu nhiên.

```quiz
Q: Probing thành công chứng minh điều gì, và không chứng minh điều gì?
A: Thông tin có mặt và đọc được; không chứng minh mô hình thật sự dùng nó.
Q: Vì sao activation patching là bằng chứng nhân quả?
A: Ta thay đúng một giá trị bên trong, giữ nguyên phần còn lại, rồi xem đầu ra có đổi.
Q: Chồng chập (superposition) là gì?
A: Mô hình biểu diễn nhiều khái niệm hơn số chiều bằng các hướng gần vuông góc, chịu được nhờ khái niệm thưa.
Q: Induction head làm gì?
A: Tìm lần xuất hiện trước của token hiện tại và chép token đứng sau nó.
```
