---
id: seq2seq
title: Seq2seq và sự ra đời của attention
part: 2
level: 2
minutes: 45
prereq: lstm
---
Đây là bản lề của cả khóa học: attention ra đời để vá một lỗi cụ thể của seq2seq, rồi ba năm sau nuốt luôn phần còn lại.

## Encoder–decoder và cổ chai

Encoder RNN đọc câu nguồn, đưa trạng thái cuối cho decoder RNN sinh câu đích (Sutskever 2014). Mọi thông tin của câu 40 từ phải chui qua **một** vector. Chất lượng dịch tụt rõ khi câu dài; mẹo thời đó là đảo ngược câu nguồn để các từ đầu gần nhau hơn.

## Attention của Bahdanau (2014)

Giữ lại **mọi** trạng thái encoder $h_1..h_n$. Ở mỗi bước sinh, decoder tự hỏi "lúc này cần nhìn vào đâu?":

1. Chấm điểm: $e_{ti}=v^\top\tanh(W_ss_{t-1}+W_hh_i)$
2. Chuẩn hóa: $\alpha_{ti}=\text{softmax}_i(e_{ti})$
3. Trộn: $\text{context}_t=\sum_i\alpha_{ti}h_i$

::math::
**Nghĩa.** $s_{t-1}$ là "đang viết tới đâu", $h_i$ là nội dung từ nguồn thứ $i$. $e_{ti}$ là điểm hợp nhau, $\alpha_{ti}$ là phần chú ý dành cho từ $i$, $\text{context}_t$ là bản tóm tắt câu nguồn **cho riêng bước này**.

**Vì sao.** Hai vector đến từ hai mạng khác nhau, nên $W_s$ và $W_h$ đưa chúng về cùng một không gian trước khi so. $\tanh$ giữ các số trong khoảng $-1$ tới 1, $v$ gom lại thành một điểm.

**Ví dụ.** Dùng số đơn, mọi trọng số bằng 1, $s=0{,}5$. Từ có $h=1$: $\tanh(1{,}5)=0{,}91$. Từ có $h=-1$: $\tanh(-0{,}5)=-0{,}46$. Softmax: 80% và 20%.
::endmath::

Ba bước chấm điểm, softmax, trộn: self-attention sau này giữ nguyên, chỉ đổi cách tạo ra ba thành phần.

**Tính tay:** điểm $(2,1,0)$ cho $\alpha=(0.665,0.245,0.090)$. Với $h=(1,0),(0,1),(1,1)$: context $=(0.755,0.335)$.

::play attention::

```python
import numpy as np
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

scores = {                                                 # s: decoder state (d,), H: encoder states (n, d)
    "dot (Luong)":          lambda s, H, W: H @ s,
    "general (Luong)":      lambda s, H, W: H @ W["a"] @ s,
    "additive (Bahdanau)":  lambda s, H, W: np.tanh(H @ W["h"] + s @ W["s"]) @ W["v"],
    "scaled dot (Vaswani)": lambda s, H, W: H @ s / np.sqrt(len(s)),
}
rng = np.random.default_rng(0); d = 8
H = rng.normal(size=(5, d)); s = H[2] + .3 * rng.normal(size=d)      # the decoder is "looking for" position 2
W = dict(a=np.eye(d), h=rng.normal(size=(d, d)), s=rng.normal(size=(d, d)), v=rng.normal(size=d))
for name, f in scores.items():
    a = softmax(f(s, H, W)); print(f"{name:22s}", a.round(2), "context", (a @ H)[:3].round(2))

a = softmax(np.array([2., 1., 0.])); print(a.round(3), (a @ np.array([[1, 0], [0, 1], [1, 1]])).round(3))
```

Attention cộng tính (additive) có tham số ngẫu nhiên nên chưa nhìn đúng chỗ; nó phải học. Attention tích vô hướng nhìn đúng ngay vì "giống nhau" là điều nó đo sẵn.

## Các kiểu attention trước 2017

| Tên | Ý chính |
|---|---|
| Global / local (Luong 2015) | nhìn toàn bộ, hoặc một cửa sổ quanh vị trí đoán được |
| Hard attention | chọn đúng một chỗ; không khả vi, huấn luyện bằng REINFORCE |
| Coverage | nhớ đã nhìn đâu để khỏi dịch lặp hay bỏ sót |
| **Pointer network**, copy, pointer-generator | dùng trọng số attention như phân phối để **chép** từ nguồn; tốt cho tóm tắt, tên riêng |
| Self-attention trong LSTM | câu tự nhìn chính nó, tiền thân của Transformer |

## Hai nhánh khác của mô hình chuỗi

**CTC** (2006): khi không biết đầu ra ứng với khung đầu vào nào (giọng nói, OCR). Thêm ký hiệu trống `_`, cho phép lặp, rồi cộng xác suất mọi cách căn chỉnh rút gọn về cùng đáp án. `cc_aa_t` và `_c_aat` đều rút về `cat`.

```python
def ctc_prob(P, target, blank=0):
    """P: (T, V) frame probabilities. Sums over every alignment that collapses to target."""
    ext = [blank] + [x for t in target for x in (t, blank)]          # _ c _ a _ t _
    a = np.zeros(len(ext)); a[0], a[1] = P[0, ext[0]], P[0, ext[1]]
    for t in range(1, len(P)):
        new = np.zeros_like(a)
        for j, sym in enumerate(ext):
            s = a[j] + (a[j-1] if j else 0)
            if j > 1 and sym != blank and sym != ext[j-2]: s += a[j-2]   # skip the blank between different symbols
            new[j] = s * P[t, sym]
        a = new
    return a[-1] + a[-2]

import itertools
P = softmax(rng.normal(size=(5, 3))); target = [1, 2]
collapse = lambda p: [k for k, _ in itertools.groupby(p) if k != 0]
brute = sum(np.prod(P[range(5), p]) for p in itertools.product(range(3), repeat=5) if collapse(p) == target)
print("CTC", ctc_prob(P, target), "brute force", brute); assert np.isclose(ctc_prob(P, target), brute)
```

**RNN-T** (transducer) thêm mô hình ngôn ngữ vào CTC, hợp với nhận dạng giọng nói trực tiếp. **ConvS2S, ByteNet, WaveNet** dùng tích chập nhân quả giãn cách để chạy song song; chúng là cầu nối tới Transformer.

## Lúc học khác lúc dùng

**Teacher forcing**: khi huấn luyện, decoder luôn được cho token **đúng** ở bước trước, nên mọi bước tính được song song (với Transformer) và học ổn định. Khi sinh, nó phải đọc token **của chính nó**. Một lỗi đưa nó tới trạng thái chưa từng thấy lúc học và lỗi dồn lên: đó là **exposure bias**.

- **Scheduled sampling** (2015): trong lúc học, thay dần token đúng bằng token model tự sinh, với xác suất tăng dần. Đơn giản, nhưng gradient bị lệch và mất tính song song.
- **Huấn luyện mức chuỗi** (MIXER, minimum risk): tối ưu thẳng BLEU bằng REINFORCE. Đây là tổ tiên của RLHF ([[can-chinh]]).
- **Professor forcing**: dùng bộ phân biệt để trạng thái ẩn ở hai chế độ giống nhau.
- **Ngày nay**: pretrain vẫn dùng teacher forcing thuần. Dữ liệu cực lớn làm lỗi hiếm hơn, và RL cùng chưng cất on-policy ([[chung-cat]]) cho model học trên chính đầu ra của nó.

## Từ đây tới Transformer

Bahdanau bỏ được cổ chai nhưng vẫn cần RNN chạy tuần tự. Câu hỏi năm 2017: nếu attention đã cho mọi vị trí nhìn thấy nhau, **còn cần RNN để làm gì?** Trả lời ở [[self-attention]].

```quiz
Q: Attention của Bahdanau vá lỗi gì của seq2seq?
A: Cổ chai: cả câu nguồn bị nén vào một vector cố định. Attention cho decoder truy cập mọi trạng thái encoder.
Q: Nêu ba bước chung của mọi cơ chế attention mềm.
A: Chấm điểm độ liên quan, softmax thành trọng số, lấy tổng có trọng số các giá trị.
Q: Pointer network dùng trọng số attention để làm gì?
A: Làm luôn phân phối đầu ra trên các vị trí đầu vào, nhờ đó chép được từ nguồn.
Q: Ký hiệu trống trong CTC để làm gì?
A: Cho phép khung không phát ra gì, và tách hai ký tự giống nhau đứng liền (như "ll").
```
