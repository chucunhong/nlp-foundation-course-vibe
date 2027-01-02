---
id: hmm-crf
title: Gán nhãn chuỗi: HMM, Viterbi, CRF
part: 1
level: 2
minutes: 45
prereq: ngram phan-loai
---
Gán từ loại, nhận dạng tên riêng (NER), tách từ: mỗi token cần một nhãn, và nhãn của token này phụ thuộc nhãn bên cạnh. Bài này dạy quy hoạch động trên chuỗi, kỹ thuật còn gặp lại ở CTC, Unigram và beam search.

## Nhãn BIO

Biến bài toán "tìm đoạn" thành "gán nhãn từng từ": **B** bắt đầu, **I** bên trong, **O** ngoài.

`Nguyễn/B-PER Trãi/I-PER sinh/O ở/O Hà/B-LOC Nội/I-LOC`

Có ràng buộc: `I-LOC` không thể đứng ngay sau `B-PER`. Gán nhãn độc lập từng từ sẽ vi phạm; mô hình chuỗi thì không.

## HMM: nhãn ẩn sinh ra từ

$$P(x,y)=\prod_t \underbrace{P(y_t\mid y_{t-1})}_{\text{chuyển}}\;\underbrace{P(x_t\mid y_t)}_{\text{phát}}$$

::math::
**Nghĩa.** $x$ là các từ nhìn thấy, $y$ là các nhãn ẩn. Xác suất cả câu = nhân ($\prod$) qua từng từ: nhãn này theo sau nhãn trước có hợp không, và nhãn này sinh ra từ này có hợp không.

**Vì sao.** Hai giả định làm bài toán gọn lại: nhãn chỉ phụ thuộc nhãn ngay trước, từ chỉ phụ thuộc nhãn của nó. Nhờ vậy chỉ cần hai bảng đếm nhỏ thay vì một bảng cho mọi câu.

**Ví dụ.** "Hà Nội" với nhãn B, I: bắt đầu bằng B 0,2; B sinh "Hà" 0,1; B sang I 0,6; I sinh "Nội" 0,3. Tích: $0{,}2\cdot0{,}1\cdot0{,}6\cdot0{,}3=0{,}0036$. Con số nhỏ không sao, ta chỉ so các dãy nhãn với nhau.
::endmath::

Cả hai bảng đều đếm được từ dữ liệu có nhãn. Ba câu hỏi kinh điển:

| Câu hỏi | Thuật toán |
|---|---|
| Xác suất của chuỗi quan sát? | Forward (cộng qua mọi đường) |
| Dãy nhãn tốt nhất? | **Viterbi** (lấy max qua mọi đường) |
| Học khi không có nhãn? | Baum–Welch (EM + forward–backward) |

## Viterbi

Có $K^T$ dãy nhãn, nhưng chỉ cần nhớ: "đường tốt nhất kết thúc ở nhãn $k$ tại thời điểm $t$":

$$\delta_t(k)=\max_{j}\ \delta_{t-1}(j)\,P(k\mid j)\,P(x_t\mid k)$$

::math::
**Nghĩa.** $\delta_t(k)$ là điểm của **con đường tốt nhất** đi tới từ thứ $t$ và kết thúc ở nhãn $k$. Muốn tới đó thì phải đi qua một nhãn $j$ nào đó ở bước trước; thử hết và lấy đường cao nhất.

**Vì sao.** Nếu đường tốt nhất đi qua $j$ thì đoạn tới $j$ cũng phải là đoạn tốt nhất; nếu không, thay đoạn tốt hơn vào là được. Vì vậy mỗi nhãn chỉ cần nhớ một đường.

**Ví dụ.** Ở "Hà": B có điểm 0,02, O có 0,01. Tới "Nội" với nhãn I: từ B được $0{,}02\cdot0{,}6\cdot0{,}3=0{,}0036$; từ O được 0 vì O không được đi sang I. Giữ đường qua B.
::endmath::

Chi phí $O(TK^2)$. Đổi max thành tổng thì được thuật toán forward.

::play viterbi::

```python
import numpy as np, itertools

def viterbi(start, trans, emit):
    """All inputs are log scores. emit: (T, K). Returns the best path and its score."""
    T, K = emit.shape
    best, back = start + emit[0], np.zeros((T, K), int)
    for t in range(1, T):
        cand = best[:, None] + trans                 # cand[j, k]: come from j, go to k
        back[t] = cand.argmax(0); best = cand.max(0) + emit[t]
    path = [int(best.argmax())]
    for t in range(T - 1, 0, -1): path.append(int(back[t, path[-1]]))
    return path[::-1], float(best.max())

def log_partition(start, trans, emit):               # forward algorithm: same loop, log-sum instead of max
    a = start + emit[0]
    for t in range(1, len(emit)): a = np.logaddexp.reduce(a[:, None] + trans, axis=0) + emit[t]
    return float(np.logaddexp.reduce(a))

rng = np.random.default_rng(3)
start, trans, emit = rng.normal(size=3), rng.normal(size=(3, 3)), rng.normal(size=(5, 3))
score = lambda y: start[y[0]] + sum(trans[a, b] for a, b in zip(y, y[1:])) + sum(emit[t, k] for t, k in enumerate(y))
every = [score(y) for y in itertools.product(range(3), repeat=5)]
path, s = viterbi(start, trans, emit)
print(path, round(s, 4), "brute force:", round(max(every), 4))
assert np.isclose(s, max(every)) and np.isclose(log_partition(start, trans, emit), np.logaddexp.reduce(every))
```

## Từ HMM đến CRF

HMM phải sinh ra $x$, nên khó dùng đặc trưng chồng lấn như "viết hoa", "đuôi -tion", "từ trước là *ông*".

- **MEMM** mô hình hóa $P(y_t\mid y_{t-1},x)$ và chuẩn hóa **tại từng bước**. Bị **label bias**: trạng thái có ít lối ra thì bỏ qua quan sát.
- **CRF** chuẩn hóa **trên cả chuỗi**, nên hết label bias:

$$P(y\mid x)=\frac{\exp\left(\sum_t A_{y_{t-1},y_t}+\phi(x,t,y_t)\right)}{Z(x)}$$

::math::
**Nghĩa.** Tử số: cộng điểm của dãy nhãn $y$ rồi mũ lên. $A$ là điểm chuyển nhãn, $\phi$ là điểm hợp giữa nhãn và từ. $Z(x)$ là tổng của mọi dãy nhãn có thể.

**Vì sao.** Đây là **softmax trên cả dãy** thay vì từng từ. Các dãy thi với nhau trọn vẹn, nên một lựa chọn vội ở đầu câu có thể bị cả câu lật lại.

**Ví dụ.** Giả sử chỉ có ba dãy nhãn, tổng điểm 3, 2 và 0. $Z=e^3+e^2+e^0=28{,}5$. Xác suất: 71%, 26%, 3,5%.
::endmath::

$Z(x)$ là tổng trên mọi dãy nhãn, tính bằng forward. Loss là $\log Z(x)-\text{score}(x,y^*)$. Huấn luyện dùng forward, dự đoán dùng Viterbi: đúng hai hàm ở trên.

```python
gold = (0, 2, 1, 1, 0)
nll = log_partition(start, trans, emit) - score(gold)
print("CRF loss:", round(nll, 4), " P(gold | x) =", round(np.exp(-nll), 5))

# A hard constraint: forbid the transition 2 -> 0 (like B-PER -> I-LOC) by scoring it -inf
masked = trans.copy(); masked[2, 0] = -np.inf
p2, _ = viterbi(start, masked, emit)
print("constrained path:", p2)
assert all((a, b) != (2, 0) for a, b in zip(p2, p2[1:]))
```

**Hai người họ hàng.** *Maximum entropy* (MaxEnt) là tên cũ trong NLP của hồi quy softmax: trong mọi phân phối khớp với số đếm đặc trưng, chọn phân phối **ít giả định nhất**. **Structured perceptron** (Collins 2002) bỏ luôn xác suất: chạy Viterbi, nếu chuỗi đoán sai thì cộng đặc trưng của chuỗi đúng và trừ đặc trưng của chuỗi đoán. Rất ngắn, không cần $Z(x)$, và thường gần bằng CRF khi lấy trung bình trọng số.

::more Bộ gán nhãn Brill: học ra luật đọc được::

**Transformation-based learning** ([Brill 1995](https://aclanthology.org/J95-4004/)) không dùng xác suất lúc dự đoán. Đầu tiên gán cho mỗi từ nhãn phổ biến nhất của nó. Rồi lặp: thử mọi luật dạng "đổi nhãn X thành Y nếu từ trước mang nhãn Z", giữ luật sửa được nhiều lỗi nhất, áp dụng, tìm luật kế tiếp. Kết quả là một danh sách ngắn các luật theo thứ tự mà người đọc hiểu và sửa được. Ý "mỗi bước sửa lỗi còn lại của bước trước" cũng là ý của boosting ([[cay]]).

::end::

## Về sau

- **BiLSTM-CRF** (2015): mạng cho điểm phát $\phi$, CRF giữ điểm chuyển. Chuẩn NER nhiều năm.
- **BERT + softmax** thường đã đủ; thêm CRF giúp ít nhưng bảo đảm nhãn hợp lệ.
- **Span-based, GLiNER**: chấm điểm cả đoạn thay vì từng token; xử lý được thực thể lồng nhau.
- **LLM + giải mã có ràng buộc** ([[giai-ma]]): cùng ý tưởng cấm đường không hợp lệ.
- Đánh giá NER bằng F1 **theo thực thể**: sai một token là sai cả thực thể ([[do-do-phan-loai]]).

```quiz
Q: Viterbi và forward khác nhau ở phép nào?
A: Viterbi lấy max qua các trạng thái trước, forward lấy tổng (log-sum-exp).
Q: Label bias là gì và CRF tránh nó thế nào?
A: MEMM chuẩn hóa từng bước nên trạng thái ít lối ra bỏ qua quan sát. CRF chuẩn hóa một lần trên cả chuỗi.
Q: Loss của CRF tính thế nào?
A: $\log Z(x)$ (forward trên mọi dãy) trừ điểm của dãy nhãn đúng.
Q: Vì sao Viterbi chỉ cần $O(TK^2)$ dù có $K^T$ dãy?
A: Tính Markov: chỉ cần đường tốt nhất tới mỗi trạng thái ở mỗi bước, quá khứ xa hơn không ảnh hưởng.
```
