---
id: bieu-dat
title: Transformer tính được gì: văn phạm Chomsky, Dyck, độ sâu và chuỗi suy nghĩ
part: 3
level: 3
minutes: 35
prereq: khoi-transformer cu-phap
---
Có hai câu hỏi khác nhau: kiến trúc **biểu đạt được** hàm nào, và huấn luyện có **tìm ra** hàm đó không. Bài này nói chủ yếu về câu đầu; nó giải thích vì sao đếm ngoặc khó, vì sao chuỗi suy nghĩ có ích.

## Thang Chomsky

| Loại | Máy nhận dạng | Bộ nhớ | Ví dụ |
|---|---|---|---|
| 3. Chính quy | ô-tô-mát hữu hạn | cố định | regex, chẵn/lẻ |
| 2. Phi ngữ cảnh | ô-tô-mát đẩy xuống | ngăn xếp | ngoặc lồng nhau (**Dyck**) |
| 1. Cảm ngữ cảnh | máy bị chặn tuyến tính | băng dài bằng đầu vào | $a^nb^nc^n$ |
| 0. Tổng quát | máy Turing | vô hạn | mọi thứ tính được |

Ngôn ngữ người nằm hơi quá loại 2 ("cảm ngữ cảnh nhẹ"). Nhưng thang này đo **bộ nhớ**, còn giới hạn của Transformer là **độ sâu song song**, nên mạng nơ-ron không xếp gọn vào thang.

## RNN và Transformer khác nhau ở đâu?

- **RNN**: đọc tuần tự, trạng thái cỡ cố định. Mô phỏng được ô-tô-mát hữu hạn; LSTM còn **đếm** được nhờ ô nhớ cộng dồn, GRU thì kém hơn ở việc này.
- **Transformer**: số bước tính tuần tự bằng số lớp $L$, **không tăng theo độ dài câu**. Với độ chính xác số ở mức $O(\log n)$ bit, nó nằm trong lớp mạch **TC⁰** (độ sâu hằng, có cổng đa số). Điều được tin rộng rãi (chưa chứng minh) là TC⁰ không chứa mọi bài toán tuần tự, ví dụ hợp nhiều hoán vị liên tiếp.

Ngoặc một loại (Dyck-1) thì song song hóa được: độ sâu tại $t$ là tổng $\pm1$, tức attention **đều** nhân với vị trí. Dựng thử bằng tay:

```python
import numpy as np
def dyck_by_attention(s):
    v = np.array([1. if c == "(" else -1. for c in s]); n = len(s)
    A = np.tril(np.ones((n, n))) / np.arange(1, n + 1)[:, None]                 # layer 1: uniform causal attention = running mean
    neg = np.maximum(-(A @ v), 0)                                               # FFN: positive where a prefix closes too much
    return bool(neg.sum() < 1e-9 and abs((A @ v)[-1]) < 1e-9)                    # layer 2: look at all prefixes, check the last
def dyck_by_counter(s):
    d = 0
    for c in s:
        d += 1 if c == "(" else -1
        if d < 0: return False
    return d == 0
rng = np.random.default_rng(0); S = ["".join(rng.choice(list("()"), 8)) for _ in range(3000)] + ["(" * 50 + ")" * 50, "()" * 40 + "("]
print("agree on", sum(dyck_by_attention(s) == dyck_by_counter(s) for s in S), "of", len(S), "| valid strings:", sum(map(dyck_by_counter, S)))
for n in (10, 100, 1000, 10000): print(f"length {n:5d}: one extra '(' changes the mean by only {1 / n:.4f}")
```

::play dyck::

Hai lớp là đủ. Nhưng tín hiệu nhỏ dần theo $1/n$: biểu đạt được trên giấy không có nghĩa là học được và chịu được số thực 16 bit. Đó cũng là lý do LLM đếm sai trên chuỗi dài.

## Chuỗi suy nghĩ làm model mạnh lên thật

Mỗi token sinh ra là thêm một lượt tính **tuần tự**, và token đó là bộ nhớ ngoài. Kết quả lý thuyết (Merrill & Sabharwal 2023): không có bước trung gian, bộ giải mã bị kẹt trong lớp song song; với số bước trung gian **đa thức**, nó giải được mọi bài toán thời gian đa thức. Ví dụ hợp hoán vị: mỗi bước chỉ cần một phép tra bảng.

```python
import math
state, trace = np.arange(5), []
for p in [rng.permutation(5) for _ in range(6)]: state = p[state]; trace.append("".join(map(str, state)))    # each written token stores the running state
print("written steps:", " -> ".join(trace))
for n in (8, 64, 1024): print(f"{n:5d} steps in sequence: chain of thought writes {n} states; without it a balanced tree still needs {math.ceil(math.log2(n))} layers")
```

Không viết bước ra, cách tốt đã biết là ghép theo **cây**, cần khoảng $\log_2n$ lớp: model sâu cố định sẽ hết lớp khi $n$ tăng.

## Cửa sổ cục bộ làm model mạnh hơn, không chỉ nhanh hơn

Có một thước khác, mịn hơn thang Chomsky: **logic thời gian tuyến tính** (LTL), nói về "trước đây từng có", "ngay trước đó", "kể từ khi".

- Attention **cứng** (mỗi vị trí nhìn đúng một chỗ), có mặt nạ, không mã vị trí: nhận dạng đúng lớp ngôn ngữ **star-free** (2310.13897), tức các ngôn ngữ chính quy không cần **đếm theo chu kỳ**. Chẵn/lẻ nằm ngoài lớp này.
- Attention **mềm** với độ chính xác cố định, không mã vị trí: chỉ bằng mảnh LTL có một toán tử "từng có trong quá khứ" (2505.23623). Nó biết *có* chữ `a` ở đâu đó, nhưng không biết `a` có đứng **ngay trước** `b` không.
- Thêm **attention cục bộ** là thêm toán tử thứ hai. Toàn cục và cục bộ không cái nào thay được cái kia, dùng cả hai thì mạnh nhất (bài hay nhất ACL 2026, 2605.00768). Đây là một lời giải thích vì sao xen kẽ lớp cửa sổ và lớp toàn cục ([[attention-hieu-qua]]) có khi còn **tăng** chất lượng.

## Attention là bộ nhớ liên kết

Mạng **Hopfield** cổ điển (1982) lưu mẫu trong ma trận $W=\sum\xi\xi^\top$, chứa được khoảng $0{,}14d$ mẫu. Hopfield **hiện đại** cập nhật $q\leftarrow X^\top\mathrm{softmax}(\beta Xq)$, chính là một bước attention với khóa = giá trị = mẫu đã lưu, và sức chứa tăng theo **hàm mũ** của $d$.

::math::
**Nghĩa.** $X$ là các mẫu đã nhớ, mỗi hàng một mẫu; $q$ là mảnh ký ức còn lờ mờ. $Xq$ đo $q$ giống từng mẫu bao nhiêu, softmax đổi thành tỉ lệ, rồi trộn các mẫu lại thành $q$ mới, rõ hơn.

**Vì sao.** Mỗi vòng, mẫu giống nhất được góp nhiều hơn nên $q$ trượt dần về nó. $\beta$ lớn làm lựa chọn dứt khoát, nhờ vậy nhiều mẫu nằm gần nhau vẫn không lẫn.

**Ví dụ.** Độ giống với hai mẫu là 0,9 và 0,3. $\beta=1$: trộn 65% và 35%, còn nhòe. $\beta=10$: 99,8% và 0,2%, gần như nhớ ra đúng mẫu đầu.
::endmath::

```python
def recall(K, d=64, flips=8, modern=True):
    X = rng.choice([-1., 1.], (K, d)); ok = 0
    for i in range(min(K, 50)):
        q = X[i].copy(); q[rng.choice(d, flips, replace=False)] *= -1             # corrupt the pattern
        if modern: z = X @ q; a = np.exp(z - z.max()); q = np.sign(X.T @ (a / a.sum()))
        else:
            for _ in range(10): q = np.sign(X.T @ (X @ q) - K * q + 1e-9)          # Hebbian weights without the diagonal
        ok += (q == X[i]).all()
    return ok / min(K, 50)
print("stored patterns (d=64)   classic   attention")
for K in (3, 9, 30, 1000): print(f"{K:12d}             {recall(K, modern=False):5.2f}     {recall(K):5.2f}")
```

## Công cụ nghĩ

- **RASP**: ngôn ngữ lập trình mà mỗi lệnh ứng với một lớp attention hoặc FFN. Viết được bằng RASP ngắn thì Transformer thường học được và khái quát theo độ dài.
- **Đồ chơi chuẩn**: chẵn/lẻ, cộng modulo, sao chép, đảo chuỗi, Dyck-k: để tách lỗi kiến trúc khỏi lỗi dữ liệu.
- "Transformer đầy đủ Turing" (Pérez 2019) đúng với **số thực chính xác tùy ý và số bước không giới hạn**; không nói gì về model bạn đang dùng.

```quiz
Q: Vì sao chuỗi suy nghĩ tăng khả năng tính của Transformer?
A: Mỗi token thêm một lượt tính tuần tự và là bộ nhớ ngoài, vượt giới hạn độ sâu cố định bằng số lớp.
Q: Dyck-1 dựng bằng 2 lớp được, vì sao LLM vẫn đếm ngoặc sai trên chuỗi dài?
A: Tín hiệu của một ngoặc trong trung bình giảm theo 1/n, và biểu đạt được không bảo đảm học được.
Q: Hopfield hiện đại liên hệ với attention thế nào?
A: Một bước cập nhật của nó là attention: truy vấn là trạng thái, khóa và giá trị là các mẫu đã lưu.
Q: Kết quả "đầy đủ Turing" có nghĩa LLM giải được mọi bài?
A: Không; nó giả định độ chính xác và số bước không giới hạn.
```
