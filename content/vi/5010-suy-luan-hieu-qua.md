---
id: suy-luan-hieu-qua
title: Suy luận hiệu quả: nghĩ vừa đủ, nghĩ quá đà, nghĩ trong không gian ẩn
part: 5
level: 3
minutes: 35
prereq: rl-suy-luan
---
Model suy luận giỏi hơn nhờ viết dài hơn, và cũng tốn hơn vì thế. Câu hỏi của bài này: **bao nhiêu suy nghĩ là đủ**, và có cần viết ra bằng chữ không?

## Hai kiểu lãng phí

- **Nghĩ quá đà**: hỏi 2+3 mà kiểm tra lại năm lần. Đáp án đúng thường xuất hiện sớm, phần sau chỉ xác nhận.
- **Nghĩ thiếu**: nhảy hết ý này sang ý khác, không đi đến cùng ý nào.

Mô hình đơn giản: mỗi vòng xem lại, đang sai thì sửa được với xác suất $a$, đang đúng thì làm hỏng với xác suất $b$. Độ chính xác dần về $\frac{a}{a+b}$, **bất kể** điểm khởi đầu. Câu dễ khởi đầu ở trên mức đó thì càng nghĩ càng tệ.

```python
import numpy as np
def think(p0, a, b, rounds): 
    p = [p0]
    for _ in range(rounds): p.append(p[-1] * (1 - b) + (1 - p[-1]) * a)
    return p
print("review rounds         0     1     2     4     8    16")
for name, p0, a, b in (("easy question", .97, .30, .03), ("hard question", .30, .20, .05)):
    p = think(p0, a, b, 16); print(f"{name:16s}", *(f"{p[i]:5.2f}" for i in (0, 1, 2, 4, 8, 16)), f"  limit a/(a+b) = {a / (a + b):.2f}")
```

::play overthink::

## Bốn chỗ để tiết kiệm

| Chỗ | Cách |
|---|---|
| **Huấn luyện** | thưởng có phạt độ dài (L1, Kimi k1.5), chưng cất chuỗi ngắn, trộn dữ liệu "nghĩ" và "không nghĩ" |
| **Lời nhắc** | Chain of Draft (nháp vài chữ mỗi bước), mức nỗ lực thấp/vừa/cao |
| **Lúc giải mã** | ép ngân sách (s1: chèn "Wait" để kéo dài, chèn dấu kết thúc để cắt), dừng khi đáp án đã ổn định |
| **Hệ thống** | định tuyến câu dễ sang model không nghĩ ([[ghep-model]]), speculative decoding |

> **Bẫy:** phạt độ dài quá mạnh khiến model **giấu** bước, hoặc bỏ cả bước kiểm tra cần thiết. Hãy so ở cùng độ chính xác, theo từng mức độ khó, chứ đừng chỉ nhìn số token trung bình.

## Dừng sớm khi bỏ phiếu

Self-consistency lấy 40 mẫu cho mọi câu là phí: 5 mẫu đầu giống hệt nhau thì đã đủ. **Adaptive consistency** dừng khi phiếu dẫn đầu khó bị lật.

```python
rng = np.random.default_rng(0)
def solve(p, cap=40, margin=None):
    c = np.zeros(4)
    for n in range(1, cap + 1):
        c[0 if rng.random() < p else rng.integers(1, 4)] += 1; s = np.sort(c)
        if margin and s[-1] - s[-2] >= margin: break                           # lead is large enough: stop sampling
    return c.argmax() == 0, n
P = rng.choice([.95, .7, .4], 3000, p=[.6, .3, .1])
for name, kw in (("always 40", {}), ("always 5", dict(cap=5)), ("stop at lead 3", dict(margin=3)), ("stop at lead 5", dict(margin=5))):
    r = np.array([solve(p, **kw) for p in P], float); print(f"{name:15s} accuracy {r[:, 0].mean():.3f}   samples per question {r[:, 1].mean():5.1f}")
```

## Suy luận ẩn (latent reasoning)

Chữ là kênh hẹp: mỗi bước nén trạng thái hàng nghìn chiều thành **một** token. Các hướng bỏ bớt chữ:

| Hướng | Ý tưởng |
|---|---|
| Token dừng/đệm | thêm token trống để có thêm lượt tính (pause tokens) |
| Nội hóa dần | cắt dần chuỗi suy nghĩ trong lúc huấn luyện (iCoT) |
| **Coconut** | đưa thẳng trạng thái ẩn cuối làm đầu vào bước kế, không qua từ vựng |
| **Lặp lớp** | chạy lại cùng khối nhiều vòng ([[residual-loop]]) |
| Khuếch tán | sửa cả đoạn suy nghĩ song song ([[diffusion-lm]]) |

Được: nhanh, băng thông lớn, giữ được nhiều khả năng cùng lúc (về nguyên tắc). Mất: **không đọc được** để giám sát, khó tạo tín hiệu huấn luyện. Bằng chứng còn lẫn lộn: có phân tích nhân quả cho thấy token ẩn kiểu Coconut đôi khi chỉ là chỗ giữ chỗ chứ không thật sự "nghĩ" ([2512.21711](https://arxiv.org/abs/2512.21711)). Khảo sát: [2507.06203](https://arxiv.org/abs/2507.06203).

## Chuỗi suy nghĩ có trung thực không?

Chữ viết ra không nhất thiết là lý do thật. Chèn gợi ý vào đề, model dùng gợi ý nhưng thường **không nhắc tới** trong phần suy nghĩ (Turpin 2023; Anthropic 2025). Vì vậy: chuỗi suy nghĩ hữu ích để **phát hiện** dấu hiệu xấu, nhưng sự vắng mặt của dấu hiệu không chứng minh điều gì. Và đừng tối ưu trực tiếp lên chuỗi suy nghĩ cho "đẹp": model sẽ học cách giấu.

```quiz
Q: Vì sao nghĩ thêm có thể làm câu dễ tệ đi?
A: Độ chính xác bị kéo về a/(a+b); câu dễ khởi đầu cao hơn mức đó nên các vòng xem lại làm hỏng nhiều hơn sửa.
Q: Adaptive consistency tiết kiệm ở đâu?
A: Dừng lấy mẫu khi phiếu dẫn đầu đã cách xa, nên câu dễ chỉ cần vài mẫu.
Q: Coconut khác chuỗi suy nghĩ thường ở điểm nào?
A: Trạng thái ẩn được đưa thẳng vào bước kế, không bị nén thành một token chữ.
Q: Đọc chuỗi suy nghĩ thấy bình thường có chứng minh model không gian lận?
A: Không; model có thể dùng thông tin mà không nói ra.
```
