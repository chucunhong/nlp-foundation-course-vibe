---
id: mien-khac
title: LLM ngoài văn bản: code, chứng minh, bảng, chuỗi thời gian, gợi ý, protein, robot
part: 4
level: 2
minutes: 35
prereq: ho-model tokenization
---
Transformer không biết gì về "chữ". Nó đoán phần tử kế trong **chuỗi**. Muốn đưa nó sang miền mới, chỉ cần trả lời ba câu: **token là gì**, **dữ liệu ở đâu**, **kiểm đúng sai thế nào**. Câu thứ ba quyết định miền nào tiến nhanh.

| Miền | Token | Kiểm chứng | Mốc |
|---|---|---|---|
| Code | mã nguồn | chạy test | Codex, AlphaCode, SWE-bench |
| Toán hình thức | bước chứng minh | trình kiểm (Lean) | LeanDojo, AlphaProof, DeepSeek-Prover |
| Bảng | ô, hàng | nhãn giữ lại | TaPas, TabPFN |
| Chuỗi thời gian | đoạn số (patch) | tương lai thật | Chronos, TimesFM |
| Gợi ý | mã nghĩa của món | người dùng bấm | TIGER, HSTU, OneRec |
| Protein | axit amin | thí nghiệm, cấu trúc | ESM, AlphaFold |
| Robot | hành động | nhiệm vụ xong chưa | RT-2, OpenVLA, π0 |

## Code

- **Điền vào giữa** (FIM): xáo tài liệu thành `<PRE> đầu <SUF> cuối <MID> giữa` để model trái-sang-phải biết điền chỗ trống trong trình soạn thảo.
- **Lấy mẫu rồi lọc**: sinh nhiều lời giải, chạy test, giữ cái qua. Không có test? Sinh luôn test, rồi tin nhóm lời giải **đồng ý với nhau** nhiều nhất (CodeT).
- **Thưởng bằng test** cho học tăng cường ([[rl-suy-luan]]), **agent** sửa kho code thật ([[agent]]).

```python
import numpy as np
from collections import defaultdict
CANDS = {"a": "lambda x: sorted(x)[-2]", "b": "lambda x: sorted(set(x))[-2]", "c": "lambda x: sorted(set(x), reverse=True)[1]", "d": "lambda x: max(x) - 1"}
INPUTS = [[1, 2, 3], [5, 5, 4], [9, 7, 7, 2], [3, 1, 3, 2]]                    # task: second largest DISTINCT value; inputs are model-written, no answers known
groups = defaultdict(list)
for name, src in CANDS.items(): groups[tuple(eval(src)(list(x)) for x in INPUTS)].append(name)
for out, names in sorted(groups.items(), key=lambda g: -len(g[1])): print(names, "->", out)
```

Hai lời giải viết khác nhau mà ra cùng kết quả là bằng chứng mạnh. Nhưng nếu đa số cùng hiểu sai đề thì nhóm lớn nhất vẫn sai.

> **An toàn:** luôn chạy code do model sinh trong hộp cát. `eval` ở trên chỉ ổn vì chuỗi do chính bài học viết ra.

::play fim::

## Toán hình thức

Viết chứng minh bằng **Lean**: trình kiểm nói đúng hoặc sai, **không thể bịa**. Vòng lặp: model đề xuất bước → Lean trả về mục tiêu còn lại → tìm kiếm trên cây → chứng minh thành công quay lại làm dữ liệu huấn luyện. Nút thắt: chuyển đề từ lời văn sang Lean (autoformalization) có thể **đúng cú pháp nhưng sai đề**. Hướng gần đây: chia bài lớn thành bổ đề; tìm thuật toán bằng tiến hóa có bộ chấm (FunSearch, AlphaEvolve).

## Bảng và chuỗi thời gian

- **TabPFN**: huấn luyện trên hàng triệu bảng **tổng hợp**; lúc dùng, cả tập huấn luyện là ngữ cảnh, một lượt tiến ra dự đoán. Đây là học trong ngữ cảnh thay cho `fit`. Mạnh ở bảng nhỏ và vừa; cây tăng cường gradient vẫn là mốc phải so.
- **Chuỗi thời gian**: cắt thành đoạn, chuẩn hóa từng chuỗi; Chronos lượng tử hóa giá trị thành token. Luôn so với mốc ngây thơ "lặp lại mùa trước".

## Gợi ý sinh (generative recommendation)

Mỗi món hàng thành vài **mã nghĩa** nhờ lượng tử hóa dư (RQ): mã đầu thô, mã sau tinh. Lịch sử người dùng thành chuỗi mã, model sinh mã món tiếp theo. Món giống nhau chung tiền tố nên món **mới** cũng có chỗ đứng.

```python
rng = np.random.default_rng(1)
topics = {"pho": [4, 0, 0], "sushi": [4, 1.5, 0], "laptop": [0, 0, 4], "phone": [0, 1.5, 4]}
items = [(f"{t}{i}", np.array(v) + .25 * rng.normal(size=3)) for t, v in topics.items() for i in range(20)]; X = np.array([v for _, v in items])
def kmeans(X, k, steps=30):
    C = X[[0]]                                                                 # farthest-point start
    while len(C) < k: C = np.vstack([C, X[((X[:, None] - C) ** 2).sum(-1).min(1).argmax()]])
    for _ in range(steps): a = ((X[:, None] - C) ** 2).sum(-1).argmin(1); C = np.array([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
    return a, C
R, codes = X.copy(), []
for level, k in enumerate((2, 2, 4)):
    a, C = kmeans(R, k); codes.append(a); R = R - C[a]; print(f"level {level + 1}: mean squared residual {np.mean(R ** 2):.3f}")
codes = np.array(codes).T
for t in topics: print(f"{t:7s} semantic ids:", [tuple(map(int, c)) for (n, _), c in zip(items, codes) if n.startswith(t)][:3])
```

Mã đầu tách đồ ăn với đồ điện tử, mã hai tách tiếp trong nhóm.

## Protein, phân tử, gen

Protein là câu trên bảng 20 chữ. **ESM** che axit amin rồi đoán lại, giống BERT; attention tự lộ ra cặp chạm nhau trong không gian. AlphaFold dùng attention trên các chuỗi họ hàng và cặp vị trí. Bài học chung: pretrain tự giám sát chạy được ở nơi có nhiều **chuỗi** và ít nhãn.

## Robot (VLA) và mô hình thế giới

**VLA** nhận ảnh + lệnh, xuất **hành động**: rời rạc hóa thành token (RT-2, OpenVLA) hoặc sinh đoạn hành động liên tục bằng flow matching (π0). Khảo sát 2026 ([2611.18372](https://arxiv.org/abs/2611.18372)) thấy model tụ về hai cỡ, 3–7 tỷ và dưới 1 tỷ tham số; nút thắt là **dữ liệu**, nên người ta dùng cả video góc nhìn người. **Mô hình thế giới** đoán trạng thái kế khi biết hành động (Dreamer, Genie), để tập trong tưởng tượng.

## Quy tắc chuyển miền

1. Miền có bộ kiểm **rẻ và đúng** (code, Lean) tiến nhanh nhất nhờ RL. 2. Tokenizer của miền quan trọng ngang kiến trúc. 3. Luôn so với mốc cổ điển mạnh. 4. Cẩn thận rò rỉ: chia theo thời gian, theo họ protein, theo kho code, không chia ngẫu nhiên.

```quiz
Q: Ba câu cần trả lời khi đưa Transformer sang miền mới?
A: Token là gì, lấy dữ liệu ở đâu, và kiểm đúng sai thế nào.
Q: Không có test thì chọn lời giải code thế nào?
A: Chạy mọi lời giải trên nhiều đầu vào, chọn nhóm cho kết quả giống nhau nhiều nhất.
Q: Vì sao mã nghĩa tốt hơn mã số ngẫu nhiên cho món hàng?
A: Món giống nhau chung tiền tố, nên học được từ nhau và món mới cũng dùng được.
Q: Vì sao chứng minh bằng Lean không bịa được?
A: Trình kiểm xác minh từng bước; chỗ có thể sai là lúc dịch đề bài sang Lean.
```
