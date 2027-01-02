---
id: hoi-dap
title: Hỏi đáp, tóm tắt và hội thoại: từ luật đến trợ lý
part: 1
level: 2
minutes: 40
prereq: phan-loai bm25
---
Ba ứng dụng lâu đời nhất của NLP. Các hệ hiện đại vẫn dùng lại cách chia bài toán của chúng.

## Hỏi đáp

| Kiểu | Cách làm |
|---|---|
| **Trên kho tri thức** | câu hỏi → SQL/SPARQL |
| **Trích đoạn** (SQuAD) | đoán vị trí đầu và cuối của đáp án |
| **Miền mở** (DrQA 2017 → DPR → RAG) | tìm rồi đọc |
| **Closed-book** | trả lời từ trọng số |
| **Trò chuyện, nhiều bước** | CoQA, HotpotQA, MuSiQue |

**Đầu đọc trích đoạn** cho mỗi token hai điểm và chọn cặp $\arg\max_{i\le j}\ s_i+e_j$. Câu không có đáp án: so với điểm của `[CLS]`. Trước BERT, mẫu mực là **BiDAF** (2016): attention hai chiều, câu hỏi nhìn đoạn văn và đoạn văn nhìn câu hỏi.

```python
import numpy as np
toks = "Trần An sáng lập Sao Mai năm 2010 tại Đà Nẵng".split(); s = np.array([.2, .1, 0, 0, 1, .3, 1.5, 3., .1, .4, .1]); e = np.array([.1, .3, 0, .1, .2, .8, .3, 3.5, 0, .2, .9])
S = np.triu(s[:, None] + e[None]) - 1e9 * np.tril(np.ones((11, 11)), -1); S -= 1e9 * np.triu(np.ones((11, 11)), 4)       # start <= end, at most 4 tokens
i, j = np.unravel_index(S.argmax(), S.shape); print("When? ->", " ".join(toks[i:j+1]), " score", S[i, j], " answerable:", S[i, j] > 2.0)
```

::play mmr::

## Tóm tắt

- **Trích rút**: chọn câu quan trọng. **LexRank/TextRank**: câu giống nhiều câu khác thì quan trọng, tức PageRank trên đồ thị câu. **MMR** cân bằng liên quan và không trùng: $\lambda\,\text{sim}(s,q)-(1-\lambda)\max_{s'\in S}\text{sim}(s,s')$. MMR vẫn được dùng để chọn đoạn cho RAG.
- **Viết lại**: seq2seq → pointer-generator → BART, PEGASUS → LLM.
- **Tài liệu dài**: chia rồi gộp (map-reduce), cuốn chiếu, cây tóm tắt.
- **Mốc khó vượt** với tin tức: ba câu đầu (**Lead-3**).

::math::
**Nghĩa.** $s$ là câu đang xét, $q$ là chủ đề, $S$ là các câu đã chọn. Điểm = độ liên quan **trừ** độ trùng với câu giống nó nhất trong số đã chọn. $\lambda$ chia trọng lượng giữa hai phần.

**Vì sao.** Chỉ lấy câu liên quan nhất thì được ba câu nói cùng một ý. Dùng $\max$ thay vì trung bình vì chỉ cần trùng với **một** câu đã chọn là đủ thừa.

**Ví dụ.** $\lambda=0{,}7$. Câu A liên quan 0,9 nhưng giống câu đã chọn 0,95: $0{,}63-0{,}285=0{,}345$. Câu B liên quan 0,7, giống 0,2: $0{,}49-0{,}06=0{,}43$. Chọn B.
::endmath::

```python
sents = ["mèo là thú nuôi phổ biến", "mèo là thú nuôi rất phổ biến", "mèo ngủ nhiều giờ mỗi ngày", "giá vàng hôm nay tăng", "loài mèo ngủ nhiều vào ban ngày"]
B = [set(x.split()) for x in sents]; sim = np.array([[len(a & b) / (len(a) * len(b)) ** .5 for b in B] for a in B]); np.fill_diagonal(sim, 0)
P = sim / np.maximum(sim.sum(1, keepdims=True), 1e-9); r = np.ones(5) / 5
for _ in range(100): r = .15 / 5 + .85 * (P.T @ r + r[sim.sum(1) == 0].sum() / 5)
print("TextRank:", r.round(2)); chosen = [int(r.argmax())]
while len(chosen) < 2: chosen.append(max((k for k in range(5) if k not in chosen), key=lambda k: .6 * r[k] / r.max() - .4 * sim[k, chosen].max()))
print("top-2 by rank:", [int(x) for x in np.argsort(-r)[:2]], " with MMR:", chosen)
```

## Hội thoại

**Theo tác vụ** (đặt vé, tổng đài): kiến trúc khung từ GUS (1977) tới Rasa.

```text
nghe ► NLU (ý định + slot) ► theo dõi trạng thái ► chính sách ► sinh câu ► nói
"bay đi Huế sáng mai" → đặt_vé{đến: Huế, ngày: mai, buổi: sáng}; còn thiếu: nơi đi → hỏi
```

LLM gộp các khối này bằng **gọi công cụ**: slot chính là tham số của công cụ ([[agent]]). Nhưng trạng thái, quy định và quyền vẫn nên nằm trong code.

**Trò chuyện**: ELIZA (1966, luật) → truy hồi câu có sẵn → seq2seq (nhạt: "tôi không biết") → Meena, BlenderBot, LaMDA → ChatGPT. Bài học từ ELIZA: người ta dễ gán hiểu biết cho máy.

**Khái niệm cần biết**: lượt lời, hành vi lời nói (hỏi, yêu cầu, xác nhận), tạo hiểu biết chung (grounding), hỏi lại khi mơ hồ. Đánh giá: tỉ lệ hoàn thành việc, số lượt, hài lòng; cho agent là τ-bench.

## Kiểm chứng tin và sửa lỗi

**Fact-checking** (FEVER): tách mệnh đề → tìm bằng chứng → NLI. Đây chính là cách chấm faithfulness của RAG. **Sửa lỗi ngữ pháp**: chấm bằng $F_{0.5}$ vì sửa sai tệ hơn bỏ sót.

```quiz
Q: Đầu đọc trích đoạn chọn câu trả lời thế nào?
A: Chấm mỗi token làm điểm đầu và điểm cuối, chọn cặp đầu ≤ cuối có tổng điểm lớn nhất.
Q: MMR giải quyết điều gì?
A: Tránh chọn nhiều câu hay đoạn trùng ý, bằng cách trừ điểm giống với những gì đã chọn.
Q: Slot trong hội thoại cổ điển tương ứng với gì trong agent LLM?
A: Tham số của công cụ.
```
