---
id: ban-do
title: Bản đồ 75 năm NLP: mọi thứ nằm ở đâu
part: 0
level: 1
minutes: 25
prereq:
---
Đọc bài này trước để có khung. Đừng cố nhớ hết tên: mỗi mục có bài riêng.

## Một câu hỏi xuyên suốt

Cả ngành xoay quanh hai việc: **biểu diễn** chữ thành số, và **dự đoán** từ các số đó. Mỗi thời kỳ thay câu trả lời khi câu trả lời cũ chạm trần.

| Thời kỳ | Biểu diễn | Dự đoán | Chạm trần vì |
|---|---|---|---|
| 1950–1990 Luật | ký hiệu, văn phạm | người viết luật | ngôn ngữ có quá nhiều ngoại lệ |
| 1990–2012 Thống kê | đếm từ, đặc trưng tay | Naive Bayes, HMM, CRF, SVM | từ hiếm; "ô tô" và "xe hơi" là hai ký hiệu xa lạ |
| 2013–2017 Nơ-ron | vector từ | RNN, LSTM, CNN | quên xa, không song song được |
| 2017–2019 Transformer | vector theo ngữ cảnh | attention, pretrain + fine-tune | mỗi việc phải fine-tune riêng |
| 2020–2023 LLM | như trên, lớn hơn 1000 lần | prompt, RLHF | tính toán, sự thật, dữ liệu cạn |
| 2024–nay Suy luận, agent | thêm chuỗi suy nghĩ, công cụ, bộ nhớ | RL có kiểm chứng, nghĩ lâu hơn | độ tin cậy, chi phí, đánh giá |

## Ba bước nhảy đáng nhớ

1. **Đếm → vector** (2013). Từ giống nghĩa nằm gần nhau, nên học một từ giúp cả từ khác. [[word-embedding]]
2. **Tuần tự → song song** (2017). Attention cho mọi từ nhìn nhau trong một bước, tận dụng GPU. [[self-attention]]
3. **Mỗi việc một model → một model mọi việc** (2020). Học đoán chữ kế tiếp đủ lâu thì làm được việc chưa dạy. [[pretrain]]

## Cây phân loại kỹ thuật

```text
Kỹ thuật NLP / LLM
├─ Biểu diễn      tokenization · TF-IDF · word2vec · embedding ngữ cảnh
├─ Kiến trúc      n-gram · RNN/LSTM · Transformer
│   ├─ attention    đầy đủ → GQA → MLA → thưa (DSA) → tuyến tính (KDA)
│   ├─ độ rộng      đặc → MoE
│   ├─ độ sâu       residual → hyper-connections → lặp (loop)
│   └─ cách sinh    tự hồi quy ↔ khuếch tán
├─ Huấn luyện     pretrain → SFT → DPO/RLHF → RL có kiểm chứng → chưng cất
├─ Suy luận       giải mã · KV cache · lượng tử hóa · speculative
├─ Nối bên ngoài  truy hồi → RAG → công cụ → agent → harness
└─ Đánh giá       độ đo → benchmark → LLM làm giám khảo → diễn giải → an toàn
```

## Cây phân loại model

| Chia theo | Các loại |
|---|---|
| **Hướng đọc** | encoder (BERT) · decoder (GPT) · encoder–decoder (T5) |
| **Chuyên gia** | đặc (Llama 3) · MoE (DeepSeek-V3) |
| **Trộn chuỗi** | attention · SSM/tuyến tính (Mamba) · lai (Jamba, Kimi Linear) |
| **Cách sinh** | tự hồi quy · khuếch tán (LLaDA) |
| **Đầu vào** | chữ · thị giác–ngôn ngữ · mọi phương thức |
| **Mức huấn luyện** | base · instruct · suy luận |
| **Độ mở** | đóng · trọng số mở · mở hoàn toàn (OLMo) |

Một model hiện đại là một **tổ hợp**: Kimi Linear = decoder + MoE + lai tuyến tính + tự hồi quy + trọng số mở.

## Ý cũ không chết

```python
import numpy as np
# The same idea, 40 years apart: score by similarity, normalize, average.
docs = np.array([[1., 0, 1], [0, 1, 1], [1, 1, 0]]); query = np.array([1., 0, 1]); answers = np.array([10., 20., 30.])
retrieval = docs @ query                                   # 1975: vector-space search
kernel = np.exp(retrieval) / np.exp(retrieval).sum()       # 1964: Nadaraya-Watson kernel regression weights
print("search scores", retrieval, "\nattention weights", kernel.round(3), "\noutput", (kernel @ answers).round(2))
# "Predict the next symbol from counts" (Shannon 1951) and an LLM share one loss:
text = "the cat sat on the mat the cat ran"; w = text.split(); nxt = [b for a, b in zip(w, w[1:]) if a == "the"]
p = {t: nxt.count(t) / len(nxt) for t in set(nxt)}; print("P(next | the) =", {k: round(v, 2) for k, v in sorted(p.items())}, " cross-entropy of 'cat':", round(-np.log(p["cat"]), 3))
```

Speculative decoding dùng rejection sampling (1951). RAG dùng BM25 (1994). GRPO dùng REINFORCE (1992). Học nền tảng cũ là cách nhanh nhất để hiểu kỹ thuật mới.

## Lộ trình gợi ý

- **Nhanh, 2 tuần**: phần 0 → [[tokenization]], [[bm25]] → phần 3 → [[pretrain]], [[can-chinh]] → [[kv-cache]] → [[rag]], [[rag-eval]].
- **Đầy đủ**: theo thứ tự, mỗi ngày một bài, 10 phút ôn tập.
- **Nghiên cứu kiến trúc**: phần 3, 4, rồi [[doc-kien-truc]].
- **Làm sản phẩm**: phần 7, 8, 9.

```quiz
Q: Mỗi thời kỳ NLP trả lời hai câu hỏi chung nào?
A: Biểu diễn chữ thành số thế nào, và dự đoán từ biểu diễn đó ra sao.
Q: Vì sao đếm từ chạm trần?
A: Mỗi từ là một ký hiệu tách biệt: không biết hai từ đồng nghĩa, và từ hiếm thì thiếu thống kê.
Q: Nêu bốn trục để phân loại một LLM.
A: Hướng đọc, đặc hay MoE, cách trộn chuỗi (attention, SSM, lai), cách sinh (tự hồi quy, khuếch tán); thêm đầu vào, mức huấn luyện và độ mở.
```
