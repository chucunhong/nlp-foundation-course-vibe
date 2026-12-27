---
id: lich-su
title: Lịch sử NLP: những lần hứa quá lời và những ý tưởng sống sót
part: 0
level: 1
minutes: 30
prereq: ban-do
---
[[ban-do]] cho khung tổng quan. Bài này kể vì sao ngành đổi hướng, để khi đọc một thông cáo năm 2026 bạn nhận ra kịch bản cũ.

## Dòng thời gian

| Năm | Sự kiện | Để lại gì |
|---|---|---|
| 1948–1951 | Shannon: ngôn ngữ là nguồn ngẫu nhiên; cho người đoán chữ kế tiếp | entropy, mô hình ngôn ngữ |
| 1950 | Turing: phép thử bắt chước | đánh giá bằng hành vi |
| 1954 | Demo dịch máy Georgetown–IBM; Harris: nghĩa nằm ở phân bố | kỳ vọng quá mức; gốc của embedding |
| 1957 | Chomsky, *Syntactic Structures* | văn phạm hình thức |
| 1958, 1969 | Perceptron; Minsky và Papert chỉ ra giới hạn của mạng một lớp | bài toán XOR |
| 1966 | ELIZA; báo cáo ALPAC | hiệu ứng ELIZA; cắt tiền dịch máy ở Mỹ |
| 1970–1972 | SHRDLU, LUNAR | hiểu tốt trong **thế giới nhỏ** |
| 1972–1975 | IDF, mô hình không gian vector | tìm kiếm hiện đại |
| 1980–1993 | nhóm IBM: HMM cho tiếng nói, dịch máy thống kê; Penn Treebank | dữ liệu và đánh giá chung |
| 1986 | backpropagation phổ biến | mọi mạng nơ-ron sau này |
| 1997–2003 | LSTM, CRF, mô hình ngôn ngữ nơ-ron của Bengio | nền của thời nơ-ron |
| 2013–2017 | word2vec, seq2seq, attention, Transformer | biểu diễn học được |
| 2018–2020 | GPT, BERT, GPT-3 | pretrain, học trong ngữ cảnh |
| 2022 | ChatGPT | LLM ra công chúng |
| 2024–2026 | o1, R1, agent | RL có kiểm chứng, công cụ |

## Bài học 1954: demo nhỏ không ngoại suy được

Hệ Georgetown–IBM dịch hơn 60 câu tiếng Nga với **250 từ và 6 luật** ([Hutchins 2004](https://aclanthology.org/www.mt-archive.info/00/AMTA-2004-Hutchins.pdf)). Nhóm tác giả nói dịch máy có thể xong trong ba tới năm năm. Mười hai năm sau, ALPAC kết luận máy dịch chậm hơn, kém chính xác hơn và đắt hơn người.

Vì sao không ngoại suy được? Từ vựng theo luật Zipf: từ hạng $r$ có xác suất tỉ lệ $1/r$.

```python
import numpy as np
V = 50_000; p = 1 / np.arange(1, V + 1); p /= p.sum()      # Zipf vocabulary
print("dictionary   words covered   10-word sentences fully covered")
for n in [250, 1000, 5000, 20_000, 45_000]:
    c = p[:n].sum(); print(f"{n:10d}   {c:13.1%}   {c ** 10:12.2%}")
```

Từ điển 250 từ đã phủ hơn nửa số từ gặp trên giấy, nên demo trông rất thuyết phục. Nhưng gần như không câu 10 từ nào được phủ trọn. Đây là hình mẫu của mọi "đạt 90% rồi, chỉ còn 10%": phần đuôi dài mới là phần khó. (Phép tính giả định các từ độc lập; câu thật còn cần cả luật.)

## ELIZA: trông như hiểu

ELIZA không có mô hình nghĩa nào: chỉ khớp mẫu và đổi ngôi.

```python
import re
RULES = [(r"i need (.*)", "Why do you need {0}?"), (r"i am (.*)", "How long have you been {0}?"),
         (r".*\b(mother|father|family)\b.*", "Tell me more about your {0}."), (r".*\bbecause (.*)", "Is that the real reason?")]
SWAP = {"i": "you", "my": "your", "me": "you", "am": "are", "your": "my", "you": "I"}
def reply(s):
    s = s.lower().strip(" .!?")
    for pat, ans in RULES:
        if m := re.fullmatch(pat, s): return ans.format(" ".join(SWAP.get(w, w) for w in m.group(1).split()))
    return "Please go on."
for s in ["I need a holiday from my job", "I am sad", "It is because my boss hates me", "My father sold the car",
          "I am a glass of water", "What is 2 + 2?"]:
    print(f"{s:32s} -> {reply(s)}")
```

::play eliza::

Câu "I am a glass of water" vẫn được trả lời trôi chảy. **Hiệu ứng ELIZA**: người ta tự lấp nghĩa vào chỗ trống. LLM ngày nay khác xa về năng lực, nhưng thiên lệch này nằm ở **người đọc**, nên vẫn còn nguyên khi bạn chấm bằng cảm giác.

## Hai lần nguội lạnh, cùng một khuôn

| | Lần 1 | Lần 2 |
|---|---|---|
| Hứa | dịch máy tự động hoàn toàn | hệ chuyên gia thay chuyên gia |
| Vỡ vì | nhập nhằng nghĩa, đuôi dài | luật viết tay đắt, giòn, khó bảo trì |
| Hậu quả | ALPAC 1966, Lighthill 1973 | cuối thập niên 1980 |
| Sống sót | thuật toán phân tích câu, IR | biểu diễn tri thức, bộ giải ràng buộc |

Khuôn chung: thắng trong thế giới nhỏ → ngoại suy → gặp đuôi dài → cắt tiền → ý tưởng cốt lõi sống lại khi có đủ dữ liệu và máy.

## Ý tưởng phải chờ

| Ý tưởng | Xuất hiện | Bùng nổ | Chờ gì |
|---|---|---|---|
| Đoán ký hiệu kế tiếp | 1951 | 2018–2020 | dữ liệu web, GPU |
| Nghĩa từ phân bố | 1954 | 2013 | cách học nhanh |
| Mạng nơ-ron | 1958 | 2012 | backprop, GPU, dữ liệu |
| MoE | 1991 | 2021–2024 | mô hình đủ lớn |
| Chưng cất, RL cho chuỗi | 1992–2015 | 2023–2025 | model nền đủ tốt |

**Bài học cay đắng** (Sutton 2019): phương pháp tổng quát tận dụng tính toán thường thắng tri thức cài tay. Đọc cho đúng: tri thức của con người không vô ích, nó chuyển sang chỗ khác: chọn dữ liệu, thiết kế phần thưởng, viết bộ đánh giá.

> **Bẫy:** lịch sử kể lại thường quá gọn. Minsky và Papert không "giết" mạng nơ-ron một mình, và thống kê không thay luật sau một đêm. Coi các mốc là chỗ để nhớ, không phải nguyên nhân duy nhất.

## Danh sách kiểm khi đọc một tuyên bố mới

1. Thử trên bao nhiêu mẫu, và ai chọn mẫu?
2. Thế giới nhỏ hay mở? Đuôi dài đâu?
3. Người chấm có đang tự lấp nghĩa không?
4. Đường cơ sở đơn giản nhất đạt bao nhiêu?

```quiz
Q: Vì sao demo 250 từ của Georgetown–IBM thuyết phục mà không mở rộng được?
A: Theo Zipf, vài trăm từ phổ biến phủ hơn nửa số từ, nhưng xác suất cả câu nằm trong từ điển gần bằng 0; thêm vào đó là nhập nhằng nghĩa.
Q: Hiệu ứng ELIZA là gì, và vì sao còn quan trọng?
A: Người đọc tự gán hiểu biết cho câu trả lời trôi chảy. Vì thế chấm bằng cảm giác không đáng tin; cần kiểm bằng đáp án và so sánh mù.
Q: ALPAC 1966 kết luận gì?
A: Máy dịch chậm hơn, kém chính xác hơn và đắt hơn người, khiến tài trợ dịch máy ở Mỹ bị cắt gần hết.
Q: "Bài học cay đắng" nói gì?
A: Về lâu dài, phương pháp tổng quát tận dụng được tính toán thường thắng tri thức cài tay.
```
