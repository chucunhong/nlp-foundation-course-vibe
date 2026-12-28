---
id: dich-may
title: Dịch máy thống kê, IBM Model 1 và thuật toán EM
part: 1
level: 2
minutes: 30
prereq: ngram
---
Dịch máy là nơi sinh ra nhiều ý tưởng lớn của NLP: BLEU, attention, BPE cho mạng nơ-ron, và chính Transformer. Bài này xem ý tưởng "căn chỉnh từ" có trước attention 20 năm.

## Kênh nhiễu

Dịch câu nguồn $f$ sang $e$: chọn $\arg\max_e P(f\mid e)\,P(e)$. $P(e)$ là mô hình ngôn ngữ (câu có trôi chảy không), $P(f\mid e)$ là mô hình dịch (có đúng nghĩa không). Học hai phần riêng từ hai loại dữ liệu.

## Con gà và quả trứng

Nếu biết từ nào dịch từ nào (**căn chỉnh**), chỉ cần đếm là ra xác suất dịch $t(f\mid e)$. Nếu biết $t(f\mid e)$ thì suy ra căn chỉnh. Ta không biết cả hai. **EM** giải bằng cách lặp:

- **E**: với $t$ hiện tại, tính mỗi từ nguồn "thuộc về" mỗi từ đích bao nhiêu phần: $\frac{t(f_j\mid e_i)}{\sum_{i'}t(f_j\mid e_{i'})}$.
- **M**: coi các phần đó như số đếm, tính lại $t$.

```python
from collections import defaultdict
pairs = [("con mèo", "the cat"), ("con chó", "the dog"), ("mèo đen", "black cat")]
pairs = [(f.split(), e.split()) for f, e in pairs]
t = defaultdict(lambda: 0.25)                                    # start with no knowledge

for it in range(30):
    count, total = defaultdict(float), defaultdict(float)
    for f, e in pairs:
        for fw in f:
            z = sum(t[fw, ew] for ew in e)
            for ew in e:                                         # E-step: split one word among candidates
                c = t[fw, ew] / z; count[fw, ew] += c; total[ew] += c
    for (fw, ew), c in count.items(): t[fw, ew] = c / total[ew]  # M-step: count and normalize
    if it in (0, 2, 29): print(it, {k: round(t[k], 2) for k in [("mèo", "cat"), ("con", "the"), ("chó", "dog"), ("đen", "black")]})
assert t["mèo", "cat"] > .95
```

::play em::

"mèo" và "cat" cùng xuất hiện ở hai câu nên dần hút nhau; "con" bị đẩy về phía "the". Không ai cho biết căn chỉnh.

Hãy để ý phân số ở bước E: nó là **phép chuẩn hóa trên các từ của câu bên kia**, tức attention mềm. Bahdanau 2014 thay bảng $t$ bằng một mạng học được ([[seq2seq]]).

## Các bước tiếp theo

| Hệ | Ý chính |
|---|---|
| IBM Model 2–5, HMM alignment | thêm vị trí, số từ sinh ra, trật tự |
| Phrase-based (Moses) | dịch theo cụm; ghép đặc trưng log-linear, chỉnh trọng số bằng MERT |
| Hierarchical, syntax-based | cụm có chỗ trống, dùng cây |
| NMT (2014–) | một mạng seq2seq thay toàn bộ |
| Back-translation | dịch ngược dữ liệu đơn ngữ thành cặp song ngữ giả |
| Dịch đa ngữ (M2M-100, NLLB) | một mô hình cho 100–200 ngôn ngữ |
| LLM | dịch theo ngữ cảnh cả tài liệu, theo văn phong yêu cầu |

**EM** còn dùng ở: HMM không nhãn (Baum–Welch), hỗn hợp Gauss, pLSA, huấn luyện tokenizer Unigram.

::more Trước thống kê: dịch theo luật và theo ví dụ::

- **Theo luật** (RBMT): từ điển và luật do chuyên gia viết. Có ba mức: dịch từng từ rồi đảo chỗ; **chuyển đổi** cây cú pháp nguồn sang cây đích; hoặc đi qua một **ngôn ngữ trung gian** (interlingua) chỉ chứa nghĩa. Mức càng sâu thì càng ít luật cho mỗi cặp tiếng, nhưng phân tích càng khó. Nay còn dùng cho vài tiếng gần nhau hoặc rất ít dữ liệu (Apertium).
- **Theo ví dụ** (EBMT, Nagao 1984): tìm câu đã dịch giống nhất, thay phần khác. Đưa vài câu dịch tương tự vào prompt của LLM là cùng ý đó.
- **Bộ nhớ dịch** (translation memory): kho câu đã dịch mà dịch giả tra bằng khớp mờ ([[tien-xu-ly]]). Đến nay vẫn là công cụ hằng ngày của nghề dịch.

::end::

::more Hai câu hỏi của năm 2026::

**Hai câu hỏi của năm 2026**

- *Dịch được bao nhiêu thứ tiếng?* **Omnilingual MT** ([Meta 2026](https://arxiv.org/abs/2603.16309)) phủ hơn 1.600 ngôn ngữ, trong khoảng 7.000 của thế giới. Hai kết luận đáng nhớ: model chuyên dịch cỡ 1–8B ngang hoặc hơn LLM 70B; và **hiểu** một thứ tiếng hiếm dễ hơn nhiều so với **viết** ra thứ tiếng đó.
- *Dịch cho ai đọc?* Một câu có nhiều bản dịch đúng, tùy người đọc và mục đích. [Merx 2026](https://arxiv.org/abs/2606.03259) thử 50 ngôn ngữ: ghi rõ mục đích trong prompt có ích hơn đưa ví dụ mẫu. Nhưng độ đo kiểu cũ lại hay **trừ điểm** bản dịch đã chỉnh cho hợp người đọc, vì nó khác bản tham chiếu.

::end::

```quiz
Q: Trong mô hình kênh nhiễu, hai thành phần lo việc gì?
A: $P(e)$ lo độ trôi chảy, $P(f\mid e)$ lo độ đúng nghĩa.
Q: EM giải bài toán "con gà quả trứng" nào ở IBM Model 1?
A: Biết căn chỉnh thì ra xác suất dịch và ngược lại; EM lặp giữa ước lượng căn chỉnh mềm và cập nhật xác suất.
Q: Bước E của IBM Model 1 giống gì trong mạng nơ-ron?
A: Attention: trọng số không âm, tổng bằng 1 trên các từ phía bên kia.
Q: Back-translation dùng để làm gì?
A: Tạo dữ liệu song ngữ giả từ văn bản đơn ngữ ở ngôn ngữ đích, hữu ích khi ít cặp câu.
```
