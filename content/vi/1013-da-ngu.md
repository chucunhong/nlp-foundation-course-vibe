---
id: da-ngu
title: Đa ngữ và NLP tiếng Việt
part: 1
level: 2
minutes: 35
prereq: tokenization ho-model
---
Thế giới có khoảng 7.000 ngôn ngữ, nhưng phần lớn dữ liệu web là của vài chục ngôn ngữ. Bài này nói về cách chuyển năng lực sang ngôn ngữ ít dữ liệu, lấy tiếng Việt làm ví dụ.

## Tiếng Việt có gì đặc biệt?

- **Đơn lập**: từ không biến hình; ngữ pháp nằm ở trật tự và hư từ ("đã", "đang", "sẽ").
- **Khoảng trắng tách âm tiết, không tách từ**: "học sinh học sinh học" = học_sinh | học | sinh_học. Cần **tách từ**: VnCoreNLP, underthesea, pyvi, RDRSegmenter.
- **Dấu thanh và dấu phụ**: Unicode có hai cách viết cùng một chữ. Luôn chuẩn hóa **NFC**. Hai kiểu đặt dấu "hòa" và "hoà" cũng cần thống nhất.
- **Không dấu, viết tắt, teencode**: "ko", "dc", "j".
- **Phương ngữ**: "mô, tê, răng, rứa". Model tốt với văn viết chuẩn vẫn có thể giảm rõ trên phương ngữ (VialectBench 2026).
- **Trộn mã** Việt–Anh: "check mail giúp mình".

```python
import unicodedata as U, re
from functools import lru_cache
a, b = "học", U.normalize("NFD", "học"); print("equal as typed:", a == b, len(a), len(b), "| after NFC:", a == U.normalize("NFC", b))
freq = {"học": 50, "sinh": 20, "học_sinh": 40, "sinh_học": 15, "môn": 10, "rất": 30, "giỏi": 12}; total = sum(freq.values())
import math
def segment(text):                                            # best word sequence under a unigram model, by dynamic programming
    s = text.split()
    @lru_cache(None)
    def best(i):
        if i == len(s): return 0., ()
        c = []
        for j in (i + 1, i + 2):
            if j <= len(s):
                w = "_".join(s[i:j])
                if w in freq or j == i + 1: sc, rest = best(j); c.append((math.log(freq.get(w, .1) / total) + sc, (w,) + rest))
        return max(c)
    return best(0)[1]
print(segment("học sinh rất giỏi môn sinh học")); print(segment("học sinh học sinh học"), "<- wrong: word frequency alone cannot see the grammar")
def strip(s): return "".join(c for c in U.normalize("NFD", s) if U.category(c) != "Mn").replace("đ", "d").replace("Đ", "D")
print("without diacritics:", sorted({w for w in "ma má mà mả mã mạ".split()}), "->", {strip(w) for w in "ma má mà mả mã mạ".split()})
```

::play unicode::

Câu thứ hai bị tách sai vì mô hình chỉ biết tần suất từng từ: "học_sinh" hay gặp hơn "sinh_học". Muốn đúng cần ngữ cảnh, như bigram, CRF ([[hmm-crf]]) hoặc mạng nơ-ron.

Bỏ dấu thì sáu từ khác nghĩa thành một: vì vậy tìm kiếm nên lập chỉ mục cả hai dạng, ưu tiên khớp có dấu.

## Thuế tokenizer

Tokenizer học chủ yếu từ tiếng Anh sẽ cắt tiếng Việt thành nhiều mảnh hơn: **đắt hơn, chậm hơn, ngữ cảnh thực ngắn hơn**. Ví dụ dưới là trường hợp cực đoan (BPE học thuần tiếng Anh); tokenizer đa ngữ ngày nay đỡ hơn nhiều, nhưng hãy đo trên văn bản của bạn trước khi chọn model.

```python
from collections import Counter
english = ("students are very good at biology and the teacher is happy because students study every day . "
           "good students read the book and the teacher helps every student study biology at school . ") * 3
def train(text, merges):
    W = Counter(tuple(w) + ("_",) for w in text.split()); out = []
    for _ in range(merges):
        P = Counter()
        for w, c in W.items():
            for x in zip(w, w[1:]): P[x] += c
        if not P: break
        m = P.most_common(1)[0][0]; out.append(m); W = Counter({merge(w, m): c for w, c in W.items()})
    return out
def merge(w, m):
    o, i = [], 0
    while i < len(w):
        if w[i:i+2] == m: o.append(w[i] + w[i+1]); i += 2
        else: o.append(w[i]); i += 1
    return tuple(o)
rules = train(english, 80)
def encode(s):
    out = []
    for w in U.normalize("NFC", s).lower().split():
        t = tuple(w) + ("_",)
        for m in rules: t = merge(t, m)
        out += [p for x in t for p in ([x] if x.isascii() else [f"<{b:02x}>" for b in x.encode()])]      # unseen letters fall back to bytes
    return out
for name, s in (("English", "Students are very good at biology"), ("Vietnamese", "Học sinh rất giỏi môn sinh học")): t = encode(s); print(f"{name:10s} {len(t):2d} tokens for {len(s.split())} words:", " ".join(t[:14]))
```

## Chuyển giao giữa ngôn ngữ

- **mBERT, XLM-R, mT5**: một encoder cho 100 ngôn ngữ. Fine-tune bằng tiếng Anh, chạy được tiếng Việt (**zero-shot cross-lingual**), vì các ngôn ngữ chia sẻ không gian ẩn.
- **Dịch**: translate-train, translate-test; bitext mining bằng LASER, LaBSE; **NLLB** cho 200 ngôn ngữ; **back-translation** tạo dữ liệu song ngữ từ đơn ngữ.
- **Pretrain tiếp** (CPT) trên dữ liệu bản ngữ, thêm token mới, rồi SFT và RL. Ví dụ gần đây: VAI-1.3 (12/2026) dựng từ Nemotron 3 Super 120B.
- **Rủi ro**: quên tiếng Anh; dữ liệu dịch máy có "văn dịch"; benchmark dịch không phản ánh văn hóa.

**Đo chuyển giao bằng gì?**

| Bộ | Đo gì | Phủ | Tiếng Việt |
|---|---|---|---|
| XNLI | suy luận câu, dịch từ tiếng Anh | 15 ngôn ngữ | có |
| XQuAD, MLQA | đọc hiểu trích đoạn | 11 và 7 ngôn ngữ | có |
| XCOPA | nhân quả đời thường | 11 ngôn ngữ | có |
| TyDi QA | hỏi đáp **viết trực tiếp** bằng từng tiếng | 11 ngôn ngữ | không |
| MGSM | 250 bài toán GSM8K dịch tay | 10 ngôn ngữ | không |
| Belebele | đọc hiểu trắc nghiệm **song song** | 122 biến thể | có |

Bộ song song (cùng câu, khác tiếng) cho phép so hai ngôn ngữ trực tiếp. Bộ viết bản ngữ thì sát thực tế hơn, nhưng điểm giữa các tiếng không so được với nhau.

::more Benchmark dịch có thay được benchmark bản ngữ không?::

[Thellmann 2026](https://arxiv.org/abs/2610.38788) cho 29 model làm cả MMLU dịch máy lẫn bài thi viết bằng tiếng bản ngữ của năm ngôn ngữ Bắc Âu và Baltic. Điểm MMLU dịch dự đoán khá tốt bài thi theo **chương trình học** (kiến thức chung). Với **kiến thức riêng về Thụy Điển**, nó không cho thêm thông tin nào có ý nghĩa thống kê. Suy ra cho tiếng Việt: MMLU dịch đo được khả năng đọc và kiến thức phổ thông, không đo được hiểu biết về Việt Nam.

::end::

::more Phương ngữ cũng chịu thuế::

[The Dialect Tax](https://arxiv.org/abs/2608.24952) so các cặp câu tiếng Anh cùng nghĩa, khác phương ngữ. Khoảng cách xuất hiện ở **mọi khâu**: tokenizer, pretrain, reward model, lúc suy luận. Đổi sang tokenizer theo ký tự cũng không xóa được. Vậy sửa một khâu là chưa đủ; hãy đo riêng từng phương ngữ.

::end::

::more Học thêm một thứ tiếng có làm đổi tiếng kia?::

Có. [Mukherjee 2026](https://arxiv.org/abs/2608.26576) train 40 model giống hệt nhau, chỉ khác ngôn ngữ thứ hai: vị trí của các khái niệm tiếng Anh lệch đi nhiều hơn mức do ngẫu nhiên, rõ nhất ở các lớp giữa.

::end::

## Tài nguyên tiếng Việt

| Loại | Tên |
|---|---|
| Encoder | PhoBERT, ViSoBERT, ViDeBERTa |
| Seq2seq | ViT5, BARTpho |
| LLM | PhoGPT, Vistral, SeaLLM, Sailor, VAI |
| Đọc hiểu, NLI | UIT-ViQuAD, ViNLI, ViLegalNLI |
| Đánh giá LLM | VMLU, ViLLM-Eval, VLegal-Bench |
| Truy hồi | Zalo Legal, VN-MTEB, BKAI |
| Cộng đồng | VLSP (thi hằng năm), underthesea |

Danh sách này để tra cứu; kiểm tra giấy phép và ngày cập nhật trước khi dùng.

```quiz
Q: Vì sao phải chuẩn hóa NFC trước khi xử lý tiếng Việt?
A: Cùng một chữ có thể được mã hóa bằng nhiều chuỗi Unicode; không chuẩn hóa thì so sánh và đếm đều sai.
Q: "Thuế tokenizer" gây hại gì?
A: Cùng nội dung tốn nhiều token hơn, nên đắt hơn, chậm hơn và ngữ cảnh dùng được ngắn hơn.
Q: Zero-shot cross-lingual là gì?
A: Fine-tune trên một ngôn ngữ rồi dùng thẳng cho ngôn ngữ khác nhờ biểu diễn đa ngữ chung.
```
