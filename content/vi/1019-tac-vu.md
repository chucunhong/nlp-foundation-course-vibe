---
id: tac-vu
title: Bản đồ tác vụ NLP: đầu vào, đầu ra, cách chấm
part: 1
level: 1
minutes: 35
prereq: phan-loai trich-xuat hoi-dap
---
Hầu hết bài toán chữ trong công ty là một trong khoảng ba mươi tác vụ quen. Nhận ra **tên** của nó thì tìm được dữ liệu, độ đo và mốc so có sẵn, thay vì tự nghĩ lại từ đầu.

## Năm hình dạng

| Hình dạng | Đầu ra | Cách chấm |
|---|---|---|
| Phân loại | một hay nhiều nhãn | F1, AUC ([[do-do-phan-loai]]) |
| Gắn nhãn chuỗi, trích đoạn | nhãn cho từng đoạn | F1 theo đoạn |
| So cặp | độ giống, có suy ra không | tương quan, F1 |
| Xếp hạng | danh sách | nDCG, Recall@k ([[do-do-truy-hoi]]) |
| Sinh | văn bản | COMET, LLM chấm, người ([[do-do-sinh]]) |

Một LLM làm được cả năm, nhưng cách chấm **vẫn theo hình dạng của đầu ra**.

## Danh sách tra cứu

| Tác vụ | Câu hỏi | Bộ dữ liệu, độ đo | Bẫy |
|---|---|---|---|
| Cảm xúc, **emotion** | khen hay chê? vui hay giận? | SST, GoEmotions | mỉa mai; nhiều nhãn cùng lúc |
| **Stance** (lập trường) | ủng hộ hay phản đối *điều này*? | SemEval-2016 T6 | khác cảm xúc: câu giận dữ vẫn có thể ủng hộ |
| Lời thù ghét, độc hại | có vi phạm không? | HateXplain | người gắn nhãn bất đồng; phương ngữ bị oan ([[an-toan]]) |
| **Argument mining** | đâu là luận điểm, đâu là lý lẽ? | luận của học sinh | ranh giới mờ |
| Kiểm chứng tin | đúng, sai, thiếu bằng chứng? | FEVER | bằng chứng cũ |
| Diễn đạt lại, giống nghĩa | hai câu cùng nghĩa? | MRPC, PAWS, STS-B | trùng từ mà khác nghĩa |
| **NLI** | A có suy ra B? | SNLI, MNLI | model chỉ đọc B cũng đoán được |
| Từ khóa | cụm nào đại diện cho bài? | Inspec, F1@k | nhiều đáp án đúng |
| **Đơn giản hóa** | viết lại cho dễ đọc | **SARI** | làm mất ý |
| **Data-to-text** | bảng → lời | WebNLG, ToTTo; PARENT | bịa số không có trong bảng |
| **Sinh câu hỏi** | đoạn → câu hỏi | SQuAD đảo chiều | câu hỏi trùng nguyên văn, quá dễ |
| Sửa ngữ pháp | sửa lỗi, giữ ý | CoNLL-14, BEA-19; $F_{0.5}$ | sửa quá tay |
| Chuyển văn phong | trang trọng ↔ thân mật | GYAFC | đổi luôn nội dung |
| **Ẩn dụ**, thành ngữ | nghĩa đen hay nghĩa bóng? | VUA, MAGPIE | dịch từng chữ |
| Kỹ thuật **tuyên truyền** | đoạn nào dùng mẹo thuyết phục gì? | SemEval-2020 T11 | lẫn ý kiến với thủ thuật |
| **Chấm bài luận** | bài này mấy điểm? | ASAP; QWK | thưởng bài dài, bị viết mẹo để lấy điểm |
| **Gloss** từng hình vị | chú giải tiếng ít tài liệu | SIGMORPHON 2023 | rất ít dữ liệu ([[da-ngu]]) |
| **Chuyển tự** | "Moskva" ↔ "Москва" | độ chính xác, CER | nhiều cách viết đúng |
| Text-to-SQL | câu hỏi → truy vấn | Spider, BIRD; đúng khi chạy | chạy ra đúng do may |
| Hỏi trên bảng, tài liệu | bảng, ảnh trang → đáp án | WikiTableQuestions, DocVQA | mất cấu trúc khi trích chữ |

## Từ khóa không cần huấn luyện: RAKE

Cắt câu ở từ dừng và dấu câu để được cụm ứng viên. Điểm mỗi từ = (tổng độ dài các cụm chứa nó) ÷ (số lần xuất hiện); điểm cụm = tổng điểm các từ. **TextRank** thay bằng PageRank trên đồ thị từ đứng gần nhau; **YAKE** dùng đặc trưng thống kê; **KeyBERT** so embedding của cụm với cả bài.

```python
import re
from collections import Counter, defaultdict
STOP = set("a an and are as at be by for from in is it of on or that the this to used with we can".split())
def rake(text, top=5):
    phrases = []
    for part in re.split(r"[.,;:()\n]", text.lower()):
        cur = []
        for w in part.split() + ["the"]:
            if w in STOP: phrases += [tuple(cur)] if cur else []; cur = []
            else: cur.append(w)
    freq, deg = Counter(), Counter()
    for p in phrases:
        for w in p: freq[w] += 1; deg[w] += len(p)
    return sorted({" ".join(p): sum(deg[w] / freq[w] for w in p) for p in phrases}.items(), key=lambda x: -x[1])[:top]
text = """Large language models are trained on web text. Retrieval augmented generation is used with large language models
to cite sources. Dense retrieval and sparse retrieval can be combined."""
for p, s in rake(text): print(f"{s:5.1f}  {p}")
```

Bản này thích cụm dài. Nó vẫn là mốc tốt để xem LLM có thật sự hơn không.

## Đơn giản hóa: SARI nhìn cả câu gốc

BLEU chỉ so với đáp án nên **chép y nguyên** câu gốc cũng được điểm cao. **SARI** so với cả câu gốc và chấm ba việc: từ được **thêm** đúng, từ được **giữ** đúng, từ được **bỏ** đúng.

```python
def sari1(src, out, ref):                                        # unigram, one reference: enough to see the idea
    S, O, R = (set(x.lower().split()) for x in (src, out, ref))
    def f1(sys, gold): return 1. if not sys and not gold else 2 * len(sys & gold) / (len(sys) + len(gold)) if sys and gold else 0.
    add, keep = f1(O - S, R - S), f1(O & S, R & S); D, G = S - O, S - R
    delete = len(D & G) / len(D) if D else float(not G)
    return (add + keep + delete) / 3, add, keep, delete
def overlap(out, ref): o = out.split(); return sum(w in ref.split() for w in o) / len(o)
src = "the physician administered the medication to the patient"; ref = "the doctor gave the drug to the patient"
for name, out in {"copy the source": src, "good simplification": "the doctor gave the medicine to the patient", "delete too much": "the doctor"}.items():
    s = sari1(src, out, ref); print(f"{name:20s} word overlap {overlap(out, ref):.2f}   SARI {s[0]:.2f}  (add {s[1]:.2f}, keep {s[2]:.2f}, delete {s[3]:.2f})")
```

Nhìn dòng cuối: câu cụt có độ trùng từ **cao nhất** vì mọi chữ của nó đều nằm trong đáp án. SARI phạt nó ở phần giữ.

::more Cắt văn bản theo chủ đề: TextTiling và độ đo Pk::

Biên bản họp dài không có tiêu đề: chuyển chủ đề ở đâu? **TextTiling** ([Hearst 1997](https://aclanthology.org/J97-1003/)) dựa vào một điều đơn giản: cùng chủ đề thì từ lặp lại. Ở mỗi khe giữa hai câu, so vài câu trước với vài câu sau. Khe nào là **thung lũng sâu** (giống nhau ít hơn hẳn hai bên) thì cắt.

```python
import numpy as np
from collections import Counter
STOP = set("the a an and is are of in on to for it its with by at".split())
text = """The cat sleeps on the sofa. A cat hunts mice at night. Kittens drink milk and the cat purrs. The mice fear the cat.
The train leaves the station at noon. A ticket for the train is cheap. The station sells ticket and coffee. The train is late.
Rice grows in wet fields. Farmers plant rice in spring. The fields need water. Farmers harvest rice in autumn."""
sents = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
bags = [Counter(w for w in s.lower().split() if w not in STOP) for s in sents]

def cos(a, b): return sum(a[w] * b[w] for w in a) / (np.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values())) or 1)
def gap_scores(bags, k=2):                                    # similarity of the k sentences before and after each gap
    return [cos(sum(bags[max(0, i-k):i], Counter()), sum(bags[i:i+k], Counter())) for i in range(1, len(bags))]
def depth(g):                                                 # how deep is the valley compared with the peaks on both sides
    return [max(g[:i+1]) - g[i] + max(g[i:]) - g[i] for i in range(len(g))]

g = gap_scores(bags); d = depth(g)
for i, (a, b) in enumerate(zip(g, d), 1): print(f"gap {i:2d}|{i+1:<2d} similarity {a:.2f} depth {b:.2f} {'#' * int(20 * b)}")
cuts = sorted(int(i) + 1 for i in np.argsort(d)[-2:])
print("cut after sentences", cuts)

def pk(ref, hyp, n):                                          # chance that a window's two ends are judged differently
    k = max(1, round(n / (len(ref) + 1) / 2)); seg = lambda cuts, i: sum(c <= i for c in cuts)
    return np.mean([(seg(ref, i) == seg(ref, i+k)) != (seg(hyp, i) == seg(hyp, i+k)) for i in range(n - k)])
for name, h in {"TextTiling": cuts, "one sentence off": [3, 8], "no cuts": []}.items(): print(f"{name:17s} Pk = {pk([4, 8], h, len(sents)):.2f}")
assert cuts == [4, 8]
```

Thay số đếm từ bằng embedding thì được cách "cắt theo nghĩa" trong [[rag]].

Chấm bằng F1 trên vị trí cắt thì quá gắt: lệch một câu cũng tính là sai hẳn. **Pk** trượt một cửa sổ và hỏi hai đầu có cùng đoạn không; càng thấp càng tốt, lệch ít bị phạt ít. **WindowDiff** ([Pevzner & Hearst 2002](https://aclanthology.org/J02-1002/)) sửa vài chỗ thiên lệch của Pk bằng cách đếm số ranh giới trong cửa sổ.

::end::

::more Bốn tác vụ nữa hay bị quên::

| Tác vụ | Câu hỏi | Bẫy |
|---|---|---|
| **Quan hệ thời gian** (TimeML, TempEval) | việc nào xảy ra trước? "thứ Ba tới" là ngày nào? | phải biết ngày viết văn bản |
| **Tóm tắt nhiều tài liệu** | mười bài báo cùng sự kiện → một đoạn | trùng ý, nguồn mâu thuẫn nhau |
| **Sinh cách gọi** (referring expression) | gọi "nó", "con mèo" hay "con mèo đen" để người nghe nhận ra đúng vật? | gọi thiếu thì nhầm, gọi thừa thì gây hiểu lầm |
| **Đại từ bị lược** (zero pronoun) | "Ăn chưa? Rồi." Ai ăn? | tiếng Việt, Trung, Nhật bỏ chủ ngữ; dịch sang tiếng Anh phải đoán lại |

::end::

## Theo dõi trạng thái hội thoại

Trợ lý đặt chỗ phải nhớ mọi ô đã điền qua nhiều lượt: `{thành phố: Huế, ngày: mai, số người: 2}`. Đó là **dialogue state tracking** (DST). Độ đo **joint goal accuracy** (JGA): một lượt chỉ đúng khi **mọi ô** đều đúng.

**Tính tay:** 5 ô, mỗi ô đúng 95%, lỗi độc lập: $0{,}95^5=77\%$. Chỉ số theo ô trông đẹp, người dùng lại thấy cứ bốn lượt có một lượt sai.

::play jga::

Bộ dữ liệu chuẩn: **MultiWOZ**. Nhãn của nó từng sai nhiều đến mức phải sửa qua nhiều phiên bản, một lời nhắc rằng trần của độ đo là chất lượng nhãn. Với LLM, trạng thái chính là **tham số gọi công cụ** ([[agent]]), và chấm bằng trạng thái cuối của cơ sở dữ liệu.

## Trước khi bắt tay làm

1. Gọi tên tác vụ và hình dạng đầu ra. 2. Tìm bộ dữ liệu công khai gần nhất, đọc 50 mẫu. 3. Chạy mốc ngớ ngẩn (nhãn phổ biến nhất, chép câu gốc, 3 câu đầu). 4. Chạy LLM với prompt đơn giản. 5. Chỉ khi hai mốc này thiếu mới tính chuyện huấn luyện ([[it-nhan]], [[fine-tune-thuc-te]]).

> **Bẫy "chỉ đọc một nửa":** trên SNLI, model chỉ xem câu giả thuyết, không xem tiền đề, vẫn đoán đúng khoảng hai phần ba, vì người viết để lại dấu vết (câu mâu thuẫn hay có "không"). Hãy luôn thử giấu một phần đầu vào.

```quiz
Q: Stance khác cảm xúc ở đâu?
A: Stance là lập trường với một mục tiêu cụ thể; một câu giận dữ vẫn có thể ủng hộ mục tiêu đó.
Q: Vì sao SARI hợp với đơn giản hóa hơn BLEU?
A: Nó so với cả câu gốc nên phạt việc chép y nguyên, và chấm riêng việc thêm, giữ, bỏ từ.
Q: 10 ô, mỗi ô đúng 95%: JGA khoảng bao nhiêu?
A: Khoảng 0,95^10 = 60% nếu lỗi độc lập.
Q: Mốc "chỉ đọc giả thuyết" trong NLI cho biết gì?
A: Bộ dữ liệu có dấu vết từ cách viết, nên điểm cao không chứng tỏ model hiểu quan hệ giữa hai câu.
```
