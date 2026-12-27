---
id: trich-xuat
title: Trích xuất thông tin, vai nghĩa và nghĩa của từ
part: 1
level: 2
minutes: 40
prereq: hmm-crf cu-phap
---
Biến văn bản tự do thành bảng dữ liệu: ai, làm gì, với ai, khi nào. Đây là việc doanh nghiệp cần nhiều nhất, và ngày nay thường làm bằng LLM + JSON.

## Chuỗi tác vụ

| Tác vụ | Ví dụ đầu ra |
|---|---|
| **NER** | [Trần An]PER, [Sao Mai]ORG |
| **Liên kết thực thể** | "Paris" → thành phố hay Paris Hilton? |
| **Trích quan hệ** | (Trần An, sáng lập, Sao Mai) |
| **Trích sự kiện** | Mua lại{bên mua, bên bán, giá, ngày} |
| **Thời gian** | "thứ Hai tới" trong bài viết ngày 29/12/2026 → 2027-01-04 |
| **Gán vai nghĩa (SRL)** | [An]tác nhân [đưa]động từ [Bình]người nhận [sách]vật |
| **Đồng tham chiếu** | "ông ấy" = Trần An |

## Trích quan hệ: năm cách, theo thời gian

1. **Mẫu tay** (Hearst 1992): "X như A, B và C" → A, B, C là một loại X. Chính xác cao, độ phủ thấp.
2. **Có giám sát**: phân loại từng cặp thực thể.
3. **Bootstrapping**: từ vài cặp mồi tìm ra mẫu, từ mẫu tìm thêm cặp. Nguy cơ **trôi nghĩa**.
4. **Giám sát từ xa** (Mintz 2009): câu chứa cặp có trong kho tri thức thì coi là ví dụ dương; nhiễu nhưng rất nhiều.
5. **LLM**: mô tả lược đồ, yêu cầu JSON.

```python
import re
from collections import Counter
text = """Các loài mèo lớn như hổ, sư tử và báo sống ở nhiều nơi. Trái cây như xoài, ổi và mít rất ngọt.
Hà Nội là thủ đô của Việt Nam. Paris là thủ đô của Pháp. Tokyo, thủ đô của Nhật Bản, rất đông. Lyon là thành phố của Pháp."""
for m in re.finditer(r"([\w ]+?) như ([\w ,]+?)(?= sống| rất)", text): print("Hearst:", m[1].strip().lower(), "->", re.split(r", | và ", m[2]))

def bootstrap(text, seeds, rounds=2):                       # DIPRE / Snowball in miniature
    pairs, patterns, cap = set(seeds), set(), r"([A-ZĐ]\w+(?: [A-ZĐ]\w+)*)"
    for _ in range(rounds):
        for a, b in list(pairs):
            for m in re.finditer(re.escape(a) + r"(.{3,25}?)" + re.escape(b), text): patterns.add(m[1])
        for p in patterns: pairs |= set(re.findall(cap + re.escape(p) + cap, text))
        print("patterns", patterns, "\npairs   ", sorted(pairs))
bootstrap(text, {("Hà Nội", "Việt Nam"), ("Tokyo", "Nhật Bản")})
```

Từ hai cặp mồi, hệ tự tìm ra (Paris, Pháp). Nếu mẫu học được chỉ là " của ", nó sẽ nhặt cả (Lyon, Pháp): đó là trôi nghĩa.

::play drift::

## Nghĩa của từ (WSD)

"Đường" là con đường hay đường ăn? **WordNet** chia nghĩa thành synset. Cách làm: **Lesk** (đếm từ trùng giữa định nghĩa và ngữ cảnh) → phân loại có giám sát → láng giềng gần nhất trên embedding BERT của từng nghĩa. Mốc phải vượt: luôn chọn **nghĩa phổ biến nhất**.

```python
senses = {"đường ăn": "chất ngọt màu trắng dùng nấu ăn pha nước uống", "đường đi": "lối đi cho xe cộ người đi lại giữa hai nơi"}
def lesk(context): c = set(context.lower().split()); return max(senses, key=lambda s: len(c & set(senses[s].split())))
for s in ("cho hai thìa đường vào pha nước chanh", "con đường này nhiều xe cộ qua lại"): print(s, "->", lesk(s))
```

## Ngữ nghĩa hình thức

- **Logic vị từ**: "Mọi sinh viên đọc một cuốn sách" có hai nghĩa tùy thứ tự $\forall,\exists$.
- **AMR**: đồ thị nghĩa của câu, bỏ qua cách diễn đạt.
- **Semantic parsing**: câu → SQL/lệnh. Ngày nay là **text-to-SQL** (Spider, BIRD), chấm bằng kết quả chạy.
- **NLI**: câu A có suy ra câu B? Dùng lại khắp nơi để kiểm sự thật ([[rag-eval]]).

## Cảm xúc

Từ điển (VADER, SentiWordNet) → Naive Bayes → BERT → LLM. **Aspect-based**: "pin tốt nhưng màn hình tệ" → (pin, +), (màn hình, −). Khó: phủ định, mỉa mai.

## Dùng LLM để trích xuất

Đưa lược đồ, giải mã ràng buộc ([[giai-ma]]), yêu cầu **trích nguyên văn** đoạn làm bằng chứng rồi kiểm bằng code rằng đoạn đó có thật trong văn bản. Cho phép `null`. Khối lượng lớn và nhãn ổn định: chưng cất xuống model nhỏ như GLiNER hoặc BERT.

```quiz
Q: Trôi nghĩa trong bootstrapping là gì?
A: Một mẫu quá chung nhặt cặp sai, cặp sai sinh mẫu sai, lỗi khuếch đại qua mỗi vòng.
Q: Giám sát từ xa tạo nhãn thế nào, và vì sao nhiễu?
A: Mọi câu chứa cặp thực thể có quan hệ trong kho tri thức được coi là ví dụ; nhưng câu có thể nhắc cả hai mà không nói về quan hệ đó.
Q: Cách rẻ để bắt LLM trích xuất bịa?
A: Bắt trả về đoạn nguyên văn làm bằng chứng và kiểm bằng code rằng đoạn ấy xuất hiện trong nguồn.
```
