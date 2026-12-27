---
id: rag-eval
title: Đánh giá RAG: RAG Triad, RAGAS, RAGChecker, nugget
part: 8
level: 2
minutes: 55
prereq: rag do-do-truy-hoi
---
RAG có hai nửa có thể hỏng riêng: **tìm** và **viết**. Một điểm tổng không cho biết sửa chỗ nào. Mọi khung đánh giá RAG đều là các cách so **bốn thứ**: câu hỏi $Q$, ngữ cảnh $C$, câu trả lời $A$, đáp án chuẩn $G$.

## RAG Triad

```text
              Q  câu hỏi
            ↗   ↖
 1 context      3 answer
   relevance      relevance
        ↙         ↖
  C ngữ cảnh ◄──── A trả lời
        2 groundedness
```

1. **Context relevance** (Q–C): ngữ cảnh lấy về có liên quan không?
2. **Groundedness / faithfulness** (C–A): mỗi ý trong câu trả lời có được ngữ cảnh chống đỡ không?
3. **Answer relevance** (Q–A): có trả lời đúng điều được hỏi không?

Không cần đáp án chuẩn, nên chạy được trên câu hỏi thật của người dùng.

> **Bẫy lớn nhất:** Triad đạt cả ba **vẫn có thể sai**. Nếu tài liệu lấy về đã cũ hoặc sai, câu trả lời bám sát nó vẫn sai. Triad đo tính nhất quán, không đo sự thật. Cũng không cho biết đã **bỏ sót** tài liệu nào. Muốn vậy phải có $G$.

::play triad::

## Đọc triệu chứng

| Ngữ cảnh | Bám nguồn | Đúng câu hỏi | Chẩn đoán | Sửa |
|---|---|---|---|---|
| ✗ | ✓ | ✗ | tìm sai | cắt đoạn, tìm lai, rerank |
| ✓ | ✗ | ✓ | bịa thêm | prompt, model, trích dẫn bắt buộc |
| ✓ | ✓ | ✗ | lạc đề | prompt, viết lại câu hỏi |
| ✗ | ✗ | ✓ | trả lời bằng trí nhớ | cho phép "không biết" |
| ✓ | ✓ | ✓ mà sai so với $G$ | nguồn sai/cũ hoặc thiếu | dữ liệu, recall |

## RAGAS

- **Faithfulness** = số mệnh đề của $A$ suy ra được từ $C$ / tổng số mệnh đề của $A$.
- **Answer relevancy**: LLM đoán ngược vài câu hỏi từ $A$, lấy trung bình cosine với $Q$.
- **Context precision**: trung bình precision@k tại các vị trí có đoạn hữu ích (như AP).
- **Context recall**: số mệnh đề của $G$ tìm thấy trong $C$ / tổng số mệnh đề của $G$. Cần $G$.

**Tính tay:** $A$ có 4 mệnh đề, 3 có trong ngữ cảnh → faithfulness 0,75. $G$ có 5 mệnh đề, ngữ cảnh chứa 4 → context recall 0,8. Đoạn hữu ích ở hạng 1 và 3 → precision $\frac12(1+\frac23)=0.833$.

## RAGChecker: chia theo mệnh đề

So từng mệnh đề của $A$ và $G$ với nhau và với từng đoạn:

| Nhóm | Độ đo |
|---|---|
| Tổng thể | precision, recall, F1 của mệnh đề |
| Tìm kiếm | claim recall, context precision |
| Sinh | **faithfulness**, **context utilization** (có trong ngữ cảnh và có dùng), **hallucination** (sai, không có trong ngữ cảnh), **noise sensitivity** (sai vì chép từ ngữ cảnh), **self-knowledge** (đúng dù ngữ cảnh không có) |

```python
def ragchecker(answer, gold, chunks):
    """answer, gold: sets of atomic claims; chunks: list of claim sets (an LLM or NLI model produces these in practice)."""
    ctx = set().union(*chunks); right, wrong = answer & gold, answer - gold; div = lambda a, b: len(a) / len(b) if b else None
    useful = [bool(c & gold) for c in chunks]; noise = lambda flag: set().union(*[c for c, u in zip(chunks, useful) if u == flag])
    return dict(precision=div(right, answer), recall=div(right, gold), claim_recall=div(gold & ctx, gold), context_precision=sum(useful) / len(chunks),
                faithfulness=div(answer & ctx, answer), context_utilization=div(right & ctx, gold & ctx), hallucination=div(wrong - ctx, answer),
                noise_from_useful=div(wrong & noise(True), answer), self_knowledge=div(right - ctx, answer))
gold = {"12 days leave", "+1 day per 5 years", "unused moves to Q1", "manager approves"}
cases = {
 "good":                ({"12 days leave", "+1 day per 5 years", "unused moves to Q1", "manager approves"}, [gold, {"hotel 1.2M"}]),
 "bad retrieval":       ({"hotel 1.2M"}, [{"hotel 1.2M"}, {"password 90 days"}]),
 "made things up":      ({"12 days leave", "30 days sick pay"}, [gold]),
 "faithful, outdated":  ({"10 days leave", "manager approves"}, [{"10 days leave", "manager approves"}]),
 "answered by memory":  ({"12 days leave", "manager approves"}, [{"password 90 days"}])}
for name, (a, c) in cases.items(): print(f"{name:20s}", {k: round(v, 2) for k, v in ragchecker(a, gold, c).items() if v is not None})
```

"faithful, outdated": faithfulness = 1 nhưng precision chỉ 0,5. Đây chính là cái bẫy ở trên.

## Nugget (TREC RAG)

Người hoặc LLM liệt kê các **nugget** (sự kiện cần có), đánh dấu *vital* hay *okay*; chấm mỗi nugget: có đủ / một phần / không. AutoNuggetizer tự động hóa; tương quan ở mức hệ thống cao, ở mức từng câu yếu hơn.

**Trích dẫn** (ALCE): citation recall (câu có được các nguồn ghi kèm chống đỡ không), citation precision (nguồn nào thừa).

## Từ chối và phạt sai

Bộ kiểm thử phải có câu **không có đáp án**. CRAG benchmark chấm: đúng 1, chấp nhận được 0,5, không trả lời 0, **sai −1**. Accuracy thường khuyến khích đoán bừa; cách chấm này thì không.

```python
def crag(correct, missing, wrong): return round(correct - wrong, 2)
print("always guesses:", dict(accuracy=.6, crag=crag(.6, 0, .4)), "  abstains when unsure:", dict(accuracy=.55, crag=crag(.55, .4, .05)))
import numpy as np
AP = lambda rel: np.mean([(i + 1) / (r + 1) for i, r in enumerate(np.flatnonzero(rel))])
print("context precision by hand:", round(AP([1, 0, 1]), 3))
```

## Vài độ đo khác trong RAGAS

- **Factual correctness**: tách câu trả lời và đáp án thành mệnh đề rồi tính precision, recall, F1. **Answer correctness**: trung bình có trọng số của F1 đó và độ giống về nghĩa.
- **Context entities recall**: số **thực thể** của đáp án có trong đoạn tìm được / tổng số thực thể của đáp án. Hợp với câu hỏi về tên, ngày, địa điểm.
- **Summarization score**: sinh câu hỏi từ văn bản gốc, xem bản tóm tắt trả lời được bao nhiêu, rồi trộn với điểm ngắn gọn (mặc định mỗi bên một nửa).
- **Aspect critic, rubric**: chấm có/không theo một tiêu chí bạn tự viết, hoặc theo thang mô tả từng mức điểm.

## Khung khác

**ARES**: huấn luyện bộ chấm nhỏ từ dữ liệu sinh, dùng ít nhãn người + **PPI** để có khoảng tin cậy ([[llm-judge]]). **RGB**: chịu nhiễu, từ chối, tổng hợp, chống thông tin sai. **RAGTruth**: tập lỗi bịa có nhãn. **FRAMES**, MultiHop-RAG: nhiều bước. **BRIGHT**, MIRAGE. Công cụ: TruLens, RAGAS, DeepEval, Phoenix.

**Agentic RAG**: thêm số lần tìm, chi phí, có dừng đúng lúc không; chạy **nhiều lần** vì kết quả dao động.

## Quy trình thực tế

1. Lấy 50–100 câu hỏi **thật**, gồm câu khó, câu không có đáp án, câu nhiều bước.
2. Gán đoạn đúng và đáp án. Đo tìm kiếm **trước** (Recall@k).
3. Đo sinh với **ngữ cảnh chuẩn** (oracle) để biết trần của phần viết.
4. Đo cả đường ống. Lệch giữa bước 3 và 4 là lỗi do tìm.
5. Triad trên lưu lượng thật, xem tay các ca điểm thấp, đưa chúng vào bộ kiểm thử.

```quiz
Q: Ba cạnh của RAG Triad là gì?
A: Context relevance (câu hỏi–ngữ cảnh), groundedness (ngữ cảnh–trả lời), answer relevance (câu hỏi–trả lời).
Q: Vì sao câu trả lời đạt cả ba cạnh vẫn có thể sai?
A: Nguồn lấy về có thể sai hoặc cũ. Triad đo tính nhất quán chứ không so với sự thật.
Q: Faithfulness thấp nhưng câu trả lời đúng nghĩa là gì?
A: Model trả lời bằng kiến thức riêng, không dựa vào ngữ cảnh. Lần này đúng nhưng không kiểm chứng được.
Q: Làm sao tách lỗi tìm khỏi lỗi viết?
A: Cho model ngữ cảnh chuẩn. Phần sai còn lại là lỗi viết; chênh lệch với đường ống đầy đủ là lỗi tìm.
Q: Vì sao phạt −1 cho câu sai?
A: Để đoán bừa không có lợi hơn thừa nhận không biết.
```
