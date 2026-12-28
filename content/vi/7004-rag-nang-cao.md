---
id: rag-nang-cao
title: RAG nâng cao: GraphRAG, Self-RAG, CRAG và agentic RAG
part: 7
level: 3
minutes: 40
prereq: rag
---
RAG cơ bản tìm một lần rồi trả lời. Nó thất bại ở ba loại câu hỏi: **nhiều bước** ("vợ của người sáng lập công ty X học trường nào?"), **toàn cục** ("các chủ đề chính của kho này là gì?"), và **không có đáp án**.

## Bản đồ các dòng RAG

| Dòng | Ý chính | Đại diện |
|---|---|---|
| Naive → Advanced → Modular | thêm viết lại, rerank, rồi tháo thành mô-đun | |
| **Tự đánh giá** | mô hình quyết định có tìm không, bằng chứng tốt không | **Self-RAG**, **CRAG**, Adaptive-RAG |
| **Đồ thị** | trích thực thể và quan hệ | **GraphRAG**, LightRAG, HippoRAG |
| **Phân cấp** | cây tóm tắt | **RAPTOR** |
| **Lặp** | tìm xen kẽ suy luận | IRCoT, FLARE, Self-Ask, Iter-RetGen |
| **Agentic** | agent tự chọn công cụ, tự dừng | ReAct + tìm kiếm |
| **Học bằng RL** | thưởng khi trả lời đúng | **Search-R1**, R1-Searcher, DeepResearcher |
| **Đa phương thức** | tìm trên ảnh trang | ColPali, VisRAG |
| **Trong kiến trúc** | tìm kiếm nằm trong model | REALM, RETRO, Atlas, kNN-LM |

## Self-RAG và CRAG

**CRAG**: một bộ chấm nhẹ xếp kết quả tìm kiếm thành *đúng* (lọc lấy ý chính), *sai* (bỏ, chuyển sang tìm web), *mơ hồ* (làm cả hai).
**Self-RAG**: model học sinh ra **token phản tư**: có cần tìm? đoạn này liên quan? câu vừa viết có được chống đỡ?

## Agentic RAG

Tìm kiếm trở thành **công cụ** mà model gọi trong vòng lặp: nghĩ → tìm → đọc → còn thiếu gì? → tìm tiếp → trả lời.

::play agentic::

```python
import re
KB = {"d1": "Công ty Sao Mai do Trần An sáng lập năm 2010", "d2": "Trần An kết hôn với Lê Bình", "d3": "Lê Bình tốt nghiệp Đại học Bách khoa",
      "d4": "Sao Mai có trụ sở ở Đà Nẵng", "d5": "Đại học Bách khoa thành lập năm 1956",
      "d6": "Phạm Cường tốt nghiệp Đại học Y"}
STOP = set("của người nào ai là học trường với do công ty năm".split())
def search(q, k=1, skip=()):
    w = set(re.findall(r"\w+", q.lower())) - STOP
    s = sorted(((len(w & set(re.findall(r"\w+", t.lower()))), i) for i, t in KB.items() if i not in skip), key=lambda x: (-x[0], x[1]))
    return [(i, KB[i]) for n, i in s[:k] if n > 0]

question = "Vợ của người sáng lập công ty Sao Mai tốt nghiệp trường nào"
print("one shot:", search(question, 2))

PLAN = [("người sáng lập {x}", r"do (\w+ \w+) sáng lập"), ("{x} kết hôn", r"kết hôn với (\w+ \w+)"), ("{x} tốt nghiệp", r"tốt nghiệp (.+)")]
def agent(x):                                  # a real agent has the LLM write each query; the control flow is the same
    trail, seen = [], []
    for template, pattern in PLAN:
        for doc, text in search(template.format(x=x), k=3, skip=seen):
            m = re.search(pattern, text)
            if m and x.lower() in text.lower():     # the evidence must be about x, not merely similar
                x = m[1]; seen.append(doc); trail.append((template, doc, x)); break
        else: return "Không tìm thấy", trail    # stop instead of guessing
    return x, trail
ans, trail = agent("Sao Mai"); print("multi-step:", ans); [print("  ", t) for t in trail]
print("unknown company:", agent("Hoa Đào")[0]); assert ans == "Đại học Bách khoa" and agent("Hoa Đào")[0] == "Không tìm thấy"
```

Tìm một lần bỏ sót `d2` ("Trần An kết hôn với Lê Bình"), mắt xích nối hai đầu, vì câu hỏi không nhắc hai tên này. Nó có thể vớ được một đoạn về "tốt nghiệp" nhưng không biết đó có phải người cần tìm. Dòng kiểm tra `x in text` cũng quan trọng: bỏ nó đi, agent sẽ trả lời tự tin về công ty "Hoa Đào" không hề có trong kho. Hãy thử.

::more Đừng chỉ đưa cho agent một nút tìm kiếm::

**Đừng chỉ đưa cho agent một nút tìm kiếm.** Một đoạn trích đúng tài liệu nhưng thiếu bảng số thì tìm lại bao nhiêu lần cũng vậy. Bộ công cụ hay dùng giống hệ thống file:

| Công cụ | Việc |
|---|---|
| `search` | tìm tài liệu trong cả kho, bằng chỉ mục sẵn có |
| `open` | mở một tài liệu |
| `navigate` | nhảy tới trang, mục, vùng |
| `read` | đọc nội dung ở đó |
| `grep` | tìm chuỗi trong tài liệu đang mở |

[Mistral](https://mistral.ai/news/agentic-search/) đo trên FinanceBench (hồ sơ tài chính, trung bình khoảng 147 trang): từ RAG một lần sang vòng lặp chỉ có `search` đã tăng độ đúng 47–53 điểm; thêm các công cụ điều hướng giảm độ trễ p90 từ 255 xuống 154 giây. Đây là số của nhà cung cấp. Cũng lưu ý 154 giây vẫn là rất lâu: câu hỏi tra cứu đơn giản, tài liệu ngắn thì RAG một lần vẫn là lựa chọn đúng.

::end::

## GraphRAG

1. LLM trích (thực thể, quan hệ, thực thể) từ mỗi đoạn.
2. Phân cộng đồng trên đồ thị (thuật toán **Leiden**), LLM tóm tắt từng cộng đồng.
3. Câu hỏi cục bộ: đi từ thực thể ra lân cận. Câu hỏi toàn cục: tổng hợp các bản tóm tắt.

Đắt khi lập chỉ mục. **LazyGraphRAG, LightRAG** giảm chi phí. **HippoRAG** chạy **Personalized PageRank** từ các thực thể trong câu hỏi: nhảy nhiều bước trong một lần tìm.

```python
import numpy as np
ents = ["Sao Mai", "Trần An", "Lê Bình", "Bách khoa", "Đà Nẵng", "1956"]; edges = [(0, 1), (1, 2), (2, 3), (0, 4), (3, 5)]
A = np.zeros((6, 6))
for i, j in edges: A[i, j] = A[j, i] = 1
P = A / A.sum(0); seed = np.eye(6)[0]; r = seed.copy()
for _ in range(100): r = .15 * seed + .85 * P @ r               # restart at the query's entity
print("personalized PageRank:", dict(zip(ents, r.round(3).tolist())))
```

## Đọc nhiều đoạn: nối vào prompt hay gộp trong decoder

Cách thường dùng là nối $k$ đoạn vào prompt: chi phí attention tăng theo $(kL)^2$ và đoạn ở giữa dễ bị bỏ quên. **Fusion-in-Decoder** (FiD, 2020) cho encoder T5 đọc **từng cặp (câu hỏi, đoạn) riêng**, rồi decoder nhìn vào mọi trạng thái đã mã hóa cùng lúc: chi phí encoder là $kL^2$, không có thứ tự giữa các đoạn nên không lệch vị trí. FiD đọc được 100 đoạn từ năm 2020. Ý này sống tiếp ở **tái dùng KV của từng đoạn** (Block-Attention, CacheBlend): tính trước KV cho mỗi đoạn, ghép lại khi hỏi, chấp nhận mất tương tác giữa các đoạn hoặc tính lại một phần.

::more Chia để trị cho văn bản dài::

Thay vì đưa cả cuốn sách vào một prompt, chia cho nhiều lượt đọc rồi gộp. [Nghiên cứu ở ICLR 2026](https://www.together.ai/blog/plan-divide-conquer) tách sai số thành ba nguồn:

| Nguồn nhiễu | Khi nào lớn | Cách giảm |
|---|---|---|
| **Model** | đoạn càng dài, lẫn càng nhanh (tăng nhanh hơn tuyến tính) | chia nhỏ hơn |
| **Việc** | đoạn này cần thông tin ở đoạn kia | chia to hơn, hoặc đừng chia |
| **Người gộp** | câu trả lời từng phần thiếu thứ cần để gộp | **viết lại đề cho người đọc từng phần** |

Ví dụ của nguồn thứ ba: tìm số **nhỏ thứ hai** trong $[5,1,9]$ và $[2,8,7]$. Bảo mỗi người "tìm số nhỏ thứ hai" thì nhận về 5 và 7, gộp ra sai. Bảo "trả về **hai số nhỏ nhất**" thì nhận $\{1,5\}$ và $\{2,7\}$, gộp ra đúng là 2. Model yếu chia đúng cách có thể thắng model mạnh đọc một lần; nhưng nếu manh mối ở trang 1 chỉ có nghĩa khi đọc tới trang 100 thì một người đọc hết vẫn hơn.

::end::

## Bao nhiêu là đủ?

Mỗi bước thêm chi phí, độ trễ và chỗ sai. Agent sai 5% mỗi bước thì sau 10 bước chỉ còn 60% đúng ($0.95^{10}$). Bắt đầu từ RAG lai + rerank, đo, rồi mới thêm vòng lặp cho loại câu hỏi thật sự cần.

```quiz
Q: Vì sao câu hỏi nhiều bước làm RAG một lần thất bại?
A: Đoạn cần tìm nhắc tới thực thể trung gian không có trong câu hỏi, nên không giống câu hỏi.
Q: CRAG làm gì khi bằng chứng bị chấm là sai?
A: Bỏ chúng và chuyển sang nguồn khác, như tìm kiếm web.
Q: GraphRAG trả lời câu hỏi toàn cục bằng cách nào?
A: Tổng hợp từ các bản tóm tắt của từng cộng đồng trong đồ thị thực thể.
Q: Search-R1 khác prompt ReAct ở đâu?
A: Model được huấn luyện bằng RL để biết khi nào và tìm gì, với phần thưởng là trả lời đúng.
```
