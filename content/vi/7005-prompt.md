---
id: prompt
title: Prompt, học trong ngữ cảnh và context engineering
part: 7
level: 1
minutes: 35
prereq: ho-model
---
Prompt là cách lập trình rẻ nhất: không huấn luyện, đổi trong vài giây. Từ 2025 trọng tâm chuyển từ "câu chữ thần kỳ" sang **đưa đúng thông tin vào ngữ cảnh**.

## Học trong ngữ cảnh

Đưa vài ví dụ, model làm theo mà **không đổi trọng số**. Giải thích hiện có: induction head tìm và chép mẫu ([[giai-thich]]); suy luận Bayes ẩn; attention mô phỏng vài bước gradient descent.

Điều thực nghiệm cho thấy: định dạng nhất quán rất quan trọng; **thứ tự** ví dụ ảnh hưởng nhiều, ví dụ cuối nặng ký; phân bố nhãn lệch gây thiên lệch; chọn ví dụ **giống câu hỏi** (kNN) tốt hơn ví dụ cố định. Many-shot (hàng trăm ví dụ) dùng được khi ngữ cảnh dài.

## Kỹ thuật theo nhóm

| Nhóm | Kỹ thuật |
|---|---|
| Cơ bản | zero-shot, few-shot, vai trò, chỉ dẫn rõ + định dạng đầu ra |
| Suy luận | **CoT**, zero-shot CoT, self-consistency, least-to-most, step-back, plan-and-solve |
| Tìm kiếm | Tree/Graph of Thoughts |
| Dùng code | PAL, Program of Thoughts: viết code để tính |
| Chuẩn bị trước khi trả lời | **generated knowledge** (viết ra sự thật liên quan rồi mới đáp), **rephrase-and-respond** (diễn đạt lại câu hỏi), **self-discover** (tự chọn và ghép các bước suy luận) |
| Gợi ý, chọn ví dụ | **directional stimulus** (model nhỏ sinh từ khóa gợi ý), **active-prompt** (gán nhãn đúng những câu model phân vân nhất), **ART** (lấy mẫu dùng công cụ từ thư viện) |
| Tốc độ | **skeleton-of-thought**: viết dàn ý, rồi viết các ý song song |
| Prompt viết prompt | **meta-prompting**: nhờ model soạn, soát, sửa prompt theo cấu trúc |
| Tự kiểm | self-refine, Chain-of-Verification |
| Tối ưu tự động | APE, OPRO, **DSPy** (MIPRO), TextGrad, **GEPA** |

Với model suy luận (o1, R1 trở đi): nói rõ mục tiêu và ràng buộc, **đừng** bắt "nghĩ từng bước"; nó đã tự làm.

::more Hiểu thêm về ví dụ mẫu và vài kỹ thuật nền::

**Ví dụ mẫu dạy model điều gì?** Hai kết quả tưởng như trái nhau:

- [Min 2022](https://arxiv.org/abs/2202.12837): thay nhãn đúng bằng nhãn **ngẫu nhiên** mà điểm gần như không giảm, trên 12 model. Ví dụ chủ yếu cho biết tập nhãn, kiểu văn bản và định dạng.
- [Wei 2023](https://arxiv.org/abs/2303.03846): **đảo** nhãn (khen ghi là chê) thì model nhỏ vẫn trả lời theo điều đã biết, model lớn lại làm theo ví dụ. Vậy model càng lớn thì ví dụ sai càng nguy hiểm.

**Câu thừa làm hại.** Thêm một câu không liên quan vào đề toán là điểm tụt mạnh ([GSM-IC](https://arxiv.org/abs/2302.00093)). Hãy bỏ bớt phần thừa, hoặc dặn model bỏ qua nó.

| Kỹ thuật | Ý chính |
|---|---|
| **Scratchpad** ([2021](https://arxiv.org/abs/2112.00114)) | huấn luyện model viết bước trung gian ra "giấy nháp"; tiền thân của CoT |
| **AutoPrompt** ([2020](https://arxiv.org/abs/2010.15980)) | dùng gradient tìm từ mồi; tổ tiên của tối ưu prompt tự động và của tấn công GCG ([[an-toan]]) |
| **Decomposed prompting** ([2022](https://arxiv.org/abs/2210.02406)) | chia việc cho nhiều prompt con, thay được từng phần bằng công cụ |
| **SatLM** ([2023](https://arxiv.org/abs/2305.09656)) | model chỉ dịch đề sang ràng buộc logic, bộ giải lo phần suy luận |
| **Re-reading** ([2023](https://arxiv.org/abs/2309.06275)) | chép câu hỏi hai lần, lần đọc sau đã biết cả câu |
| **Chain of density** ([2023](https://arxiv.org/abs/2309.04269)) | tóm tắt nhiều vòng, mỗi vòng thêm ý còn thiếu mà không dài hơn |
| **Batch prompting** ([2023](https://arxiv.org/abs/2301.08721)) | gộp nhiều câu hỏi vào một lần gọi để chia tiền phần chỉ dẫn; gộp quá nhiều thì điểm giảm |

::end::

::more Muốn nhiều câu trả lời khác nhau thì hỏi thế nào?::

Hỏi "kể một chuyện cười về cà phê" mười lần, bạn hay nhận gần như cùng một câu. Đó là **mode collapse** sau căn chỉnh: người chấm thích câu quen thuộc, nên model học cách nói điều quen thuộc. Tăng nhiệt độ chỉ giúp một phần, và tăng quá thì chữ thành rác. Cách khác:

- **Verbalized sampling** ([2025](https://arxiv.org/abs/2510.01171)): xin *"5 câu, kèm xác suất của từng câu"* rồi chọn ngẫu nhiên. Tác giả báo cáo độ đa dạng tăng 1,6–2,1 lần khi viết sáng tạo mà không cần huấn luyện. Con số xác suất model nói ra chỉ là gợi ý, đừng coi là đã hiệu chỉnh.
- **Đổi đầu vào**: xáo thứ tự danh sách, đổi vai hoặc góc nhìn, đưa ra các câu đã có và bảo tránh lặp.

Cần nhất khi **sinh dữ liệu tổng hợp** ([[du-lieu]]): mười nghìn mẫu na ná nhau dạy được ít hơn nhiều so với con số đó gợi ra.

::end::

## Bộ khung prompt tốt

```text
Mục tiêu:    một câu, kết quả mong muốn là gì
Bối cảnh:    ai dùng, dữ liệu là gì
Quy tắc:     điều phải làm, kèm LÝ DO
Ví dụ:       2-5 ví dụ, gồm cả trường hợp khó
Dữ liệu:     <tai_lieu> ... </tai_lieu>
Đầu ra:      lược đồ JSON hoặc mẫu; làm gì khi không chắc
```

## Thiên lệch nhãn và hiệu chỉnh

```python
import numpy as np
rng = np.random.default_rng(0)
# A model whose few-shot prompt ends with "positive" leans to positive: add a constant bias to its logits.
y = rng.integers(0, 2, 2000); logit = (2 * y - 1) * 1.0 + rng.normal(0, 1, 2000) + 1.5
print("raw accuracy       ", (y == (logit > 0)).mean().round(3), " predicted positive", (logit > 0).mean().round(2))
null = 1.5                                       # logit measured on a content-free input such as "N/A"
print("contextual calib.  ", (y == (logit > null)).mean().round(3), " predicted positive", (logit > null).mean().round(2))
```

**Contextual calibration** (Zhao 2021): đo thiên lệch bằng đầu vào rỗng rồi trừ đi.

::play fewshot::

## Context engineering

Ngữ cảnh là bộ nhớ làm việc hữu hạn. Nhiều hơn không phải tốt hơn: **context rot**, độ chính xác giảm dần khi ngữ cảnh dài ra. **Lost in the middle** (2023): cùng một thông tin, đặt ở đầu hoặc cuối thì model dùng tốt, đặt ở giữa thì hay bị bỏ sót. Vậy hãy đặt chỉ dẫn và đoạn quan trọng nhất ở hai đầu. Bốn thao tác:

- **Ghi ra ngoài**: ghi chú, file, bộ nhớ.
- **Chọn vào**: tìm đúng thứ cần, đúng lúc.
- **Nén**: tóm tắt lịch sử, xóa kết quả công cụ cũ.
- **Cách ly**: agent con có ngữ cảnh riêng, chỉ trả về kết luận.

**Nói đủ ngay từ đầu.** Khi yêu cầu lộ dần qua nhiều lượt chat, model hay đoán sớm, trả lời vội rồi bám vào bản sai. [Một nghiên cứu](https://arxiv.org/abs/2505.06120) (giải Outstanding ICLR 2026) đo được mức giảm trung bình 39% so với đưa đủ trong một lượt. Nếu cuộc chat đã lạc, hãy nhờ model tóm tắt yêu cầu rồi mở cuộc chat mới.

Giữ phần đầu **ổn định** để trúng prompt cache ([[kv-cache]]).

::more Sửa thẳng vào câu trả lời thay vì nhắn thêm::

Bản nháp sai một chỗ, bạn thường nhắn "chỗ này sai, sửa lại". [In-Place Feedback](https://arxiv.org/abs/2510.00777) (giải Outstanding EMNLP) cho thấy có cách tốt hơn: **sửa ngay trong câu trả lời của model**, cắt phần sau chỗ sửa, rồi để model viết tiếp. Cách này đúng hơn trên năm bộ suy luận và tốn ít token hơn, vì model không phải vừa đọc bản sai vừa đọc lời chê. Trong thử nghiệm với chuyên gia, kết hợp cả hai kiểu là tốt nhất. Lưu ý: cần API cho phép viết tiếp từ câu trả lời có sẵn, mà một số nhà cung cấp đã bỏ tính năng này.

::end::

## Làm việc như kỹ sư

1. Viết 20–50 ca kiểm thử trước. 2. Đổi một thứ mỗi lần. 3. Chạy nhiều lần, so có thống kê ([[llm-judge]]). 4. Lưu phiên bản prompt cùng code.

```python
from math import comb
def sign_test(better, worse): n = better + worse; return min(1., 2 * sum(comb(n, k) for k in range(max(better, worse), n + 1)) / 2 ** n)
for b, w in ((6, 3), (20, 10), (60, 30)): print(f"prompt B fixes {b} cases, breaks {w}: p = {sign_test(b, w):.3f}")
```

Sửa được 6 ca, làm hỏng 3 ca: chưa kết luận được gì.

```quiz
Q: Học trong ngữ cảnh có cập nhật trọng số không?
A: Không. Ví dụ chỉ thay đổi trạng thái ẩn và attention trong lần chạy đó.
Q: Vì sao few-shot có thể thiên về một nhãn?
A: Do phân bố nhãn, thứ tự ví dụ (nhất là ví dụ cuối) và tần suất từ. Có thể đo bằng đầu vào rỗng để hiệu chỉnh.
Q: Nêu bốn thao tác của context engineering.
A: Ghi ra ngoài, chọn vào, nén, cách ly.
Q: DSPy khác viết prompt tay thế nào?
A: Bạn khai báo đầu vào/đầu ra và độ đo; bộ tối ưu tự tìm chỉ dẫn và ví dụ tốt nhất.
```
