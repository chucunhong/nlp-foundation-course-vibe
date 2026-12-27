---
id: agent-chay-dai
title: Agent nhiều công cụ và chạy nhiều giờ: những gì người vận hành học được
part: 9
level: 3
minutes: 45
prereq: harness agent-thuc-te
---
Agent demo có năm công cụ và chạy hai phút. Agent thật có hàng trăm công cụ và chạy qua nhiều phiên. Hai thay đổi đó làm hỏng những thứ khác nhau. Bài này dựa chủ yếu vào các bài kỹ thuật của Anthropic và bài tổng hợp của Lilian Weng; con số là do chính họ đo, nên hãy coi là ví dụ về độ lớn.

## Khi công cụ ăn hết ngữ cảnh

Định nghĩa công cụ cũng là token. Năm máy chủ MCP thông dụng với 58 công cụ tốn khoảng [55.000 token](https://www.anthropic.com/engineering/advanced-tool-use) **trước khi** người dùng nói gì. Hại hơn tiền là chọn nhầm: `notification-send-user` hay `notification-send-channel`?

**Tìm công cụ** (tool search): chỉ để một công cụ "tìm công cụ" và vài cái hay dùng trong ngữ cảnh; phần còn lại đánh dấu nạp sau, tìm bằng regex, BM25 hoặc embedding. Phần đầu prompt không đổi nên **vẫn trúng cache** ([[kv-cache]]). Đây là RAG, chỉ là tài liệu là mô tả công cụ. Không đáng làm khi có dưới khoảng chục công cụ hoặc lần nào cũng dùng hết.

**Gọi công cụ bằng code** (programmatic tool calling; Cloudflare gọi là Code Mode): thay vì gọi từng cái và đọc từng kết quả, model viết một đoạn code gọi 20 công cụ, lọc, cộng, rồi chỉ in ra kết luận. Dữ liệu trung gian ở lại trong hộp cát.

| | Gọi từng cái | Gọi bằng code |
|---|---|---|
| Lượt suy luận | mỗi lời gọi một lượt | một lượt viết code |
| Dữ liệu trung gian | vào ngữ cảnh hết | ở trong hộp cát |
| Phép cộng, so sánh | model "nhẩm" | code tính |
| Cần thêm | không | hộp cát an toàn |
| Hợp với | một, hai lời gọi; cần phán đoán sau mỗi bước | lặp, lọc, gộp nhiều nguồn |

```python
import json, random
random.seed(0); tok = lambda x: len(json.dumps(x)) // 4                                    # rough: 4 characters per token
team = [{"id": i, "name": f"staff{i}", "level": random.choice(["junior", "senior"])} for i in range(20)]
expenses = {m["id"]: [{"item": random.choice(["flight", "hotel", "meal"]), "usd": random.randint(20, 400), "receipt": f"R{random.randint(10**6, 9 * 10**6)}"} for _ in range(60)] for m in team}
budget = {"junior": 11000, "senior": 13500}
history = 500; paid = history; history += tok(team)                                        # one call at a time: every result stays, and is read again on every turn
for m in team: paid += history; history += tok(expenses[m["id"]]) + 40
paid += history; print(f"one by one : {len(team) + 2} model turns, final context {history:,} tokens, {paid:,} input tokens read in total (no cache)")
over = [m["name"] for m in team if sum(e["usd"] for e in expenses[m["id"]]) > budget[m["level"]]]   # what the generated script does inside the sandbox
code_tokens = 250; print(f"with code  : 2 model turns, final context {500 + code_tokens + tok(over):,} tokens, {500 + 500 + code_tokens + tok(over):,} read in total;  over budget: {over}")
```

::play toolctx::

**Ví dụ dùng công cụ**: lược đồ JSON nói cái gì *hợp lệ*, không nói cái gì *đúng thói quen* (khi nào điền trường tùy chọn, mã viết thế nào). Kèm vài lời gọi mẫu cho công cụ có tham số rắc rối.

## Khi việc dài hơn một ngữ cảnh

Hãy hình dung một nhóm kỹ sư làm theo ca, mỗi người đến mà **không nhớ gì** về ca trước. [Hai lỗi](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) lặp lại:

- **Ôm hết một lần**: hết ngữ cảnh giữa chừng, để lại đống dở dang không ghi chú.
- **Tuyên bố xong sớm**: phiên sau thấy đã có nhiều thứ chạy được, kết luận là hoàn thành.

Cách chữa là đưa trạng thái **ra file**:

1. **Phiên mở đầu** dựng khung: kịch bản khởi động, nhật ký tiến độ, commit đầu, và **danh sách tính năng** (hơn 200 mục trong ví dụ của họ), mục nào cũng đánh dấu *chưa đạt*. Dùng JSON vì model ít tự ý sửa JSON hơn Markdown.
2. **Mỗi phiên sau**: đọc nhật ký và git, chạy thử xem còn sống không, chọn **một** mục, làm, thử **từ đầu đến cuối như người dùng**, đánh dấu đạt, commit, ghi nhật ký.
3. Không được xóa hay sửa bài kiểm tra; chỉ được đổi trạng thái đạt.

**Nén hay làm lại từ đầu?** *Nén* giữ cùng một agent với lịch sử tóm tắt. *Đặt lại* xóa sạch và giao cho agent mới một bản bàn giao. Một số model có **"lo hết ngữ cảnh"**: thấy sắp đầy là vội kết thúc. Nén không chữa được điều đó, đặt lại thì được, với điều kiện bản bàn giao đủ thông tin.

## Đừng để người làm tự chấm

Hỏi agent "làm tốt chưa?", nó thường khen, kể cả khi người ngoài thấy tầm thường. [Mẫu ba vai](https://www.anthropic.com/engineering/harness-design-long-running-apps): **lập kế hoạch → làm → chấm**, trong đó người chấm có ngữ cảnh riêng và **dùng thử sản phẩm thật** (mở trình duyệt, bấm nút) thay vì đọc code. Người chấm vẫn là LLM nên vẫn dễ dãi, nhưng chỉnh một người chấm cho khó tính dễ hơn nhiều so với bắt người làm tự nghiêm khắc.

Bao nhiêu hàng hỏng lọt ra, theo Bayes, phụ thuộc hai con số của người chấm:

```python
def shipped(good, catch, false_alarm, rounds):
    """Each round builds until the grader accepts; a rejected attempt is rebuilt. Returns (bad share among accepted, accepted share)."""
    waiting, ok, bad = 1., 0., 0.
    for _ in range(rounds): ok += waiting * good * (1 - false_alarm); bad += waiting * (1 - good) * (1 - catch); waiting *= good * false_alarm + (1 - good) * catch
    return bad / (ok + bad), ok + bad
for name, catch, fa in (("grades its own work", .15, .01), ("separate grader", .55, .05), ("separate, uses the product", .85, .08)):
    b, a = shipped(.6, catch, fa, 4); print(f"{name:28s} bad among accepted {b:4.0%}   accepted within 4 rounds {a:4.0%}")
```

Các tỉ lệ bắt lỗi trên là giả định để thấy hình dạng, không phải số đo.

## Chạy song song: khi nào đáng?

Agent con hữu ích khi việc **tách được** (đọc nhiều nguồn, thử nhiều giả thuyết) và kết quả gọn. Chúng hại khi các phần phải khớp nhau từng chi tiết. Lời khuyên của [Lilian Weng](https://lilianweng.github.io/posts/2026-07-04-harness/): làm cho song song **thấy được**. Kết quả của agent con phải nằm trong file, nhật ký, trạng thái; nếu chỉ nằm trong đoạn chat thoáng qua thì nó sớm thất lạc và không phục hồi được sau sự cố.

**ACE** (2025) áp dụng ý này cho ngữ cảnh: sổ tay gồm các **mục có mã số**, thêm và sửa từng mục bằng luật cố định, thay vì để LLM viết lại cả khối. Viết lại nhiều lần làm mất dần chi tiết (**sụp ngữ cảnh**).

## Chất lượng tụt mà model không đổi

[Bản mổ xẻ sự cố](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues) tháng 9/2025 của Anthropic kể ba lỗi chồng nhau: yêu cầu bị chuyển nhầm sang cụm máy dành cho ngữ cảnh dài, lúc cao điểm chạm 16% số yêu cầu của một model; cấu hình sai làm xuất hiện chữ Thái, chữ Trung trong câu trả lời tiếng Anh; và lỗi trình biên dịch khi tính top-k gần đúng làm **rơi mất token có xác suất cao nhất**. Điều đáng học:

- Định tuyến "dính" khiến một số người bị nặng còn đa số không thấy gì, nên số trung bình trông vẫn ổn. Theo dõi theo **từng nhóm người dùng**, không chỉ trung bình.
- Cùng một model trên phần cứng khác nhau là **các hệ thống khác nhau**. Kiểm tra lại sau mỗi thay đổi hạ tầng, chạy bộ đánh giá **ngay trên hệ thống thật** ([[van-hanh]]).
- Kiểm tra rẻ vẫn bắt được lỗi nặng: đếm ký tự lạ trong đầu ra.

```quiz
Q: Vì sao tìm công cụ không phá prompt cache?
A: Công cụ nạp sau không nằm trong phần đầu prompt; chúng chỉ được thêm vào sau khi tìm, nên phần đầu giữ nguyên.
Q: Khi nào gọi công cụ bằng code đáng hơn gọi từng cái?
A: Khi cần lặp, lọc hoặc gộp nhiều kết quả lớn mà model chỉ cần kết luận.
Q: Hai lỗi thường gặp của agent chạy nhiều phiên là gì?
A: Cố làm hết một lần rồi bỏ dở, và tuyên bố xong quá sớm.
Q: Nén khác đặt lại ngữ cảnh thế nào?
A: Nén tóm tắt lịch sử cho cùng một agent; đặt lại xóa sạch và bắt đầu agent mới từ bản bàn giao.
Q: Vì sao tách người chấm khỏi người làm?
A: Agent có xu hướng khen việc của chính nó. Người chấm riêng dễ chỉnh cho khó tính hơn, nhất là khi được dùng thử sản phẩm.
Q: Sụp ngữ cảnh là gì, tránh thế nào?
A: Viết lại cả khối ghi chú nhiều lần làm mất dần chi tiết. Tránh bằng cách thêm, sửa từng mục có mã số.
```
