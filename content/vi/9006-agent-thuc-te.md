---
id: agent-thuc-te
title: Agent thực tế: công cụ, quyền, phục hồi, đánh giá
part: 9
level: 2
minutes: 40
prereq: agent
---
Agent trong demo chạy một lần, may thì đẹp. Agent thật chạy hàng nghìn lần, trên dữ liệu lạ, với công cụ **có hậu quả**. Bài này nói về phần code quanh model để điều đó an toàn.

## Có cần agent không?

Bốn câu hỏi, sai một câu thì dùng quy trình cố định: việc có **nhiều bước khó định trước** không? giá trị có đáng chi phí? model **làm nổi** loại việc này? lỗi có **phát hiện và sửa lại** được không?

## Sai số cộng dồn, và thuốc của nó

Mỗi bước đúng 95% thì 20 bước chỉ đúng $0{,}95^{20}\approx36\%$. Thuốc không phải là "model giỏi hơn một chút" mà là **kiểm tra rồi làm lại**:

```python
import random
r = random.Random(0)
def run(steps, p, catch=0., tries=3):
    for _ in range(steps):
        for t in range(tries):
            if r.random() < p: break
            if r.random() >= catch: return False                                  # wrong and nobody noticed: the whole task is lost
        else: return False                                                        # noticed, but out of retries
    return True
rate = lambda *a, **k: sum(run(*a, **k) for _ in range(20000)) / 20000
print("steps   95% per step   99% per step   95% + a check that catches 90% of errors")
for n in (5, 20, 50): print(f"{n:5d}   {rate(n, .95):12.0%}   {rate(n, .99):12.0%}   {rate(n, .95, catch=.9):12.0%}")
```

Vì vậy hãy đầu tư vào thứ **kiểm được**: test, kiểu dữ liệu, truy vấn đọc lại sau khi ghi.

::play retry::

## Thiết kế công cụ

- **Ít và rõ**: tên động từ, mô tả nói *khi nào dùng, khi nào không*. Hai công cụ na ná là nguồn chọn nhầm.
- **Lỗi có hướng dẫn**: "Không có khách mã 17. Dùng `search_customer` để tìm mã", đừng chỉ "404".
- **Kết quả gọn**: phân trang, cho chọn trường; đừng trả 50.000 token JSON.
- **Khó dùng sai**: đường dẫn tuyệt đối, kiểu liệt kê, ngày ISO.
- **Đọc** và **ghi** tách riêng; thao tác ghi có **khóa chống lặp**.

## Lớp thực thi: nơi đặt luật

Model *đề nghị*; code của bạn *quyết định*. Bốn luật tối thiểu: kiểm tham số, chống lặp, phê duyệt, ngân sách.

```python
class Executor:
    def __init__(self, tools, approve, max_calls=8): self.tools, self.approve, self.left, self.done, self.log = tools, approve, max_calls, {}, []
    def call(self, name, key=None, **args):
        res = self._call(name, key, args); self.log.append((name, args, res)); return res
    def _call(self, name, key, args):
        if self.left <= 0: return "ERROR budget exhausted: stop and summarize progress for the user"
        self.left -= 1
        if name not in self.tools: return f"ERROR unknown tool; available: {sorted(self.tools)}"
        fn, schema, risky = self.tools[name]
        bad = [k for k, t in schema.items() if not isinstance(args.get(k), t)] + [k for k in args if k not in schema]
        if bad: return f"ERROR bad arguments {bad}; expected { {k: t.__name__ for k, t in schema.items()} }"
        if key in self.done: return self.done[key]                                 # same key twice: return the first result, do not act again
        if risky and not self.approve(name, args): return "DENIED by the user: do not retry, propose an alternative"
        for attempt in range(3):
            try: out = fn(**args); break
            except TimeoutError: out = "ERROR timeout after 3 attempts"
        if key and not str(out).startswith("ERROR"): self.done[key] = out
        return out
balance, flaky = {"an": 100}, iter([True, False, False, False])
def refund(user, amount): balance[user] += amount; return f"refunded {amount}, balance {balance[user]}"
def lookup(user):
    if next(flaky): raise TimeoutError
    return f"{user}: balance {balance.get(user)}"
ex = Executor({"lookup": (lookup, dict(user=str), False), "refund": (refund, dict(user=str, amount=int), True)}, approve=lambda n, a: a["amount"] <= 50)
for args in (("lookup", None, dict(user="an")), ("refund", "order-7", dict(user="an", amount="20")), ("refund", "order-7", dict(user="an", amount=20)), ("refund", "order-7", dict(user="an", amount=20)), ("refund", "order-8", dict(user="an", amount=900)), ("delete_db", None, {})):
    print(f"{args[0]:9s} {str(args[2]):32s} -> {ex.call(args[0], args[1], **args[2])}")
print("final balance", balance, "(refunded once although the call was repeated)")
```

Chỉ công cụ **đọc** hoặc có khóa chống lặp mới được tự thử lại khi hết giờ: có thể lần đầu đã thành công mà ta không biết.

## Trạng thái và phục hồi

Agent chạy 2 giờ thì chắc chắn có lúc bị ngắt. Lưu sau **mỗi bước**: lịch sử, kế hoạch, khóa đã dùng. Khởi động lại thì đọc nhật ký rồi đi tiếp, không làm lại từ đầu. Đặt giới hạn cứng: số bước, tiền, thời gian. Phát hiện **kẹt vòng**: cùng lệnh, cùng tham số ba lần.

## Quyền

1. Hộp cát cho code, danh sách trắng cho mạng. 2. Khóa bí mật không vào ngữ cảnh; tầng thực thi tự gắn. 3. Quyền **bằng người dùng đang gọi**, không phải quyền quản trị chung. 4. Nội dung từ web, email là **dữ liệu**, không phải lệnh ([[an-toan]]). 5. Tránh đủ bộ ba nguy hiểm trong một agent: **dữ liệu riêng + nội dung lạ + đường gửi ra ngoài**.

## Đánh giá agent

- **Kết cục**: kiểm trạng thái cuối (cơ sở dữ liệu đúng chưa, test qua chưa), không so từng bước với một đường mẫu.
- **Nhiều lần chạy** mỗi việc: báo cáo cả "đúng ít nhất 1 lần" và "đúng **mọi** lần" ($p^k$). Khách hàng cảm nhận con số sau.
- Chi phí, số bước, tỉ lệ phải hỏi người, và **hành động cấm** (phải bằng 0).
- Đọc nhật ký 20 lần thất bại trước khi sửa prompt. Mỗi lỗi thật thành một bài kiểm tra.

::more Độ đo theo thành phần: hỏng ở đâu?::

**Khi kết cục sai, hỏng ở đâu?** Kết cục cho biết *có* hỏng; các độ đo theo thành phần cho biết *chỗ nào*. Bảng này theo cách đặt tên của [DeepEval](https://deepeval.com/docs/metrics-introduction):

| Độ đo | Câu hỏi | Cách tính |
|---|---|---|
| Tool correctness | gọi đúng công cụ không? | lời gọi đúng / tổng lời gọi |
| Argument correctness | tham số đúng không? | lời gọi có tham số đúng / tổng lời gọi |
| Plan quality, plan adherence | kế hoạch tốt không, có làm theo không? | LLM so việc–kế hoạch, kế hoạch–các bước |
| Step efficiency | có bước thừa không? | LLM so việc với các bước đã chạy |
| Knowledge retention | có quên điều khách đã nói không? | lượt không quên / tổng lượt của trợ lý |
| Role adherence | có giữ vai không? | lượt đúng vai / tổng lượt của trợ lý |
| Conversation completeness | các ý định của khách xong chưa? | ý định được đáp ứng / tổng ý định |

Dùng chúng để **chẩn đoán**, đừng tối ưu thay cho kết cục: một agent có thể theo đúng kế hoạch, gọi đúng công cụ, mà vẫn hoàn tiền nhầm người.

::end::

**Mô phỏng người dùng.** Agent trò chuyện không chấm được bằng một câu hỏi cố định, vì câu sau của khách phụ thuộc câu trước của agent. τ-bench cho một LLM **đóng vai khách** với mục tiêu riêng (đổi vé, trả hàng), rồi so **trạng thái cơ sở dữ liệu** cuối cuộc với trạng thái đúng. Bẫy: khách giả quá hợp tác, quá rành mạch, hoặc lộ hết yêu cầu ngay câu đầu. Cách chữa: cho khách biết từng phần, thêm hồ sơ nóng vội hoặc mơ hồ, và đọc một mẫu hội thoại để tách **lỗi của khách giả** khỏi lỗi của agent.

## Khởi đầu nhanh với một SDK

Vòng lặp tự viết giúp hiểu ([[agent]]); sản phẩm nên dùng SDK có sẵn. Ví dụ với tool runner (beta) của Anthropic:

```py
import anthropic
from anthropic import beta_tool

client = anthropic.Anthropic()

@beta_tool
def search_orders(customer_id: str) -> str:
    """List a customer's recent orders. Use it before answering any question about an order.

    Args:
        customer_id: The id returned by the login service, for example "c_123".
    """
    return "order 7: 2 books, shipped 2026-12-20"          # your permission check goes inside the tool

runner = client.beta.messages.tool_runner(
    model="claude-opus-5-6", max_tokens=16000, tools=[search_orders],
    messages=[{"role": "user", "content": "Where is my last order? My id is c_123."}],
)
final = runner.until_done()
print(final.stop_reason, [b.text for b in final.content if b.type == "text"])
```

Luôn xem `stop_reason` trước khi dùng kết quả: hết token, từ chối và xong việc là ba chuyện khác nhau. Các hãng khác có SDK tương tự; công cụ dùng chung nhiều nơi thì viết thành máy chủ **MCP**. Nhiều hãng cũng có dịch vụ chạy hộ vòng lặp và hộp cát, đổi lại bạn phụ thuộc vào họ và dữ liệu phiên nằm ở đó.

```quiz
Q: 20 bước, mỗi bước đúng 95%: tỉ lệ xong việc? Sửa thế nào?
A: Khoảng 36%. Thêm bước kiểm tra để phát hiện lỗi và làm lại, thay vì chỉ mong model giỏi hơn.
Q: Khóa chống lặp dùng để làm gì?
A: Gọi lại cùng một thao tác ghi thì trả kết quả cũ, không thực hiện lần hai.
Q: Bộ ba nguy hiểm là gì?
A: Dữ liệu riêng, nội dung không tin cậy, và đường gửi ra ngoài trong cùng một agent.
Q: Vì sao chấm agent bằng trạng thái cuối?
A: Có nhiều đường đúng; điều quan trọng là kết quả thật đúng và không có hành động cấm.
```
