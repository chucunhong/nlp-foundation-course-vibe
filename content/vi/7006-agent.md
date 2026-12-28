---
id: agent
title: Agent: công cụ, vòng lặp, bộ nhớ, nhiều agent
part: 7
level: 2
minutes: 45
prereq: prompt rag
---
**Agent = LLM + công cụ + vòng lặp.** Model quyết định bước kế tiếp dựa trên kết quả bước trước, đến khi xong.

## Vòng lặp cơ bản (ReAct)

```text
lặp:
    model đọc lịch sử ► hoặc trả lời, hoặc gọi công cụ (tên + tham số JSON)
    chương trình CHẠY công cụ ► gắn kết quả vào lịch sử
```

Model không tự chạy gì; nó chỉ **viết ra yêu cầu**. Chương trình của bạn kiểm tra và thực thi, nên mọi quyền hạn nằm ở chương trình.

```python
import ast, json, operator as op
OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv}
def calc(expression):                                                   # never eval() text written by a model
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS: return OPS[type(n.op)](ev(n.left), ev(n.right))
        raise ValueError("only + - * / on numbers")
    return ev(ast.parse(expression, mode="eval").body)
PRICES = {"cà phê": 25000, "bánh mì": 20000}
def price(item):
    if item not in PRICES: raise KeyError(f"unknown item; available: {list(PRICES)}")
    return PRICES[item]
TOOLS = {"calc": calc, "price": price}

def scripted_model(history):                                            # stands in for an LLM so the loop is visible
    last = history[-1]
    script = [{"tool": "price", "args": {"item": "cafe"}}, {"tool": "price", "args": {"item": "cà phê"}},
              {"tool": "price", "args": {"item": "bánh mì"}}, {"tool": "calc", "args": {"expression": "25000*2+20000"}}]
    n = sum(h["role"] == "tool" for h in history)
    return script[n] if n < len(script) else {"answer": f"Tổng cộng {last['content']:,} đồng."}

def run(model, question, max_steps=8):
    h = [{"role": "user", "content": question}]
    for _ in range(max_steps):                                          # always bound the loop
        m = model(h)
        if "answer" in m: return m["answer"], h
        h.append({"role": "assistant", "content": json.dumps(m, ensure_ascii=False)})
        try: r = TOOLS[m["tool"]](**m["args"])
        except Exception as e: r = f"ERROR {type(e).__name__}: {e}"     # errors are information: feed them back
        h.append({"role": "tool", "content": r})
    return "Dừng: quá số bước.", h
ans, h = run(scripted_model, "2 cà phê và 1 bánh mì hết bao nhiêu?")
for m in h: print(f"{m['role']:9s} {m['content']}")
print("=>", ans); assert "70,000" in ans
```

Lần gọi đầu sai tên món; thông báo lỗi **nêu các giá trị hợp lệ** nên bước sau tự sửa được.

::play agentic::

## Function calling bên trong

Không có cơ chế thần bí: danh sách công cụ (JSON Schema) được **chat template** dán vào prompt dưới dạng chữ, model được huấn luyện để viết ra lời gọi giữa hai token đặc biệt, máy chủ cắt đoạn đó ra và phân tích thành JSON.

```text
<tools>[{"name": "price", "parameters": {"item": {"type": "string"}}}]</tools>
người dùng: cà phê giá bao nhiêu?
model:      <tool_call>{"name": "price", "arguments": {"item": "cà phê"}}</tool_call>   ► dừng sinh, trả quyền cho chương trình
công cụ:    25000
model:      Cà phê giá 25.000 đồng.
```

- **Đúng dạng** nhờ giải mã có ràng buộc ([[giai-ma]]); **đúng nghĩa** (chọn đúng công cụ, đúng tham số) thì phải học và phải đo (BFCL).
- **Gọi song song**: nhiều lời gọi độc lập trong một lượt, giảm độ trễ.
- Hàng trăm công cụ làm đầy ngữ cảnh: cho model **tìm công cụ** rồi mới nạp mô tả.
- **Toolformer** (2023) là gốc: model tự chèn thử lời gọi API vào văn bản, chỉ giữ chỗ nào **làm loss của phần chữ sau giảm**, rồi học lại trên dữ liệu đó. Nay chủ yếu dùng SFT trên lượt gọi mẫu và RL với phần thưởng là hoàn thành việc.
- **Computer use**: công cụ là chuột, bàn phím, ảnh chụp màn hình. Mỗi lượt model nhìn ảnh, trả về hành động như `click(x, y)`. Chạy được với phần mềm không có API, nhưng chậm, dễ sai tọa độ, và mọi chữ trên màn hình đều là nội dung không tin cậy.

## Thiết kế công cụ tốt

- Ít công cụ, mỗi cái một việc rõ ràng; tên và mô tả viết cho người mới vào nghề.
- Tham số khó dùng sai; lỗi nói cách sửa.
- Kết quả gọn, có phân trang; đừng đổ 50.000 token.
- Việc không hoàn tác được (gửi, xóa, trả tiền) phải có người duyệt.

**MCP** (Model Context Protocol, 2024) chuẩn hóa cách nối công cụ và dữ liệu. **A2A** chuẩn hóa giao tiếp agent với agent. **Skill**: gói hướng dẫn + mã nạp khi cần. **Code-as-action** (CodeAct): viết code gọi nhiều công cụ một lần, bớt vòng lặp.

## Mẫu thiết kế

| Mẫu | Ý |
|---|---|
| Chuỗi, định tuyến, song song | quy trình cố định; dùng trước khi nghĩ tới agent |
| Orchestrator–worker | một agent chia việc |
| Evaluator–optimizer | một làm, một chấm |
| Plan-and-execute, ReWOO | lập kế hoạch trước |
| Reflexion | rút kinh nghiệm bằng chữ giữa các lần thử |
| LATS | tìm kiếm cây |

**Nhiều agent** giúp khi việc **tách độc lập** được (đọc 20 nguồn) và hại khi các phần phụ thuộc chặt (viết chung một file). Token tốn gấp nhiều lần. Cách tổ chức và cách đo: [[nhieu-agent]].

## Bộ nhớ

- **Làm việc**: ngữ cảnh hiện tại. **Tình tiết**: chuyện đã xảy ra. **Ngữ nghĩa**: sự thật. **Quy trình**: cách làm.
- Hệ: MemGPT/Letta, Generative Agents (điểm = mới + quan trọng + liên quan), Mem0, Zep, A-MEM.
- Khó nhất là **quên và cập nhật**: sự thật cũ mâu thuẫn sự thật mới.

```python
from math import exp
memories = [("thích cà phê đen", 30, .4, .9), ("dị ứng đậu phộng", 200, 1., .5), ("hỏi giờ hôm qua", 1, .1, .1)]   # text, days old, importance, relevance
score = lambda m: round(exp(-m[1] / 60) + m[2] + m[3], 2)
print(sorted(((score(m), m[0]) for m in memories), reverse=True))
```

::more Ghi gì, bỏ gì?::

**Ghi gì, bỏ gì?** Một ghi chép là một **dự đoán** rằng sau này sẽ cần nó. Anthropic [so hai đời model](https://www.anthropic.com/engineering/components-of-agent-memory) chơi Pokémon qua khoảng 10.000 bước: model cũ ghi 413 file trong 225 thư mục và được một huy hiệu; model mới ghi mười file và được bốn. Bài học dùng được ở mọi hệ:

- **Đừng ghi thứ nhìn lại là thấy** (số tiền, vị trí hiện tại): nó cũ đi ngay. Ghi thứ phải **suy ra mới có**: quy luật đã thử, kế hoạch, cái bẫy.
- Ghi kèm **đã kiểm chứng hay mới đoán**, và biết từ đâu.
- **"Mơ"** (dreaming): lúc rảnh, một lượt riêng đọc lại nhật ký gốc, sửa ghi chép sai, gộp trùng, tìm điểm chung giữa nhiều phiên. Cần vì một ghi chép sai được tin ở mọi phiên sau.
- Nhiều agent cùng sửa một trang thì ghi đè lên nhau: trong một thử nghiệm của họ, chỉ 41 trên 57 dữ kiện còn lại. Mỗi trang một người viết và trích nguyên văn thì còn đủ 57.

::end::

::more Trí nhớ có tìm ra câu trả lời không?::

[recall-eval](https://huggingface.co/blog/recall-eval) (Hugging Face, 12/2026) đo trên nhật ký thật của agent viết code. Ba quy tắc hay khi tự làm bộ đo: câu hỏi **không trùng 4 chữ liên tiếp** với đoạn chứa đáp án; tính cả những chỗ nhắc lại đáp án về sau; và luôn báo **độ dài phần trả về** cạnh recall, vì công cụ nào đổ cả nhật ký vào ngữ cảnh cũng có recall cao. Ở đó BM25 lấy 30 đoạn vẫn bỏ sót 19–33% câu, nên reranker không cứu được: phải sửa bước tìm đầu tiên.

::end::

## Đánh giá

Chấm **trạng thái cuối** (test có qua không, đơn đã đặt chưa), không chỉ câu trả lời. **SWE-bench**, Terminal-Bench, **τ-bench** (kèm quy định; $\text{pass}^k$: đúng cả $k$ lần), WebArena, OSWorld, GAIA, BrowseComp.

```python
for p in (.9, .95, .99): print(f"per-step {p}: 10 steps {p**10:.2f}, 50 steps {p**50:.2f};  task success {p}: right 5 times in a row {p**5:.2f}")
```

## An toàn

Bộ ba nguy hiểm: **dữ liệu riêng + nội dung không tin cậy + đường gửi ra ngoài**. Có đủ ba thì prompt injection thành rò rỉ dữ liệu. Bỏ ít nhất một. Xem [[an-toan]].

```quiz
Q: Trong tool calling, ai thực thi công cụ?
A: Chương trình của bạn. Model chỉ sinh ra tên công cụ và tham số.
Q: Vì sao nên trả lỗi công cụ về cho model thay vì dừng?
A: Lỗi là thông tin; model thường tự sửa được, nhất là khi thông báo nêu giá trị hợp lệ.
Q: $\text{pass}^k$ đo gì?
A: Xác suất thành công ở cả $k$ lần chạy độc lập, tức độ tin cậy chứ không phải may mắn.
Q: Khi nào không nên dùng nhiều agent?
A: Khi các phần việc phụ thuộc chặt vào nhau và cần chung ngữ cảnh.
```
