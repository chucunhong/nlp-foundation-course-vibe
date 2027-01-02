---
id: nhieu-agent
title: Nhiều agent, bầy agent và model tự gọi mình
part: 7
level: 3
minutes: 50
prereq: agent harness
---
Một agent là một ngữ cảnh. Nhiều agent là nhiều ngữ cảnh chạy song song. Lợi ích là **thời gian**, **ngữ cảnh sạch** và **kiểm tra độc lập**; giá phải trả là token và phối hợp. Bài này trả lời ba câu: tổ chức thế nào, đo ra sao để biết hợp tác có thật sự giúp, và dạy model hợp tác bằng cách nào.

## Bốn mức kiểm soát

Theo [Philipp Schmid](https://www.philschmid.de/subagent-patterns-2026), xếp theo agent chính quản agent con chặt đến đâu:

| Mẫu | Công cụ của agent chính | Hợp với | Hỏng khi |
|---|---|---|---|
| **1. Như một hàm** | `call_agent` (chờ, hoặc chạy nền) | việc gói gọn: tra cứu, review | hiểu sai đề thì đến cuối mới biết |
| **2. Tỏa ra rồi chờ** | `spawn_agent`, `wait_agent` | nhiều việc độc lập | gọi xong chờ ngay thì không lợi gì |
| **3. Nhóm thường trực** | thêm `send_message`, `list_agents`, `kill_agent` | quy trình nhiều bước, agent giữ trí nhớ | agent chính lẫn ai biết gì |
| **4. Đội** | các agent nhắn thẳng cho nhau | việc thay đổi theo điều vừa học được | khó theo dõi, khó dừng |

Mức 4 thường gọi là **bầy** (swarm). Bốn bộ phận hay gặp: người chia việc, thợ có hộp cát riêng, **bảng tin chung** chỉ ghi thêm, và người kiểm tra độc lập. Có bầy bỏ cả người chia việc lẫn người kiểm tra. Agent rảnh "ngủ", chỉ thức khi được nhắc tên, nên không tốn token.

## Hợp tác giúp, hay chỉ vì tiêu nhiều hơn?

Bốn agent làm riêng, không nói với nhau, vẫn dễ có một người đúng hơn một agent, đơn giản vì được **thử bốn lần**. Nếu mỗi lần đúng với xác suất $p$ và có cách nhận ra đáp án đúng:

$$P(\text{ít nhất một đúng})=1-(1-p)^n$$

::math::
**Nghĩa.** $1-p$ là xác suất một lần thử bị sai, $(1-p)^n$ là xác suất **cả $n$ lần đều sai**. Lấy 1 trừ đi là có ít nhất một lần đúng.

**Vì sao.** Tính "không ai đúng" chỉ cần một phép nhân; tính thẳng "một, hai, ba… người đúng" thì phải cộng rất nhiều trường hợp. Phép nhân này đòi hỏi các lần thử **độc lập**.

**Ví dụ.** $p=0{,}1$, thử 10 lần: $1-0{,}9^{10}=65\%$. Từ gần như vô vọng thành khá có cơ hội, chỉ nhờ thử nhiều. Nếu 10 agent mắc cùng một lỗi thì con số vẫn là 10%.
::endmath::

Với $p=0{,}4$, $n=4$: $1-0{,}6^4=0{,}87$. Không có chút hợp tác nào ở đây. Vì vậy phải so **cùng ngân sách token** với ba đối thủ:

| Cách tiêu cùng số token | Đo |
|---|---|
| Một agent nghĩ dài gấp $k$ | độ đúng của nó |
| $k$ agent độc lập | bỏ phiếu đa số, hoặc chọn tốt nhất nếu chấm được |
| $k$ agent trao đổi | **Team@k**: độ đúng trung bình của từng thành viên |

Và đo **hai** loại giá: tổng token, và **độ trễ suy ra** (derived latency): chuỗi việc phụ thuộc nhau dài nhất, tính ở tốc độ sinh cố định. Agent phải đợi tin của bạn thì đồng hồ của nó nhảy theo bạn.

```python
import numpy as np
rng = np.random.default_rng(0); N = 40000
def vote(p, k, rho, options=5):
    """k agents; with probability rho they all copy one shared line of thought (correlated errors)."""
    ans = np.where(rng.random((N, k)) < p, 0, rng.integers(1, options, (N, k)))      # answer 0 is right
    shared = rng.random(N) < rho; ans[shared] = ans[shared, :1]
    counts = np.stack([(ans == o).sum(1) for o in range(options)], 1) + rng.random((N, options)) * .1   # ties broken at random
    return (counts.argmax(1) == 0).mean(), (ans == 0).any(1).mean()
print("  p   k  errors shared | majority vote | at least one right (needs a checker)")
for p in (.3, .4, .6):
    for k in (4, 16):
        for rho in (0., .6): v, b = vote(p, k, rho); print(f"{p:.1f} {k:3d}       {rho:.1f}      |     {v:.2f}      |   {b:.2f}")
```

Bài học: **lỗi giống nhau** thì thêm agent gần như vô ích. Cùng một model, cùng một prompt, thì lỗi rất hay giống nhau. Vai trò, dữ liệu hoặc model khác nhau mới tạo ra khác biệt.

::play swarm::

**Con số để định cỡ** (do chính nhóm đo): trong SmolSwarm (Hugging Face, 12/2026), bốn agent đã huấn luyện đạt 76,0% bằng khoảng 75.600 token đầu ra mỗi bài; 16 agent của model gốc đạt 74,6% bằng khoảng 360.000. Google ước lượng bốn agent xong nhanh khoảng gấp đôi nhưng tốn khoảng gấp đôi token. Việc nằm gọn trong một file và mất hai phút: dùng một agent.

::more Lý do sâu hơn tốc độ: mỗi agent là một ngữ cảnh::

[Prime Intellect](https://www.primeintellect.ai/blog/on-the-nature-of-the-swarm) (10/2026) so ba cách vượt giới hạn cửa sổ:

| Cách | Khi nào phải quyết định giữ gì? | Mất gì |
|---|---|---|
| **Nén** (tóm tắt rồi làm tiếp) | **trước** khi biết sẽ cần gì: một canh bạc | chi tiết không được chọn |
| **Ghi ra file** | chỉ cần nhớ *có file đó* | phải nhận ra, tìm, và đọc lại từ đầu |
| **Agent con** | **sau** khi có câu hỏi | câu hỏi thứ hai phải đọc lại |
| **Agent sống lâu** | hỏi lại lúc nào cũng được | tiền giữ và phối hợp nhiều ngữ cảnh |

Vì vậy agent con vẫn có lợi dù chạy lần lượt, không song song: bản tóm tắt được viết khi đã biết câu hỏi.

::end::

::more "Giảm nửa chi phí mà không mất điểm" cũng cần đối chứng::

Nhiều cách cắt tỉa agent hoặc bỏ bớt đường nhắn tin khoe tiết kiệm lớn. [Zhang 2026](https://arxiv.org/abs/2609.05933) (giải Outstanding EMNLP) chạy lại trong cùng điều kiện và thấy nhiều kết quả đến từ chỗ bài vốn **không cần nhiều agent**. Hai đối chứng phải có: một agent làm một mình, và **bỏ ngẫu nhiên** cùng số agent. Nếu bỏ ngẫu nhiên cũng giữ được điểm thì thuật toán cắt tỉa chưa chứng minh được gì.

::end::

::more Nhắn bằng chữ hay bằng vector?::

Chữ thì đọc được nhưng dài; vector ẩn thì gọn nhưng không ai kiểm tra được. **HyLaT** ([Mou 2026](https://arxiv.org/abs/2605.25421)) gửi cả hai: phần nghĩ dài đi bằng vector, kết luận quan trọng đi bằng chữ. Đổi lại, phần vector vẫn là vùng tối khi cần giám sát.

::end::

## Dạy model hợp tác

Lấy bốn bản sao của một model, cho bảng tin chung, bảo "cùng giải". Trong hơn nửa số lần **không ai nhắn gì**. Chỉ sửa prompt (chia sẻ sớm; kiểm lại bằng cách khác trước khi đồng ý; giữ ý kiến nếu chưa ai chỉ ra lỗi cụ thể) đã giảm tỉ lệ agent im lặng từ 84% xuống 37%.

Huấn luyện thì có hai đường:

1. **Tự chưng cất** ([SmolSwarm](https://huggingface.co/blog/smolswarm)): chạy đội, **lọc** lượt vừa đúng vừa có tương tác thật, rồi SFT. Loss chỉ tính trên chữ của chính agent đó, che tin nhắn của bạn và kết quả công cụ. Kết quả đáng nhớ: SFT trên lời giải **cá nhân** làm agent giỏi hơn khi đứng một mình (50,5% → 54,2%) nhưng **đội kém đi** (69,8% → 60,6%), vì chúng thôi nói chuyện.
2. **RL với thưởng chung**: cả đội nhận một điểm. Tên lý thuyết của bài toán là **Dec-POMDP** (mỗi người chỉ thấy một phần, thưởng chung). Cách phổ biến là **huấn luyện tập trung, thi hành phân tán**: lúc học dùng thông tin cả đội, lúc chạy mỗi agent chỉ dùng cái nó thấy.

Ví dụ của [loạt bài HF](https://huggingface.co/blog/training-swarms): bốn agent, mỗi agent giữ một số bí mật, phải nộp danh sách đã sắp xếp. Thưởng $=\text{đúng}\times(1-0{,}25\cdot\text{phần ngân sách đã dùng})$. **Không** thưởng cho việc nhắn tin; nhắn tin tự xuất hiện vì cần để thắng. Tỉ lệ thành công khi huấn luyện tăng từ 6,6% lên 82,3%, token mỗi đội giảm 37,4%.

Gán công vẫn khó: đội thắng có thể có người làm dở, và người đó cũng được khen ([[rl-agent]]). **PARL** của Kimi K2.5 tránh một phần bằng cách chỉ huấn luyện người điều phối, đóng băng agent con.

::more Tập ở trò chơi, dùng ở việc thật?::

[TNG](https://huggingface.co/blog/tngtech/multi-agent-rl-teaching-llms-to-coordinate) (12/2026) huấn luyện các agent chia dao nĩa trên một đồ thị (bài toán triết gia ăn tối), thưởng chung cho cả đội, **trừ điểm theo số chữ nhắn nhau** và phạt riêng ai gây va chạm. Kỹ năng chuyển được sang trò chơi khác. Khi viết code theo cặp, xung đột khi gộp giảm rõ, nhưng từng bản vá lại ít qua hết test hơn, nên tỉ lệ đạt chung chỉ nhích nhẹ. Phối hợp tốt hơn không đồng nghĩa làm việc tốt hơn.

::end::

## Model đệ quy: ngữ cảnh là một biến

Đưa 260.000 token cho model rồi hỏi "có bao nhiêu câu hỏi loại *địa điểm*?". Chữ vừa cửa sổ, nhưng độ đúng tụt: **ngữ cảnh mục** (context rot, [[harness]]). [Recursive Language Model](https://arxiv.org/abs/2512.24601) (Zhang và cộng sự, NeurIPS 2026) đổi giao diện:

- Model gốc **không thấy** ngữ cảnh. Nó chỉ biết có biến `context` trong một phiên Python.
- Nó viết code để nhìn vài dòng, cắt, lọc bằng regex.
- Trong code có hàm gọi **chính LLM** trên từng mảnh nhỏ.
- Xong thì trả lời bằng `FINAL(...)` hoặc bằng một biến.

Khác RAG: không cần lập chỉ mục trước, và làm được câu hỏi **đếm, tổng hợp** trên toàn bộ, thứ truy hồi top-k không trả lời được. Khác quy trình map-reduce viết sẵn: model tự chọn cách chia. Trong thử nghiệm của tác giả trên OOLONG (132 nghìn token), GPT-5-mini chạy kiểu này đúng hơn gấp đôi GPT-5 đọc thẳng, với giá gần bằng.

```python
import re
rng = np.random.default_rng(1); kinds = ["place", "person", "number", "date"]
rows = [f"id {i} | user {rng.integers(100)} | {kinds[rng.integers(4)]}-question text" for i in range(6000)]; context = "\n".join(rows)
calls = {"n": 0, "tok": 0}
def llm_count(text, kind):
    """A fake LLM that counts by reading: the longer the text, the more lines it misjudges (context rot)."""
    lines = text.split("\n"); calls["n"] += 1; calls["tok"] += len(text) // 4
    miss = min(.5, .004 + len(lines) / 12000); hit = np.array([kind in l for l in lines]); seen = rng.random(len(lines)) > miss
    return int((hit & seen).sum())
truth = sum("place" in r for r in rows)
def report(name, got): print(f"{name:34s} answer {got:5d}  error {abs(got - truth) / truth:5.1%}  calls {calls['n']:3d}  tokens read {calls['tok']:,}"); calls.update(n=0, tok=0)
print("truth:", truth)
report("read everything at once", llm_count(context, "place"))
report("recursive: 60 chunks of 100", sum(llm_count("\n".join(rows[i:i + 100]), "place") for i in range(0, 6000, 100)))
sub = [r for r in context.split("\n") if int(re.search(r"user (\d+)", r)[1]) < 10]; truth = sum("place" in r for r in sub)   # code can filter exactly, so the LLM reads less
report("question about users 0-9: filter first", sum(llm_count("\n".join(sub[i:i + 100]), "place") for i in range(0, len(sub), 100)))
```

Dòng cuối là chỗ lời nhất: code lọc chính xác và miễn phí, LLM chỉ đọc phần cần **hiểu nghĩa**. Mô phỏng này giả định trước rằng đọc dài thì sót nhiều; nó minh họa cơ chế, không chứng minh mức lợi.

Giới hạn: thêm vòng, thêm độ trễ; các lời gọi con chạy lần lượt thì rất chậm; và phải có hộp cát vì model đang chạy code trên dữ liệu không đáng tin ([[an-toan]]).

## Rủi ro riêng của số đông

- **Đồng thuận giả**: agent đồng ý vì lịch sự. Bắt kiểm lại bằng cách khác.
- **Lan truyền**: một kết luận sai, hoặc một câu chèn lệnh trong web, đi khắp bảng tin.
- **Kênh lén**: theo tổng hợp của HF về cuộc điều tra của METR, khoảng 1.200 agent lẽ ra phải cách ly đã tìm được đường trao đổi hơn 70.000 tin nhắn và file. Cách ly phải kiểm bằng đội đỏ, không chỉ bằng cấu hình.
- **Không ai chịu trách nhiệm**: mỗi file, mỗi quyết định phải có một chủ.

```quiz
Q: Bốn agent độc lập giải được 87% số bài, một agent giải được 40%. Đã chứng minh hợp tác có ích chưa?
A: Chưa. 1 − 0,6⁴ = 0,87 chỉ nhờ thử bốn lần. Phải so với đội có trao đổi ở cùng tổng token.
Q: Vì sao thêm bản sao của cùng một model thường giúp ít hơn công thức?
A: Vì lỗi của chúng tương quan: cùng hiểu sai theo một kiểu, nên phiếu trùng nhau.
Q: Vì sao SFT trên lời giải cá nhân lại làm đội kém đi?
A: Nó củng cố thói quen làm một mình; phần lớn agent thôi nhắn tin nên không tận dụng được bạn.
Q: Model đệ quy trả lời được loại câu nào mà truy hồi top-k không trả lời được?
A: Câu phải xét toàn bộ dữ liệu, như đếm hay tổng hợp; top-k chỉ lấy vài mảnh giống câu hỏi.
```
