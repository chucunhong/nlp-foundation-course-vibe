---
id: ung-dung
title: Bản đồ ứng dụng LLM hiện đại: mỗi loại dựng thế nào, hỏng ở đâu, chấm ra sao
part: 9
level: 2
minutes: 50
prereq: rag agent danh-gia-agent
---
Bạn đã có đủ linh kiện: model, truy hồi, công cụ, độ đo. Bài này ghép chúng thành sản phẩm. Với mỗi loại ứng dụng ta hỏi đúng ba câu: **dựng bằng hình dạng nào**, **hay hỏng ở đâu**, **chấm bằng gì**.

## Ba hình dạng

| Hình dạng | Ai quyết định bước kế tiếp | Hợp với | Dễ chấm? |
|---|---|---|---|
| **Một lần gọi** | không có bước kế tiếp | phân loại, tóm tắt, trích xuất ngắn | dễ: so với đáp án |
| **Quy trình cố định** | code của bạn | RAG, đọc hóa đơn, dịch hàng loạt | khá dễ: chấm từng khâu |
| **Agent** | model | lập trình, nghiên cứu, hỗ trợ khách | khó: chấm kết cục, nhiều lượt |

Chọn hình dạng **đơn giản nhất còn làm được việc**. Đi xuống một hàng là đổi sự chắc chắn lấy sự linh hoạt.

## Bản đồ tám ứng dụng

| Ứng dụng | Hình dạng hay dùng | Lỗi đặc trưng | Độ đo chính |
|---|---|---|---|
| Hỏi đáp tài liệu nội bộ | quy trình (RAG) | tìm hụt, tài liệu cũ, bịa | RAG Triad ([[rag-eval]]) |
| **Hỗ trợ khách hàng** | agent có luật | hứa sai chính sách, không chịu chuyển người | việc xong thật, pass^k |
| **Trích xuất giấy tờ** | quy trình | sai một ô trong nhiều ô | đúng từng ô, tỉ lệ khỏi cần người xem |
| **Hỏi dữ liệu bằng lời** | quy trình hoặc agent | SQL chạy được mà sai nghĩa | so kết quả truy vấn |
| **Nghiên cứu sâu** | agent, thường nhiều agent | trích nguồn không nói điều đó | trích dẫn đúng, độ phủ, rubric |
| **Trợ lý giọng nói** | luồng thời gian thực | chậm, nói chen, nghe sai tên | việc xong *và* nhịp trò chuyện |
| Lập trình | agent | qua test mà hỏng chỗ khác | test mới đạt, test cũ không hỏng |
| Kiểm duyệt nội dung | một lần gọi | báo nhầm quá nhiều | precision và recall theo từng loại |

Năm loại in đậm được nói kỹ bên dưới. Lập trình, thao tác máy tính, kiểm duyệt, dạy học, duyệt code, biên bản họp, dịch trực tiếp và trợ lý nhớ người dùng ở phần đọc thêm.

## Hỗ trợ khách hàng: đo việc xong, đừng đo việc im

**Dựng.** Nhận ý định → tra khách và đơn hàng → tra chính sách → làm hoặc từ chối → xác nhận. Luật tiền bạc nằm ở **code**, không nằm trong prompt ([[agent-thuc-te]]). Luôn có đường **chuyển cho người**, kèm bản tóm tắt để khách khỏi kể lại.

**Bẫy độ đo.** Con số hay được khoe là *tỉ lệ không cần gặp người*. Nhưng khách bỏ cuộc vì bực cũng được tính vào đó. Ví dụ 100 cuộc: 70 cuộc không gặp người, trong đó 45 xong việc, 15 bỏ cuộc, 10 hôm sau gọi lại. Tỉ lệ khoe là 70%, tỉ lệ **xong việc thật** là 45%.

**Chấm.** Trước khi phát hành: khách giả lập và so trạng thái cuối, tính pass^k. Sau khi phát hành: tỉ lệ xong việc không liên hệ lại trong 7 ngày, tỉ lệ chuyển người **đúng lúc**, và số lần vi phạm chính sách (phải bằng 0).

## Trích xuất giấy tờ: 98% mỗi ô vẫn là hỏng

**Dựng.** Ảnh hoặc PDF → model đọc → JSON theo lược đồ → **kiểm bằng luật** → ô nào nghi ngờ thì đưa người xem. Hai điều cứu bạn nhiều nhất: cho phép giá trị `null` (nếu không model sẽ bịa cho đủ ô), và bắt model kèm **vị trí** hoặc câu nguyên văn của từng giá trị.

**Vì sao điểm từng ô đánh lừa.** Hóa đơn có 12 ô, mỗi ô đúng 98% thì cả tờ đúng chỉ $0{,}98^{12}\approx78\%$. Kế toán cần cả tờ đúng.

**Luật miễn phí.** Giấy tờ có sẵn tính dư thừa: các dòng cộng lại phải bằng tổng, ngày phải có thật, mã số thuế có chữ số kiểm tra. Dùng chúng để biết tờ nào đáng ngờ:

```python
import numpy as np
rng = np.random.default_rng(0); n, err = 20000, .02
lines = rng.integers(10, 500, (n, 5)); total = lines.sum(1)                                     # five line amounts and a printed total
slip = lambda a: np.where(rng.random(a.shape) < err, a + rng.integers(1, 90, a.shape), a)       # each number is misread 2% of the time
L, T = slip(lines), slip(total); other = rng.random((n, 6)) >= err                              # six more fields (name, date, ...) that no rule can check
money = (L == lines).all(1) & (T == total); good = money & other.all(1); passes = L.sum(1) == T
print(f"each field right {1 - err:.0%}, whole document right {good.mean():.1%}")
print(f"arithmetic rule sends {1 - passes.mean():.1%} of documents to a person")
print(f"amounts right among the rest: {money[passes].mean():.2%}   whole document right among the rest: {good[passes].mean():.1%}")
```

Luật bắt gần hết lỗi về tiền, nhưng không giúp gì cho tên và ngày. Với các ô đó, dùng **độ tin cậy** để chia việc. Tự động nhận khi thiệt hại kỳ vọng nhỏ hơn tiền thuê người xem:

$$(1-c)\cdot \text{giá một lỗi} < \text{giá một lần xem}$$

::math::
**Nghĩa.** $c$ là độ tin cậy, nên $1-c$ là xác suất máy sai. Vế trái là **thiệt hại trung bình** nếu để máy tự nhận. Vế phải là số tiền chắc chắn phải trả nếu nhờ người xem.

**Vì sao.** Không biết trước tờ này đúng hay sai, nên so bằng trung bình: xử hàng nghìn tờ thì trung bình chính là số tiền thật phải trả. Chuyển vế được ngưỡng $c>1-\frac{\text{giá xem}}{\text{giá lỗi}}$.

**Ví dụ.** Lỗi tốn 20, xem tốn 1. Tờ có $c=0{,}97$: thiệt hại $0{,}03\cdot20=0{,}6<1$, để máy nhận. Tờ có $c=0{,}90$: $0{,}1\cdot20=2>1$, đưa người xem.
::endmath::

Một lỗi tốn 50, một lần xem tốn 1 thì chỉ tự động khi $c>0{,}98$.

::play autoreview::

Cách này chỉ đúng khi $c$ **đã hiệu chỉnh** ([[do-do-phan-loai]]). Benchmark cho khâu đọc trang: [OmniDocBench](https://arxiv.org/abs/2412.07626).

## Hỏi dữ liệu bằng lời: chạy được chưa phải là đúng

**Dựng.** Câu hỏi → chọn bảng và cột liên quan → sinh SQL → chạy với tài khoản **chỉ đọc** → sửa nếu báo lỗi → trả lời kèm câu SQL để người dùng kiểm. Phần khó không phải cú pháp mà là **nghĩa kinh doanh**: "doanh thu" có trừ đơn hủy không? "khách hoạt động" là gì? Vì vậy nên viết sẵn định nghĩa từng chỉ số cho model tra.

**Chấm.** So chữ của hai câu SQL thì vô nghĩa vì có nhiều cách viết. Ta so **kết quả chạy**. Nhưng trên dữ liệu nhỏ, câu sai cũng có thể ra đúng số:

```python
import sqlite3
def db(rows): c = sqlite3.connect(":memory:"); c.execute("create table orders(customer text, month int, status text)"); c.executemany("insert into orders values(?,?,?)", rows); return c
small = [("an", 12, "paid"), ("binh", 12, "paid"), ("chi", 11, "paid")]
rich = small + [("an", 12, "paid"), ("dung", 12, "cancelled"), ("binh", 11, "paid")]            # repeat buyers and a cancelled order
gold = "select count(distinct customer) from orders where month = 12 and status = 'paid'"       # "How many customers bought in December?"
tries = {"other wording": "select count(*) from (select customer from orders where status = 'paid' and month = 12 group by customer)",
         "counts orders": "select count(*) from orders where month = 12 and status = 'paid'",
         "forgets status": "select count(distinct customer) from orders where month = 12", "wrong column": "select count(distinct client) from orders where month = 12"}
def run(c, q):
    try: return sorted(c.execute(q).fetchall())
    except sqlite3.Error as e: return f"error: {e}"
print(f"{'answer':16s} {'same text':>10s} {'small data':>11s} {'rich data':>10s}")
for name, q in tries.items(): print(f"{name:16s} {str(q == gold):>10s} {str(run(db(small), q) == run(db(small), gold)):>11s} {str(run(db(rich), q) == run(db(rich), gold)):>10s}")
```

Hai câu sai lọt qua dữ liệu nhỏ và bị dữ liệu giàu trường hợp lật tẩy. Đó là ý tưởng **test-suite accuracy** ([Zhong 2020](https://arxiv.org/abs/2010.02840)): dựng nhiều cơ sở dữ liệu nhỏ, cố ý tạo trường hợp phân biệt được câu gần đúng.

**Mức khó thật.** Cùng một agent dùng o1-preview: 91,2% trên Spider 1.0 nhưng chỉ 21,3% trên [Spider 2.0](https://arxiv.org/abs/2411.07763), nơi cơ sở dữ liệu có hơn 1.000 cột như ở doanh nghiệp.

## Nghiên cứu sâu: mỗi câu phải có chỗ dựa

**Dựng.** Lập kế hoạch → nhiều nhánh tìm và đọc song song → tổng hợp → **soát trích dẫn**. Hệ của [Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system) (2025) có một agent chính chia việc cho các agent phụ, mỗi agent một ngữ cảnh riêng. Nó hơn bản một agent 90,2% trên bộ đánh giá nội bộ, đổi lại tốn khoảng 15 lần token so với trò chuyện thường.

**Lỗi đặc trưng.** Nguồn có thật nhưng **không nói điều được gán cho nó**; chọn trang viết để câu khách thay vì tài liệu gốc; bỏ sót một phần của câu hỏi. Trong [ResearchRubrics](https://arxiv.org/abs/2511.07685), hệ hàng đầu cũng chỉ đạt dưới 68% tiêu chí, chủ yếu vì bỏ lỡ ngữ cảnh ngầm và suy luận chưa kỹ trên thứ tìm được.

**Chấm**, theo [DeepResearch Bench](https://arxiv.org/abs/2506.11763): tách báo cáo thành cặp (câu khẳng định, nguồn), bỏ cặp trùng, rồi hỏi nguồn có đỡ được câu đó không.

```python
sources = {"S1": "revenue rose 12 percent in 2025 driven by exports", "S2": "the company employs 4000 people in hanoi", "S3": "analysts expect slower growth next year"}
report = [("Revenue rose 12 percent in 2025", "S1"), ("Growth came from exports", "S1"), ("Revenue rose 12 percent in 2025", "S1"),
          ("The company employs 5000 people", "S2"), ("Profit doubled", "S3"), ("The outlook is excellent", None)]
def supported(claim, src):                                                            # toy judge: every content word must appear; a real system asks an LLM
    skip = {"the", "in", "from", "came", "is", "growth"}; return all(w in sources[src].split() for w in claim.lower().split() if w not in skip)
cited = list(dict.fromkeys(x for x in report if x[1])); ok = [x for x in cited if supported(*x)]
for claim, s in cited: print(f"{'supported' if (claim, s) in ok else 'NOT supported':14s} {s}  {claim}")
print(f"citation accuracy {len(ok)}/{len(cited)} = {len(ok) / len(cited):.0%};  effective citations {len(ok)};  claims without any source {sum(s is None for _, s in report)}")
```

Phải nhìn cả hai số. Báo cáo chỉ có một trích dẫn đúng đạt 100% độ chính xác mà gần như vô dụng. Thêm vào đó là rubric cho độ phủ và chiều sâu ([[danh-gia-agent]]).

## Trợ lý giọng nói: đúng thôi chưa đủ, phải đúng nhịp

**Hai cách dựng.** *Nối tầng*: nghe thành chữ → LLM → đọc thành tiếng; dễ kiểm soát, xem được chữ ở giữa, nhưng độ trễ cộng dồn. *Thẳng từ tiếng sang tiếng*: nhanh, giữ được ngữ điệu, khó kiểm tra hơn. Xem [[tieng-noi]].

**Lỗi đặc trưng.** Nghe sai tên riêng và mã đơn (mọi bước sau sai theo); nói chen khi khách ngập ngừng; im lặng lúc gọi công cụ; dừng lại chỉ vì khách "ừ ừ".

**Chấm hai trục cùng lúc.** [τ-Voice](https://arxiv.org/abs/2603.13686) (2026) giao cùng loại việc cho bản chữ và bản giọng nói, 278 việc:

| | Việc hoàn thành |
|---|---|
| Bản chữ (GPT-5 có suy luận) | 85% |
| Giọng nói, âm thanh sạch | 31–51% |
| Giọng nói, có tiếng ồn và nhiều giọng vùng miền | 26–38% |

Trục thứ hai là nhịp: độ trễ, có trả lời khi tới lượt không, có nhường khi bị ngắt không, có **bỏ qua** tiếng ậm ừ và tiếng nói không dành cho mình không. Thử với giọng địa phương và tiếng ồn của khách thật, đừng thử trong phòng yên tĩnh.

## Khi AI sai: giao diện phải đỡ được

Model nào cũng có lúc sai. Vì vậy câu hỏi của người làm sản phẩm không chỉ là "đúng bao nhiêu phần trăm" mà còn là "**khi sai thì người dùng mất gì**". Tính bằng thời gian:

$$T_{\text{AI}}=T_{\text{kiểm}}+(1-p)\,T_{\text{sửa}}$$

::math::
**Nghĩa.** $T_{\text{kiểm}}$ là số phút để đọc và biết kết quả đúng hay sai. $p$ là tỉ lệ đúng. $T_{\text{sửa}}$ là số phút sửa khi sai. Dùng AI chỉ có lợi khi $T_{\text{AI}}$ nhỏ hơn thời gian tự làm.

**Vì sao.** Lần nào cũng phải kiểm, vì trước khi kiểm ta không biết nó sai. Còn việc sửa chỉ xảy ra ở phần $(1-p)$ số lần, nên nhân với tỉ lệ đó.

**Ví dụ.** Tự viết một thư trả lời mất 6 phút. Đọc lại bản nháp mất 1 phút, đúng 70%, sửa mất 4 phút: $1+0{,}3\cdot4=2{,}2$ phút, lợi rõ. Với báo cáo dài không có nguồn: kiểm 25 phút, sửa 20 phút thì $25+0{,}3\cdot20=31$ phút, tệ hơn tự làm trong 30 phút.
::endmath::

```python
def minutes(check, fix, p): return check + (1 - p) * fix                                    # always check; repair only when it is wrong
print(f"{'the same model, right 70% of the time':46s}{'by hand':>8s}{'with AI':>9s}{'pays off from':>15s}")
for name, alone, check, fix in (("a short reply, easy to read through", 6, 1, 4), ("a long report with no sources", 30, 25, 20), ("the same report, each claim linked to its page", 30, 8, 20), ("the same, and you can redo one paragraph", 30, 8, 6)):
    print(f"{name:46s}{alone:8d}{minutes(check, fix, .7):9.1f}{max(0, 1 - (alone - check) / fix):15.0%}")
```

(Số phút là giả định; hãy bấm giờ người dùng thật.) Ba dòng cuối dùng **cùng một model**. Chỉ cần gắn nguồn vào từng câu, thời gian kiểm giảm và sản phẩm chuyển từ lỗ sang lãi. Công thức này giả sử người dùng kiểm cẩn thận; nếu họ bỏ qua bước kiểm, lỗi sẽ lọt ra ngoài và cái giá là chuyện khác.

::play worthit::

Nhóm nghiên cứu ở Microsoft đã đúc kết [18 hướng dẫn](https://www.microsoft.com/en-us/research/publication/guidelines-for-human-ai-interaction/) (Amershi 2019), chia theo bốn thời điểm. Áp vào ứng dụng LLM:

| Lúc nào | Nên làm |
|---|---|
| Trước khi dùng | nói rõ làm được gì và **hay sai ở đâu**; cho vài câu hỏi mẫu |
| Đang dùng | hiện tiến độ; gắn nguồn cạnh từng câu; nói ra khi không chắc |
| Khi sai | bỏ qua, sửa một phần, **hoàn tác** đều dễ; có lối gặp người thật |
| Về lâu dài | nhớ sở thích nhưng cho xem và xóa; báo trước khi đổi cách hoạt động |

## Ba tầng độ đo

Mỗi ứng dụng cần đủ ba tầng, và phải kiểm tra xem tầng dưới có kéo được tầng trên không:

1. **Khâu**: truy hồi trúng không, SQL chạy được không, nghe đúng không. Để tìm chỗ hỏng.
2. **Việc**: khách có được hoàn tiền không, hóa đơn có đúng cả tờ không. Để quyết định phát hành.
3. **Kinh doanh**: chi phí mỗi việc xong, khách quay lại, giờ người tiết kiệm được. Để quyết định có làm tiếp không.

Điểm khâu tăng mà điểm việc đứng yên nghĩa là bạn đang sửa nhầm chỗ.

::more Agent lập trình và agent dùng máy tính::

**Lập trình.** Vòng lặp: đọc kho code → sửa → chạy test → đọc lỗi → sửa tiếp. Chấm bằng hai nhóm test như SWE-bench: test **đang trượt phải thành đạt**, test **đang đạt không được hỏng**. Test qua chưa nói code dễ đọc hay an toàn, nên thêm phân tích tĩnh và một LLM chấm theo rubric. Ở nơi làm việc, xem thêm tỉ lệ thay đổi được nhận và tỉ lệ phải hoàn tác.

**Dùng máy tính.** Agent nhìn màn hình, bấm chuột, gõ phím. Dùng khi phần mềm không có API; có API thì gọi API, vừa nhanh vừa chắc. Chấm bằng trạng thái thật: đơn hàng có trong cơ sở dữ liệu không, chứ không phải trang "Cảm ơn" có hiện ra không. Nội dung trên trang web là dữ liệu lạ, có thể chứa lệnh cài cắm ([[an-toan]]).

::end::

::more Kiểm duyệt nội dung: cái bẫy tỉ lệ nền::

Giả sử 1% bài đăng vi phạm. Bộ lọc bắt được 90% bài vi phạm và chỉ báo nhầm 2% bài sạch. Nghe rất tốt, nhưng trong 10.000 bài: bắt đúng 90, báo nhầm $9.900\times2\%=198$. Precision chỉ $90/288\approx31\%$: cứ ba bài bị gỡ thì hai bài oan.

Vì vậy hãy xếp tầng: bộ lọc rẻ cho mọi bài, LLM đọc kỹ những bài bị nghi, người xử phần lưng chừng và đơn khiếu nại. Đặt ngưỡng riêng cho từng loại vi phạm, viết chính sách thành định nghĩa kèm ví dụ sát ranh giới, và đo riêng cho từng ngôn ngữ và phương ngữ.

::end::

::more Gia sư: đưa đáp án là làm hỏng việc::

Ứng dụng dạy học có mục tiêu ngược với chatbot: người học phải **tự** làm được. [TutorBench](https://arxiv.org/abs/2510.02663) (2025) chấm ba kỹ năng bằng rubric cho từng đề: giải thích đúng chỗ học sinh đang vướng, góp ý trên bài làm, và gợi ý mà không lộ lời giải. Không model nào trong 16 model vượt 56%. Phép đo cuối cùng vẫn là để học sinh làm bài **không có** trợ lý, sau vài ngày.

::end::

::more Duyệt code: ít mà đúng hơn nhiều mà ồn::

Agent đọc một thay đổi rồi để lại nhận xét như đồng nghiệp. Lỗi đặc trưng là **ồn**: vài nhận xét sai là đủ để cả nhóm tắt nó đi. Hãy chấm theo hai kiểu:

```python
known = {"null pointer in pay()", "missing test", "race in cache"}                                 # problems that people found in this change
bot = {"null pointer in pay()": True, "race in cache": True, "SQL built from user input": True,    # comment -> is it really valid? (checked by a person)
       "rename variable x": False, "pay() is never called": False}
hits = known & bot.keys(); valid = {c for c, ok in bot.items() if ok}
print(f"against the known list : precision {len(hits)}/{len(bot)} = {len(hits) / len(bot):.0%}   recall {len(hits)}/{len(known)} = {len(hits) / len(known):.0%}")
print(f"after checking the rest: precision {len(valid)}/{len(bot)} = {len(valid) / len(bot):.0%}   new real problems: {valid - known}")
```

So với danh sách lỗi đã biết thì bot bị phạt cả khi nó tìm ra **lỗi thật mà người bỏ sót**. Vì vậy [ReviewBench](https://github.blog/ai-and-ml/reviewbench-an-open-benchmark-for-ai-code-review/) (GitHub, 2026) báo cả hai: bản *grounded* để so các hệ với nhau, bản *augmented* cho phần tìm thêm. Khi chạy thật, họ đo tỉ lệ nhận xét **khiến người viết sửa code**.

Mức khó: trên 350 thay đổi thật của [SWE-PRBench](https://arxiv.org/abs/2603.26130), tám model hàng đầu chỉ thấy 15–31% vấn đề mà người duyệt đã nêu khi chỉ được xem phần thay đổi; nhồi thêm ngữ cảnh theo cách của họ còn làm mọi model kém đi. Một [nghiên cứu khác](https://arxiv.org/abs/2603.00539) thấy LLM hay chê nhầm code đúng, và bắt nó giải thích kèm bản sửa thì chê nhầm nhiều hơn. Cách làm chắc hơn: nhận xét nào cũng phải có bằng chứng chạy được, như một test đang trượt.

::end::

::more Biên bản họp: ai làm gì, khi nào::

**Dựng.** Ghi âm → chữ kèm người nói ([[tieng-noi]]) → tìm đoạn có quyết định → tóm tắt và danh sách việc, mỗi mục **trỏ về đúng câu đã nói**. Khâu dễ hỏng nhất là gắn nhầm người nói, vì mọi bước sau tin theo.

Tóm tắt trôi chảy che được lỗi nặng, nên hãy chấm riêng danh sách việc:

```python
gold = [("send the contract", "Lan", "Friday"), ("book the room", "Minh", None), ("call the supplier", "Hoa", "Monday")]        # (task, who, deadline); None = nobody said one
made = [("send the contract", "Lan", "Friday"), ("book the room", "Hoa", "Tuesday"), ("update the website", "Minh", None)]
G, M = {t: (w, d) for t, w, d in gold}, {t: (w, d) for t, w, d in made}; both = G.keys() & M.keys()
print(f"tasks: precision {len(both)}/{len(M)}  recall {len(both)}/{len(G)}   right person {sum(G[t][0] == M[t][0] for t in both)}/{len(both)}")
print("invented deadlines:", [t for t in both if G[t][1] is None and M[t][1]], "  invented tasks:", sorted(M.keys() - G.keys()), "  forgotten:", sorted(G.keys() - M.keys()))
```

Ba lỗi cần đếm riêng vì hậu quả khác nhau: **giao nhầm người**, **bịa hạn chót** (không ai nói mà vẫn điền), và **biến một ý đùa thành việc**. Cho phép ô trống "chưa rõ" thì lỗi thứ hai giảm hẳn. Mỗi người quan tâm một phần khác nhau của cuộc họp, nên cho hỏi lại biên bản hữu ích hơn một bản tóm tắt chung; đó là đề bài của [QMSum](https://arxiv.org/abs/2104.05938). Và phải xin phép trước khi ghi âm.

::end::

::more Dịch trực tiếp: chờ thêm hay nói luôn?::

Dịch cả câu thì chờ hết câu. Dịch trực tiếp phải nói khi người ta **chưa nói xong**. Chờ lâu thì đúng hơn nhưng trễ; nói sớm thì phải đoán.

Chiến lược đơn giản nhất là **wait-k** ([Ma 2018](https://arxiv.org/abs/1810.08398)): nghe trước $k$ từ, rồi cứ nghe thêm một từ lại nói một từ. Lúc nói từ thứ $t$, máy đã nghe $\min(t+k-1,\ n)$ từ của câu gốc dài $n$ từ.

**Tính tay.** Tiếng Đức hay để động từ ở cuối: *Ich habe das Buch **gelesen*** (tôi đã **đọc** quyển sách), 5 từ. Tiếng Việt cần "đọc" ở vị trí thứ 3. Với $k=2$, lúc đó máy mới nghe $\min(3+1,5)=4$ từ: chưa tới *gelesen*, phải đoán. Với $k=3$: nghe đủ 5 từ, dịch chắc chắn.

**Chấm** hai trục cùng lúc: chất lượng dịch và độ trễ, rồi vẽ đường đánh đổi giữa hai thứ. Nếu hệ thống được **sửa lại** chữ đã hiện trên màn hình thì đo thêm mức nhấp nháy: chữ cứ đổi liên tục thì không ai đọc nổi.

::end::

::more Trợ lý nhớ người dùng: nhớ đúng, và biết quên::

Trợ lý cá nhân hay hơn nhờ nhớ. Nhưng sự thật về một người **thay đổi**: chuyển nhà, đổi việc, hết bận. Vì vậy mỗi điều nhớ cần kèm ngày và nguồn:

```python
facts = []                                                                                       # each memory keeps its topic, value, day and where it came from
def remember(topic, value, day, source): facts.append(dict(topic=topic, value=value, day=day, source=source))
def recall(topic, today, max_age=None):
    found = [f for f in facts if f["topic"] == topic and (max_age is None or today - f["day"] <= max_age)]
    return max(found, key=lambda f: f["day"]) if found else None                                 # the newest statement wins; the old one stays for the record
remember("city", "Hanoi", 10, "user said so"); remember("city", "Da Nang", 200, "user said so"); remember("mood", "busy this week", 195, "guessed")
print("city now     :", recall("city", 210)["value"]); print("city, day 100:", max((f for f in facts if f["topic"] == "city" and f["day"] <= 100), key=lambda f: f["day"])["value"])
print("mood, 7 days :", recall("mood", 210, max_age=7)); print("allergy      :", recall("allergy", 210), "-> ask, do not guess")
def forget(topic): facts[:] = [f for f in facts if f["topic"] != topic]
forget("city"); print("after 'forget my city':", recall("city", 210))
```

Bốn quy tắc đã nằm sẵn trong đoạn code: câu mới thắng câu cũ; chuyện nhất thời có **hạn dùng**; không nhớ thì hỏi chứ không đoán; và người dùng bảo quên thì phải quên thật, kể cả trong bản sao và chỉ mục.

**Chấm.** [LongMemEval](https://arxiv.org/abs/2410.10813) thử năm năng lực: rút thông tin, nối nhiều phiên, hiểu thời gian, **cập nhật** điều đã đổi, và biết nói không nhớ. [PersonaMem](https://arxiv.org/abs/2504.14225) (2025) thử trả lời hợp với sở thích **đang thay đổi**: các model hàng đầu lúc đó chỉ đúng khoảng 50%. Hãy đo cả chiều ngược lại: tỉ lệ lôi chuyện riêng ra ở chỗ không cần. Nhắc đúng nhưng không đúng lúc cũng làm người ta khó chịu.

::end::

```quiz
Q: Khi nào chọn quy trình cố định thay vì agent?
A: Khi các bước biết trước được. Quy trình rẻ hơn, chấm được từng khâu và ít bất ngờ hơn.
Q: Vì sao "tỉ lệ không cần gặp người" là độ đo nguy hiểm?
A: Khách bỏ cuộc và khách phải gọi lại cũng được tính là thành công. Hãy đo việc xong thật.
Q: Hóa đơn 20 ô, mỗi ô đúng 99%. Cả tờ đúng bao nhiêu?
A: $0{,}99^{20}\approx82\%$.
Q: Một lỗi tốn 20, một lần người xem tốn 1. Tự động nhận khi độ tin cậy từ bao nhiêu?
A: Khi $(1-c)\cdot20<1$, tức $c>0{,}95$, với điều kiện $c$ đã được hiệu chỉnh.
Q: Vì sao phải chạy SQL trên nhiều cơ sở dữ liệu khi chấm?
A: Câu sai nghĩa vẫn có thể tình cờ ra đúng số trên dữ liệu nhỏ. Dữ liệu có đơn hủy, khách mua lặp sẽ lật tẩy nó.
Q: Tự làm mất 20 phút. Kiểm kết quả của AI mất 5 phút, đúng 60%, sửa mất 10 phút. Có nên dùng không?
A: $5+0{,}4\cdot10=9$ phút, ít hơn 20, nên dùng. Muốn lợi hơn nữa thì giảm thời gian kiểm, vì lần nào cũng phải trả.
Q: Báo cáo có độ chính xác trích dẫn 100% đã tốt chưa?
A: Chưa chắc. Có thể nó chỉ trích một nguồn, hoặc nhiều câu không có nguồn nào. Xem thêm số trích dẫn hữu ích và độ phủ.
```
