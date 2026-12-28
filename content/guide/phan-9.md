=== chon-model
--- vi
? Giữa hàng trăm model, chọn cái nào cho việc của mình?
< Bài benchmark khuyên dùng bộ kiểm thử của riêng mình để quyết định. Đây là lúc dùng nó.
Thuê người cho một việc, bạn không thuê người giỏi nhất thế giới. Bạn cần người **làm được việc này**, với mức lương hợp lý. Chọn model cũng vậy, và nên đi **từ trên xuống**:

::fig ha-dan::

1. **Viết 50–200 ví dụ thật** kèm cách chấm, ví dụ các câu hỏi nhân viên hay hỏi. Chưa có bước này thì mọi so sánh chỉ là cảm giác.
2. **Thử model mạnh nhất trước.** Nếu nó cũng không làm được thì lỗi ở đề bài hoặc dữ liệu, đừng mất công thử model nhỏ.
3. **Hạ dần** cho tới khi điểm rơi xuống dưới mức chấp nhận được. Dừng ở model rẻ nhất còn đạt.

Khi tính tiền, hãy tính theo **một việc hoàn thành**. Model rẻ gấp 10 mà sai nhiều, mỗi lần sai lại cần người sửa, thì cuối cùng có thể đắt hơn.

Dùng API hay tự chạy? Mặc định là API. Tự chạy khi dữ liệu không được phép ra ngoài, khi lượng dùng rất lớn và đều, hoặc khi cần model đã tinh chỉnh riêng. Nhiều người quên tính công người vận hành.
* Có bộ ví dụ thật trước, chọn model sau.
* Bắt đầu từ model mạnh nhất rồi hạ dần tới cái rẻ nhất còn đủ tốt.
* Tính tiền theo việc hoàn thành, gồm cả công sửa lỗi.
> Đã chọn được model. Một người dùng thì chạy ngon. Vậy 500 người cùng bấm gửi lúc 9 giờ sáng thì sao?
--- en
? Among hundreds of models, which one suits your task?
< The benchmark lesson advised deciding with your own test set. This is where you use it.
When you hire for a job, you do not hire the best person in the world. You need someone who **can do this job** at a fair price. Choosing a model is the same, and it works best **from the top down**:

::fig ha-dan::

1. **Write 50–200 real examples** with a way to mark them, such as the questions employees really ask. Without this, every comparison is a feeling.
2. **Try the strongest model first.** If it fails too, the problem is the task or the data, so do not waste time on small models.
3. **Step down** until the score drops below what you can accept. Stop at the cheapest one that still passes.

Count cost **per finished task**. A model ten times cheaper that errs often, with a person fixing each error, may end up costing more.

API or run it yourself? Default to an API. Run your own when data may not leave, when volume is very large and steady, or when you need a specially fine-tuned model. Many people forget to count the staff who keep it running.
* Real examples first, model choice second.
* Start with the strongest model and step down to the cheapest that is good enough.
* Count cost per finished task, including the work of fixing errors.
> The model is chosen and runs well for one user. What happens when 500 people press send at 9 in the morning?

=== phuc-vu
--- vi
? Làm sao phục vụ hàng trăm người cùng lúc mà ai cũng thấy nhanh?
< Phần 6 làm cho một câu trả lời nhanh lên. Bài này làm cho cả đám đông đều thấy nhanh.
Một quán cà phê pha một ly mất 1 phút. Nếu mỗi phút có đúng một khách thì không ai phải chờ. Nhưng khách không đến đều: có lúc 5 người cùng vào, có lúc vắng. Quán càng kín việc thì mỗi lần dồn khách càng lâu mới gỡ được.

::fig hang-cho::

Đây là điều bất ngờ nhất khi vận hành: chạy máy ở 95% công suất **không phải là tiết kiệm**. Hàng chờ bùng nổ rất lâu trước khi đầy. Hãy để dư chỗ, và khi quá tải thì từ chối sớm, còn hơn bắt mọi người cùng chờ vô tận.

Hai con số người dùng cảm nhận được:

- **TTFT**: bao lâu thì chữ đầu tiên hiện ra. Đây là pha đọc đề ở phần 6, cộng thời gian xếp hàng.
- **TPOT**: chữ chạy nhanh hay chậm. Đây là pha viết.

Hãy nhìn **p95**, tức mức mà 95% người dùng được phục vụ nhanh hơn, đừng nhìn trung bình. Trung bình 1 giây có thể che mất việc cứ 20 người lại có một người chờ 15 giây.

Các phần mềm như vLLM đã làm sẵn những gì bạn học ở phần 6: gộp lô liên tục, quản lý KV cache, dùng lại phần đầu chung.
* Gần đầy tải thì thời gian chờ vọt lên; luôn để dư công suất.
* Theo dõi TTFT và TPOT ở p95, không phải trung bình.
* Quá tải thì từ chối sớm thay vì để hàng chờ dài vô tận.
> Máy chủ đã vững. Giờ dựng hệ đầu tiên lên trên: trợ lý trả lời nội quy, lần này là bản thật chứ không phải demo.
--- en
? How do we serve hundreds of people at once and keep it fast for all?
< Part 6 made one answer fast. This lesson makes it fast for a crowd.
A café takes one minute per coffee. If exactly one customer came each minute, nobody would wait. But customers do not arrive evenly: sometimes five at once, sometimes none. The busier the café, the longer each rush takes to clear.

::fig hang-cho::

This is the biggest surprise in operations: running machines at 95% of capacity **is not thrift**. The queue explodes long before the server is full. Leave headroom, and when overloaded refuse early instead of making everyone wait forever.

Two numbers users can feel:

- **TTFT**: how long until the first word appears. This is the prompt-reading phase of part 6 plus time in the queue.
- **TPOT**: how fast the text flows. This is the writing phase.

Watch **p95**, the level that 95% of users beat, not the average. An average of 1 second can hide the fact that one user in 20 waits 15.

Software such as vLLM already does what you learned in part 6: continuous batching, KV cache management, reuse of shared prefixes.
* Near full load, waiting shoots up; always leave headroom.
* Track TTFT and TPOT at p95, not on average.
* When overloaded, refuse early instead of letting the queue grow without end.
> The server is solid. Now build the first system on it: the policy assistant, this time for real and not a demo.

=== rag-thuc-te
--- vi
? Từ bản demo tới hệ RAG mà cả công ty tin dùng còn thiếu gì?
< Ở phần 7 bạn có một đường ống RAG chạy được, ở phần 8 bạn biết đo nó. Bài này đưa nó vào công ty thật, nơi tài liệu thay đổi và không phải ai cũng được xem mọi thứ.
Công ty đổi nội quy: phép năm từ 12 lên 14 ngày. Hôm sau trợ lý vẫn trả lời "12 ngày", kèm cả nguồn. Bạn sửa prompt, đổi model lớn hơn, vẫn sai. Vì lỗi không nằm ở đó:

::fig tang-hong::

Đoạn văn cũ vẫn còn trong kho. Đây là loại lỗi hay gặp nhất ngoài thực tế, và là lý do phải **lần từng tầng** thay vì sửa bừa.

Bốn thứ mà demo thường thiếu:

1. **Cập nhật đúng cách**: tài liệu đổi thì thêm đoạn mới và **xóa** đoạn cũ.
2. **Quyền xem**: lọc theo người hỏi **trước khi** tìm. Đưa bảng lương cho model rồi dặn "đừng nói ra" không phải là bảo mật.
3. **Biết im lặng**: không đủ bằng chứng thì nói không tìm thấy và chỉ người để hỏi.
4. **Đo trước khi đổi**: có 50 câu hỏi kèm đáp án thì mỗi lần đổi mới biết là tốt lên hay tệ đi.

Và nếu kho chỉ có vài chục trang, hãy đưa thẳng tất cả vào prompt. Không cần RAG.
* Tài liệu đổi thì phải xóa đoạn cũ khỏi kho, không chỉ thêm đoạn mới.
* Lọc quyền ở bước tìm kiếm, không phải bằng lời dặn trong prompt.
* Trả lời sai thì lần từng tầng: nạp, quyền, tìm, viết, kiểm.
> Trợ lý đã trả lời đúng. Giờ người dùng muốn nó gửi luôn đơn nghỉ. Sai ở đây không còn là một câu chữ sai, mà là một việc đã lỡ làm.
--- en
? What is missing between a demo and a RAG system the whole company trusts?
< In part 7 you built a working RAG pipeline and in part 8 you learned to measure it. Now it enters a real company, where documents change and not everyone may see everything.
The company changes its policy: annual leave goes from 12 to 14 days. The next day the assistant still says "12 days", with a source. You edit the prompt and try a larger model; still wrong. The fault is elsewhere:

::fig tang-hong::

The old chunk is still in the collection. This kind of failure is very common in practice, and it is why we **check layer by layer** instead of changing things at random.

Four things demos usually lack:

1. **Proper updates**: when a document changes, add new chunks and **delete** the old ones.
2. **Access rights**: filter by who is asking **before** searching. Giving the model the payroll and telling it not to mention it is not security.
3. **Knowing when to stay silent**: without enough evidence, say it was not found and name someone to ask.
4. **Measuring before changing**: with 50 questions and answers, each change can be seen to help or hurt.

And if the collection is only a few dozen pages, put all of it in the prompt. You do not need RAG.
* When a document changes, delete the old chunks as well as adding new ones.
* Enforce access rights in the search step, not by a request in the prompt.
* When an answer is wrong, check layer by layer: loading, access, search, writing, checking.
> The assistant answers correctly. Now users want it to submit the leave request too. A mistake here is no longer a wrong sentence but a thing already done.

=== agent-thuc-te
--- vi
? Làm sao để agent làm việc thật hàng nghìn lần mà không gây họa?
< Phần 7 cho vòng lặp agent. Bài này xây phần quanh vòng lặp đó, vì từ đây mỗi bước đều có hậu quả.
Agent xử lý đơn nghỉ phép qua 10 bước, mỗi bước đúng 95%. Nghe rất tốt. Nhưng để cả việc đúng thì **mọi bước** đều phải đúng, và 0,95 nhân 10 lần chỉ còn khoảng 60%.

::fig cong-don-loi::

Có ba cách chữa, theo thứ tự nên thử:

1. **Bớt bước.** Phần nào luôn làm giống nhau thì viết thành code thường. Nhiều việc tưởng cần agent, thật ra chỉ cần một quy trình cố định có gọi model ở một hai chỗ.
2. **Kiểm tra sau mỗi bước.** Đơn đã gửi chưa? Đọc lại xem. Phát hiện được lỗi ngay thì làm lại được, và đường cong trong hình gần như nằm ngang.
3. **Đặt chốt trước việc khó hoàn tác.** Gửi email, xóa dữ liệu, chuyển tiền thì hỏi người.

Các luật này phải nằm trong **code**, không phải trong prompt. "Đừng gửi quá 3 đơn" viết trong prompt là lời nhờ, viết trong code là luật.

Hai việc hay bị quên: **lưu trạng thái** để máy sập giữa chừng thì chạy tiếp được, và **chống làm trùng** để làm lại một bước không gửi hai đơn.
* Sai số nhân lên qua từng bước: 95% mỗi bước, 10 bước chỉ còn khoảng 60%.
* Bớt bước, kiểm tra sau mỗi bước, và hỏi người trước việc khó hoàn tác.
* Luật đặt trong code; lời dặn trong prompt không phải là luật.
> Hệ thống đã chạy. Tháng sau, chất lượng tụt dần mà không có báo lỗi nào. Làm sao bạn biết?
--- en
? How can an agent do real work thousands of times without causing harm?
< Part 7 gave the agent loop. This lesson builds what surrounds it, because from here every step has consequences.
An agent handles a leave request in 10 steps, each right 95% of the time. Sounds good. But the task succeeds only if **every step** does, and 0.95 multiplied ten times leaves about 60%.

::fig cong-don-loi::

Three cures, in the order to try them:

1. **Fewer steps.** Whatever is always done the same way should be ordinary code. Many tasks that seem to need an agent need only a fixed workflow that calls a model once or twice.
2. **Check after each step.** Was the request submitted? Read it back. An error caught at once can be retried, and the curve in the picture stays almost flat.
3. **A checkpoint before anything hard to undo.** Sending email, deleting data, moving money: ask a person.

These rules belong in **code**, not in the prompt. "Do not submit more than 3 requests" is a favour asked in a prompt and a rule in code.

Two things are often forgotten: **saving state**, so that work can resume after a crash, and **preventing duplicates**, so that a retried step does not submit two requests.
* Errors multiply across steps: 95% per step leaves about 60% after 10 steps.
* Use fewer steps, check after each one, and ask a person before anything hard to undo.
* Rules live in code; a request in a prompt is not a rule.
> The system is live. A month later quality slowly drops, with no error message anywhere. How would you know?

=== van-hanh
--- vi
? Hệ thống đang chạy tệ dần mà không báo lỗi, làm sao phát hiện và sửa?
< Mọi bài trước giúp bạn đưa hệ thống ra chạy. Bài cuối giúp nó tốt lên sau khi đã chạy.
Trang web hỏng thì hiện "Lỗi 500", ai cũng thấy. Hệ LLM hỏng thì vẫn trả lời lễ phép, trôi chảy, và sai. Không ai gọi điện báo. Vì vậy bạn phải **chủ động đi tìm**.

::fig vong-van-hanh::

Đi một vòng với chuyện nghỉ phép:

1. Mỗi câu hỏi được **ghi lại đầy đủ**: tìm ra đoạn nào, prompt phiên bản mấy, trả lời gì.
2. Mỗi tuần lấy một mẫu ra đọc, cộng thêm các câu bị chê. Bạn thấy câu "12 ngày".
3. Đưa câu đó vào **bộ kiểm thử**, với đáp án 14.
4. Sửa phần nạp tài liệu, rồi chạy cả bộ để chắc rằng không làm hỏng chỗ khác.
5. Cho 1% người dùng thử, so với bản cũ. Ổn thì mở rộng, tệ thì quay lại ngay.

Sau vài tháng, bộ kiểm thử của bạn chứa mọi lỗi từng gặp. Đó là tài sản quý nhất, vì model sẽ được thay nhiều lần, còn bộ kiểm thử thì ở lại.

Nhìn lại, vòng này chính là phần đầu của khóa học ở quy mô lớn: đo sai bao nhiêu, tìm lỗi ở đâu, chỉnh một chút, rồi lặp lại.
* Hệ LLM hỏng trong im lặng, nên phải ghi vết và chủ động đọc mẫu.
* Mỗi lỗi thật thành một bài kiểm thử vĩnh viễn.
* Đưa bản mới ra từng phần nhỏ, luôn có đường quay lại.
> Bạn đã đi hết lộ trình chính, từ đếm từ tới vận hành. Muốn đi sâu hơn, chọn một bài trong mục "Đọc thêm"; muốn nhớ lâu, vào trang Ôn tập.
--- en
? The system is slowly getting worse with no error shown. How do we notice and repair it?
< Every lesson so far helped you launch. The last one helps the system improve after launch.
A broken website shows "Error 500" and everyone notices. A broken LLM system still answers, politely, fluently, and wrongly. Nobody calls to report it. So you must **go looking**.

::fig vong-van-hanh::

Walk one round with the leave example:

1. Every question is **fully logged**: which chunks were found, which prompt version, what was answered.
2. Each week read a sample, plus the answers people disliked. You spot "12 days".
3. Add that question to the **test set** with the answer 14.
4. Fix the document loading, then run the whole set to be sure nothing else broke.
5. Release to 1% of users and compare with the old version. If fine, widen; if worse, roll back at once.

After a few months your test set holds every failure you have met. It is your most valuable asset: models will be replaced many times, but the test set stays.

Looking back, this loop is the start of the course at a larger scale: measure how wrong you are, find where the fault lies, adjust a little, repeat.
* LLM systems fail silently, so log traces and actively read samples.
* Every real failure becomes a permanent test.
* Release in small steps, always with a way back.
> You have finished the main path, from counting words to operations. To go deeper, pick a "Read more" lesson; to remember for longer, visit the Review page.
